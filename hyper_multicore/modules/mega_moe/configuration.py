# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Resolve one concrete MegaMoE configuration before binding any device resources."""

from dataclasses import dataclass, replace
from typing import Any

from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions

from .capacity import _resolve_capacity_factors
from .execution import select_graph, uses_staged_graph
from .formats import format_profile
from .hot_replica.config import (
    check_indexed_scratch, resolve_replica_options, resolve_replica_receive_bound, supports_indexed_replica,
)
from .hot_replica.planner.moonep import MoonEPPlanner
from .numerics import MegaMoeNumericsOptions, SiTUGLUParameters, SwiGLUParameters, validate_mxfp8_activation
from .preset import apply_tuning_defaults, resolve_preset
from .recompute import MegaMoeRecomputeOptions
from .routing import MegaMoeRoutingOptions, apply_routing_options
from .schedule import TOKEN_WAVE, resolve_compute_split, resolve_shared_stage_endpoints, validate_schedule_options
from .spec import _COMMUNICATION_SPLIT, _align_capacity, _grow_source_capacity
from .transport import requested_transport


def _validate_precision_schedule(graph_kind, scheduler):
    """Check graph-specific scheduling constraints."""
    staged = uses_staged_graph(graph_kind)
    if staged and (scheduler.batch_experts or scheduler.nominal_schedule or scheduler.lowering == "compact"):
        raise ValueError("Staged execution requires dense per-expert lowering")
    if (not staged and scheduler.backward is not None
            and scheduler.backward.vector.comm_aiv_work_sharing == "swiglu_grad_quant"):
        raise ValueError("Vector swiglu_grad_quant requires staged backward")


def _resolve_activation_parameters(
    activation: SwiGLUParameters | SiTUGLUParameters | None,
) -> SwiGLUParameters | SiTUGLUParameters:
    """Resolve the default and validate the selected activation type."""
    activation_parameters = SwiGLUParameters() if activation is None else activation
    if not isinstance(activation_parameters, (SwiGLUParameters, SiTUGLUParameters)):
        raise TypeError("activation must be SwiGLUParameters, SiTUGLUParameters or None")
    return activation_parameters


def _validate_expert_options(precision, numerics_options, tuning_options):
    """Validate caller-owned options before resolving dependent defaults."""
    if numerics_options is not None and not isinstance(numerics_options, MegaMoeNumericsOptions):
        raise TypeError("numerics_options must be MegaMoeNumericsOptions or None")
    if tuning_options is not None and not isinstance(tuning_options, MegaMoeTuningOptions):
        raise TypeError("tuning_options must be MegaMoeTuningOptions or None")
    numerics = MegaMoeNumericsOptions() if numerics_options is None else numerics_options
    tuning = MegaMoeTuningOptions() if tuning_options is None else tuning_options
    if not isinstance(numerics.apply_probs_before_fc2, bool):
        raise TypeError("apply_probs_before_fc2 must be a boolean")
    if precision not in ("bf16", "mxfp8"):
        raise ValueError("MegaMoE precision must be bf16 or mxfp8")
    if numerics.partial_weight_grad_dtype not in (None, "native", "float32"):
        raise ValueError("partial_weight_grad_dtype must be native, float32 or None")
    return numerics, tuning


def _validate_staged_math(precision, tuning, numerics, activation, *, indexed_joint=False):
    """Check the worker contract independently of how rows are supplied."""
    if format_profile(precision).uses_scales:
        validate_mxfp8_activation(activation)
        return
    if indexed_joint:
        if numerics.apply_probs_before_fc2:
            raise ValueError("Indexed joint requires post-FC2 weighting")
        if isinstance(activation, SwiGLUParameters) and activation.clamp_limit is not None:
            raise ValueError("Indexed joint SwiGLU must be unclamped")
        if not isinstance(activation, (SwiGLUParameters, SiTUGLUParameters)):
            raise ValueError("Indexed joint requires SwiGLU or SiTUGLU")
    else:
        if not numerics.apply_probs_before_fc2:
            raise ValueError("Staged BF16 requires FC2 preweighting")
        if isinstance(activation, SiTUGLUParameters) and activation.piecewise:
            if activation.beta != 4.0 or activation.linear_beta != 25.0:
                raise ValueError("Preweighted indexed SiTU requires thresholds 4 and 25")
        elif activation != SwiGLUParameters():
            raise ValueError("indexed_bf16 requires unclamped SwiGLU or piecewise SiTUGLU")
    if numerics.partial_weight_grad_dtype != "float32":
        raise ValueError("staged BF16 requires float32 partial weight gradients")
    if "mxfp8" in (tuning.forward_dispatch_dtype, tuning.backward_dispatch_dtype, tuning.input_replay_dtype):
        raise ValueError("indexed_bf16 requires BF16 Dispatch and replay")


def _indexed_bf16_options(precision, indexed, numerics, defaults, *, indexed_joint=False):
    """Validate the public opt-in and fill its transfer and gradient defaults."""
    if format_profile(precision).uses_scales or not indexed:
        msg = ("indexed_joint requires BF16, indexed routing and post-FC2 weighting"
               if indexed_joint else "indexed_bf16 requires BF16, indexed routing and FC2 preweighting")
        raise ValueError(msg)
    if numerics.partial_weight_grad_dtype not in (None, "float32"):
        raise ValueError("indexed_bf16 requires float32 partial weight gradients")
    transfer = replace(defaults.tuning_options, forward_dispatch_dtype="bf16",
                       backward_dispatch_dtype="bf16", input_replay_dtype="bf16")
    return replace(numerics, partial_weight_grad_dtype="float32"), replace(defaults, tuning_options=transfer)


def _resolve_numerics(numerics, defaults, precision, planner, *, stable):
    """Resolve weight partials and reduction order after selecting the route preset."""
    if (planner is not None and stable and format_profile(precision).uses_scales
            and numerics.partial_weight_grad_dtype is None):
        numerics = replace(numerics, partial_weight_grad_dtype="float32")
    if numerics.token_reduction not in (None, "default", "expert_order_fp32"):
        raise ValueError('token_reduction must be "default" or "expert_order_fp32"')
    if isinstance(planner, MoonEPPlanner):
        if numerics.token_reduction == "expert_order_fp32":
            raise ValueError("MoonEPPlanner requires Top-K slot order, not expert_order_fp32")
        numerics = replace(numerics, token_reduction="default")
    elif numerics.token_reduction is None:
        numerics = replace(numerics, token_reduction=defaults.numerics_options.token_reduction)
    return numerics


def _resolve_shared_schedule(tuning, scheduler, graph_kind, shared_intermediate_size, *, indexed):
    """Validate shared expert dimensions and resolve the effective Wave settings."""
    compute_split = resolve_compute_split(tuning, scheduler, graph_kind, indexed=indexed)
    shared_compute_split = tuning.shared_compute_split
    if shared_compute_split is not None:
        if compute_split is None or shared_intermediate_size is None:
            raise ValueError('shared_compute_split requires token_wave and a fused shared expert')
        # Split sizes require plain integers and exclude booleans.
        # pylint: disable-next=unidiomatic-typecheck
        if type(shared_compute_split) is not int or shared_compute_split <= 0 or shared_compute_split % 64:
            raise ValueError('shared_compute_split must be a positive multiple of 64')
    if shared_intermediate_size is not None:
        if not uses_staged_graph(graph_kind):
            raise ValueError("The shared expert requires MXFP8 precision or indexed BF16")
        # pylint: disable-next=unidiomatic-typecheck
        if (type(shared_intermediate_size) is not int
                or shared_intermediate_size <= 0 or shared_intermediate_size % 64):
            raise ValueError("shared_intermediate_size must be a positive multiple of 64")
    shared_stage_endpoints = resolve_shared_stage_endpoints(
        scheduler, has_shared_expert=shared_intermediate_size is not None,
    )
    return compute_split, shared_compute_split, shared_stage_endpoints


def _resolve_recompute_options(recompute_options, graph_kind, shared_intermediate_size):
    """Validate selective replay against precision and expert configuration."""
    recompute = MegaMoeRecomputeOptions() if recompute_options is None else recompute_options
    if not isinstance(recompute, MegaMoeRecomputeOptions):
        raise TypeError('recompute_options must be MegaMoeRecomputeOptions or None')
    if not uses_staged_graph(graph_kind) and recompute.shared != "none":
        raise ValueError('Selective shared expert recomputation requires MXFP8 or indexed BF16')
    if recompute.shared != "none" and shared_intermediate_size is None:
        raise ValueError('Shared activation recomputation requires a fused shared expert')
    return recompute


def _validate_device_route_options(tuning, indexed):
    """Require bounded capacities to use a device planner or ordinary indexed route."""
    bound = tuning.device_route_token_bound
    if bound is not None and (type(bound) is not int or bound <= 0):  # pylint: disable=unidiomatic-typecheck
        raise ValueError("device_route_token_bound must be a positive integer")
    ordinary_factor = tuning.expert_placement is None and tuning.device_route_receive_factor is not None
    if tuning.fuse_route_metadata or bound is not None or ordinary_factor:
        if tuning.route_mode != "bounded_device":
            raise ValueError("device_route_token_bound and Device route options require bounded_device route_mode")
        if not indexed and tuning.expert_placement is None:
            raise ValueError("Device route options require indexed Dispatch")


def _resolve_route_fusion(tuning, compute_split, indexed):
    """Indexed routes can reserve source tokens and destination rows independently."""
    if tuning.route_mode not in ("exact", "bounded_device"):
        raise ValueError("route_mode must be exact or bounded_device")
    if not isinstance(tuning.fuse_route_metadata, bool):
        raise TypeError("fuse_route_metadata must be a bool")
    if tuning.fuse_route_metadata and compute_split is not None:
        raise ValueError("fuse_route_metadata requires whole-expert indexed Dispatch")
    _validate_device_route_options(tuning, indexed)
    return tuning.fuse_route_metadata


def _validate_replay_precision(replay_dtype, dispatch_dtype, recompute):
    """An MXFP8 replay consumes the same row representation as forward."""
    if replay_dtype not in ("bf16", "mxfp8"):
        raise ValueError('input_replay_dtype must be "bf16" or "mxfp8"')
    if replay_dtype == "mxfp8" and dispatch_dtype != "mxfp8":
        raise ValueError('MXFP8 input replay requires MXFP8 forward Dispatch')
    if replay_dtype == "mxfp8" and not recompute.permute:
        raise ValueError('MXFP8 input replay requires permute=True')


def _validate_dispatch_options(tuning, indexed, numerics, recompute):
    """Validate forward and backward payload types after applying the preset."""
    if numerics.token_reduction == "expert_order_fp32" and not indexed:
        raise ValueError("expert_order_fp32 requires indexed Dispatch and FC2 preweighting (UDMA for MXFP8)")
    dispatch_dtype = tuning.forward_dispatch_dtype
    if dispatch_dtype not in ("bf16", "mxfp8"):
        raise ValueError('forward_dispatch_dtype must be "bf16" or "mxfp8"')
    if dispatch_dtype == "mxfp8" and not indexed:
        raise ValueError('MXFP8 forward Dispatch requires MXFP8, UDMA and FC2 preweighting')
    backward_dtype = tuning.backward_dispatch_dtype
    if backward_dtype not in ("bf16", "mxfp8"):
        raise ValueError('backward_dispatch_dtype must be "bf16" or "mxfp8"')
    if backward_dtype == "mxfp8" and not indexed:
        raise ValueError('MXFP8 backward Dispatch requires UDMA, FC2 preweighting and indexed Dispatch')
    _validate_replay_precision(tuning.input_replay_dtype, dispatch_dtype, recompute)


def _validate_topology(hidden_size, intermediate_size, num_experts, top_k, ep_size, tuning):
    """Validate static shape and topology values before allocation."""
    values = {
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_experts": num_experts,
        "top_k": top_k,
        "ep_size": ep_size,
    }
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    if top_k > num_experts:
        raise ValueError(
            f"top_k ({top_k}) cannot exceed num_experts ({num_experts})."
        )
    if num_experts % ep_size:
        raise ValueError(
            f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})."
        )
    for name, split in (("dispatch_split", tuning.dispatch_split), ("combine_split", tuning.combine_split)):
        if (not isinstance(split, int) or isinstance(split, bool)
                or split <= 0 or split % _COMMUNICATION_SPLIT):
            raise ValueError(
                f"{name} must be a positive integer multiple of {_COMMUNICATION_SPLIT}, got {split!r}.")


def _resolve_capacity(specification):
    """Keep logical token bounds distinct from aligned and preallocated workspace sizes."""
    initial_capacity_factor, capacity_growth_factor = _resolve_capacity_factors(
        specification["dispatch_mode"],
        specification["initial_capacity_factor"],
        specification["capacity_growth_factor"],
    )
    if specification["route_mode"] == "bounded_device":
        if specification["device_replica_planner"]:
            bound = specification["device_route_token_bound"]
            if bound is None:
                dtype = specification["precision"].upper()
                raise ValueError(f"Bounded {dtype} HotReplica requires device_route_token_bound")
            specification.update(local_num_tokens=_align_capacity(bound), max_local_num_tokens=bound)
        elif specification["dispatch_mode"] != "pull" and not specification["fuse_token_permute"]:
            raise ValueError("MegaMoE device routing requires Pull dispatch or indexed Push")
    if (uses_staged_graph(specification["graph_kind"])
            and specification["apply_probs_before_fc2"]
            and specification["top_k"] > 512):
        raise ValueError("Staged FC2 preweighting requires top_k <= 512 for output restoration")
    local_num_tokens = specification["local_num_tokens"]
    if specification["dispatch_mode"] == "pull" and initial_capacity_factor > 1.0:
        local_num_tokens = _grow_source_capacity(
            local_num_tokens, local_num_tokens, initial_capacity_factor,
            specification["hidden_size"], specification["top_k"],
        )
    return {
        **specification,
        "local_num_tokens": local_num_tokens,
        "initial_capacity_factor": initial_capacity_factor,
        "capacity_growth_factor": capacity_growth_factor,
    }


def _use_indexed_dispatch(indexed_joint, indexed_bf16, numerics, activation, packed):
    """Only the A3 joint frontend can request postweighted indexed routing."""
    if indexed_joint:
        valid_activation = (isinstance(activation, SiTUGLUParameters)
                            or (isinstance(activation, SwiGLUParameters) and activation.clamp_limit is None))
        if not indexed_bf16 or numerics.apply_probs_before_fc2 or not valid_activation:
            raise ValueError("Indexed joint requires unclamped SwiGLU or SiTUGLU with post-FC2 weighting")
    return indexed_joint or (numerics.apply_probs_before_fc2 and (indexed_bf16 or packed))


def _check_compact_transport(tuning, indexed, wave, recompute, shared):
    """Reject unsupported schedule combinations during construction."""
    if not isinstance(tuning.compact_transport, bool):
        raise TypeError("compact_transport must be a bool")
    if tuning.compact_transport and (
            not tuning.indexed_bf16 or not indexed or tuning.dispatch_mode != "push"
            or wave or shared is not None or recompute.permute):
        raise ValueError("compact_transport requires whole-expert indexed BF16 Push without shared or input replay")


def resolve_expert_options(
    *, precision: str, activation: SwiGLUParameters | SiTUGLUParameters | None,
    numerics_options: MegaMoeNumericsOptions | None, tuning_options: MegaMoeTuningOptions | None,
    routing_options: MegaMoeRoutingOptions | None, recompute_options: MegaMoeRecomputeOptions | None,
    shared_intermediate_size: int | None, preset: str | None, indexed_joint: bool = False,
) -> "ExpertOptions":
    """Normalize both API generations once, preserving caller-owned settings before preset selection."""
    numerics, tuning = _validate_expert_options(precision, numerics_options, tuning_options)
    indexed_bf16 = tuning.indexed_bf16
    if not isinstance(indexed_bf16, bool):
        raise TypeError("indexed_bf16 must be a bool")
    activation_parameters = _resolve_activation_parameters(activation)
    tuning = apply_routing_options(tuning, routing_options)
    explicit_fusion = tuning.fuse_route_metadata
    stable = routing_options is not None
    transport = requested_transport()
    packed = format_profile(precision).uses_scales and transport != "mte"
    indexed = _use_indexed_dispatch(indexed_joint, indexed_bf16, numerics, activation_parameters, packed)
    replica = tuning.expert_placement is not None
    wave = isinstance(tuning.scheduler, MegaMoeSchedulerOptions) and tuning.scheduler.policy == TOKEN_WAVE
    if replica and indexed:
        indexed = supports_indexed_replica(
            tuning, stable=stable, preset=preset, wave=wave, reduction=numerics.token_reduction,
        )
    graph_kind = select_graph(precision, indexed, replica)
    recompute = _resolve_recompute_options(recompute_options, graph_kind, shared_intermediate_size)
    defaults = resolve_preset(preset, indexed=indexed, whole_expert=not wave, routing=routing_options)
    if indexed_bf16:
        numerics, defaults = _indexed_bf16_options(
            precision, indexed, numerics, defaults, indexed_joint=indexed_joint)
    tuning = apply_tuning_defaults(tuning, defaults.tuning_options, replay=recompute.permute)
    _check_compact_transport(tuning, indexed, wave, recompute, shared_intermediate_size)
    if replica and tuning.fuse_route_metadata and not indexed:
        raise ValueError("HotReplica uses its own route metadata without indexed Dispatch")
    numerics = _resolve_numerics(numerics, defaults, precision, tuning.expert_placement, stable=stable)
    scheduler = validate_schedule_options(
        tuning.scheduler, defaults=defaults.tuning_options.scheduler, shared=shared_intermediate_size is not None,
        replay=recompute.permute and (tuning.dispatch_mode == "pull" or indexed),
    )
    _validate_precision_schedule(graph_kind, scheduler)
    if uses_staged_graph(graph_kind):
        _validate_staged_math(precision, tuning, numerics, activation_parameters, indexed_joint=indexed_joint)
    return ExpertOptions(
        precision=precision, activation=activation_parameters, numerics=numerics, tuning=tuning, recompute=recompute,
        scheduler=scheduler, transport=transport, indexed=indexed, graph_kind=graph_kind,
        explicit_fusion=explicit_fusion, shared_intermediate_size=shared_intermediate_size, legacy_routing=not stable,
        indexed_joint=indexed_joint,
    )


@dataclass(frozen=True, kw_only=True)  # pylint: disable=unexpected-keyword-arg
class ExpertOptions:
    """Resolved constructor choices, independent of EP topology and hardware limits."""

    precision: str
    activation: SwiGLUParameters | SiTUGLUParameters
    numerics: MegaMoeNumericsOptions
    tuning: MegaMoeTuningOptions
    recompute: MegaMoeRecomputeOptions
    scheduler: MegaMoeSchedulerOptions
    transport: str | None
    indexed: bool
    graph_kind: str
    explicit_fusion: bool | None
    shared_intermediate_size: int | None
    legacy_routing: bool = True
    indexed_joint: bool = False

    def specification(
        self, *, hidden_size: int, intermediate_size: int, num_experts: int, top_k: int,
        ep_size: int, ep_group: Any,
    ) -> dict[str, Any]:
        """Combine the selected execution path and topology in the shared resource specification."""
        tuning, scheduler = self.tuning, self.scheduler
        _validate_topology(hidden_size, intermediate_size, num_experts, top_k, ep_size, tuning)
        if self.precision == "bf16" and uses_staged_graph(self.graph_kind) and (
                hidden_size % 64 or intermediate_size % 64):
            raise ValueError("indexed_bf16 requires hidden and intermediate sizes aligned to 64")
        compute_split, shared_compute_split, shared_stage_endpoints = _resolve_shared_schedule(
            tuning, scheduler, self.graph_kind, self.shared_intermediate_size, indexed=self.indexed,
        )
        placement = resolve_replica_options(
            tuning, self.precision, ep_size, num_experts, indexed=self.indexed, legacy=self.legacy_routing,
        )
        _validate_dispatch_options(tuning, self.indexed, self.numerics, self.recompute)
        spec = {
            "recompute": self.recompute,
            "route_mode": tuning.route_mode,
            "fuse_route_metadata": _resolve_route_fusion(tuning, compute_split, self.indexed),
            "device_route_token_bound": tuning.device_route_token_bound,
            "local_num_tokens": _COMMUNICATION_SPLIT,
            "max_local_num_tokens": None,
            "max_receive_rows": None,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_experts": num_experts,
            "top_k": top_k,
            "partial_weight_grad_dtype": self.numerics.partial_weight_grad_dtype,
            "token_reduction": self.numerics.token_reduction,
            "shared_intermediate_size": self.shared_intermediate_size,
            "shared_stage_endpoints": shared_stage_endpoints,
            "shared_single_axis": self.shared_intermediate_size is not None,
            "activation_parameters": self.activation,
            "apply_probs_before_fc2": self.numerics.apply_probs_before_fc2,
            "ep_size": ep_size,
            "ep_group": ep_group,
            "dispatch_mode": tuning.dispatch_mode,
            "initial_capacity_factor": tuning.initial_capacity_factor,
            "capacity_growth_factor": tuning.capacity_growth_factor,
            "dispatch_split": tuning.dispatch_split,
            "combine_split": tuning.combine_split,
            "compute_split": compute_split,
            "shared_compute_split": shared_compute_split,
            "graph_kind": self.graph_kind,
            "fuse_backward_epilogue": self.graph_kind == "staged",
            "fuse_token_permute": self.indexed,
            "fuse_token_unpermute": self.indexed,
            "indexed_joint": self.indexed_joint,
            "compact_transport": tuning.compact_transport,
            "forward_dispatch_dtype": tuning.forward_dispatch_dtype,
            "backward_dispatch_dtype": tuning.backward_dispatch_dtype,
            "input_replay_dtype": tuning.input_replay_dtype,
            "precision": self.precision,
            **placement,
            "transport_engine": self.transport,
            "udma_dual_qp": None,
            "pair_peer_puts": None if compute_split is None else False,
            "ready_depth": scheduler.queue_ready_lookahead,
            "prioritize_routed": scheduler.priority.routed,
            "schedule_policy": scheduler.policy or "auto",
            "early_replay_quant_experts": scheduler.early_replay_quant_experts,
            "forward_schedule": scheduler.forward,
            "backward_schedule": scheduler.backward,
            "batch_experts": bool(scheduler.batch_experts),
            "nominal_schedule": bool(scheduler.nominal_schedule),
            "lowering": scheduler.lowering,
        }
        planner = tuning.expert_placement
        if isinstance(planner, MoonEPPlanner):
            planner.validate(spec)
        if spec["device_replica_planner"] and uses_staged_graph(self.graph_kind):
            self._configure_staged_replica(spec)
        spec["auto_tokens"] = True
        spec = _resolve_capacity(spec)
        if spec["device_replica_planner"]:
            resolve_replica_receive_bound(spec, planner)
            if spec["fuse_route_metadata"]:
                check_indexed_scratch(spec, self.explicit_fusion)
        return spec

    def _configure_staged_replica(self, spec):
        """Check the gradient contract and reserve the packed worker's token QP."""
        if self.numerics.partial_weight_grad_dtype != "float32":
            raise ValueError("Staged HotReplica requires float32 partial weight gradients")
        if self.graph_kind != "packed_replica":
            return
        if spec["compute_split"] is not None or self.scheduler.forward or self.scheduler.backward:
            raise ValueError("MXFP8 replicas require whole experts without custom schedules")
        # The packed replica worker stripes token QP0 onto QP5 itself.
        spec.update(ready_depth=0, udma_dual_qp=False, pair_peer_puts=False)
