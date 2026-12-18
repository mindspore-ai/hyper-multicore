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
"""Model-facing Torch MegaMoe expert module."""

from __future__ import annotations

__all__ = ["MegaMoeExperts"]

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Any

import torch
import torch.distributed as dist

from hyper_multicore import shmem
from hyper_multicore.modules.mega_moe.numerics import (
    MegaMoeNumericsOptions, SiTUGLUParameters, SwiGLUParameters, validate_mxfp8_activation,
)
from hyper_multicore.experimental import MegaMoeTuningOptions

from ..module import MulticoreModule
from .backends import get_backend
from .backends.bf16.graph import forward_fx as _forward_fx
from .backends.bf16.graph import register_executor as _register_fx_executor
from .invocation import PreparedExpertInvocation, prepare_expert_invocation
from .resources import _MegaMoeExecutionResources
from .hot_replica.planner.api import BasePlanner
from .hot_replica.planner.hot_replica import HotReplicaPlanner
from .spec import (
    _COMMUNICATION_SPLIT,
    _align_capacity,
    _device_route_capacity,
    _grow_source_capacity,
    _resolve_capacity_factors,
)
from .recompute import MegaMoeRecomputeOptions
from .transport import requested_transport
from .schedule import resolve_compute_split, resolve_shared_stage_endpoints, validate_schedule_options



class _InvalidExpertWeights(ValueError):
    """Expert metadata that must be rejected consistently across EP ranks."""


class _InvalidExpertWeightType(TypeError):
    """Expert dtype that must be rejected consistently across EP ranks."""


def _resolve_ep_size(ep_group: Any | None) -> int:
    """Infer size from an explicit group without silently choosing WORLD."""
    if ep_group is not None:
        if not dist.is_initialized():
            raise ValueError("Initialize torch.distributed before passing ep_group")
        return dist.get_world_size(ep_group)
    if dist.is_initialized() and dist.get_world_size() > 1:
        raise ValueError("Pass ep_group explicitly for distributed MegaMoeExperts")
    return 1


def _validate_precision_schedule(precision, scheduler):
    """Check precision-specific scheduling constraints."""
    if precision == "mxfp8" and (scheduler.batch_experts or scheduler.nominal_schedule
                                 or scheduler.lowering == "compact"):
        raise ValueError("MXFP8 requires dense per-expert lowering")
    if (precision != "mxfp8" and scheduler.backward is not None
            and scheduler.backward.vector.comm_aiv_work_sharing == "swiglu_grad_quant"):
        raise ValueError("Vector swiglu_grad_quant requires MXFP8 backward")


def _resolve_activation_parameters(
    activation: SwiGLUParameters | SiTUGLUParameters | None,
) -> SwiGLUParameters | SiTUGLUParameters:
    """Resolve the default and validate the selected activation type."""
    activation_parameters = SwiGLUParameters() if activation is None else activation
    if not isinstance(activation_parameters, (SwiGLUParameters, SiTUGLUParameters)):
        raise TypeError("activation must be SwiGLUParameters, SiTUGLUParameters or None")
    return activation_parameters


def _resolve_expert_options(precision, activation, numerics_options, tuning_options):
    """Validate options that bind numerical semantics and scheduling for the module."""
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
    if tuning.dispatch_mode is None:
        tuning = replace(tuning, dispatch_mode="push" if tuning.expert_placement is not None else "pull")
    scheduler = validate_schedule_options(tuning.scheduler)
    _validate_precision_schedule(precision, scheduler)
    activation_parameters = _resolve_activation_parameters(activation)
    if precision == "mxfp8":
        validate_mxfp8_activation(activation_parameters)
    return numerics, tuning, scheduler, activation_parameters


def _placement_options(planner, replica_bank, precision, ep_size, num_experts):
    """Resolve the placement contract used for resource compatibility and EP agreement."""
    options = {
        "hot_replica": planner is not None,
        "planner_key": None,
        "replica_bank": replica_bank,
        "replica_slots_per_rank": None,
        "cross_node_cost": None,
        "receive_capacity_percent": None,
    }
    if planner is None:
        return options
    if precision != "bf16":
        raise ValueError("HotReplica requires BF16 precision")
    if ep_size <= 1:
        raise ValueError("HotReplica requires an explicit EP group with more than one rank")
    if isinstance(planner, HotReplicaPlanner):
        options.update(planner._resource_options(num_experts, ep_size))  # pylint: disable=protected-access
    settings = planner.configuration_key()
    if not isinstance(settings, str):
        raise TypeError("Planner configuration_key() must return a string")
    options["planner_key"] = (type(planner).__module__, type(planner).__qualname__, settings)
    return options


def _resolve_shared_schedule(tuning, scheduler, precision, shared_intermediate_size):
    """Validate shared expert dimensions and resolve the effective Wave settings."""
    compute_split = resolve_compute_split(tuning, scheduler, precision)
    shared_compute_split = tuning.shared_compute_split
    if shared_compute_split is not None:
        if compute_split is None or shared_intermediate_size is None:
            raise ValueError('shared_compute_split requires token_wave and a fused shared expert')
        # Split sizes require plain integers and exclude booleans.
        # pylint: disable-next=unidiomatic-typecheck
        if type(shared_compute_split) is not int or shared_compute_split <= 0 or shared_compute_split % 64:
            raise ValueError('shared_compute_split must be a positive multiple of 64')
    if shared_intermediate_size is not None:
        if precision != "mxfp8":
            raise ValueError("The shared expert requires MXFP8 precision")
        # pylint: disable-next=unidiomatic-typecheck
        if (type(shared_intermediate_size) is not int
                or shared_intermediate_size <= 0 or shared_intermediate_size % 64):
            raise ValueError("shared_intermediate_size must be a positive multiple of 64")
    shared_stage_endpoints = resolve_shared_stage_endpoints(
        scheduler, has_shared_expert=shared_intermediate_size is not None,
    )
    return compute_split, shared_compute_split, shared_stage_endpoints


def _resolve_replica_options(tuning, precision, ep_group, num_experts):
    """Resolve the planner and verify its EP placement."""
    planner = tuning.expert_placement
    if planner is not None and not isinstance(planner, BasePlanner):
        raise TypeError("expert_placement must be a BasePlanner or None")
    if tuning.replica_bank not in ("shared", "dedicated"):
        raise ValueError("replica_bank must be shared or dedicated")
    if tuning.replica_bank == "dedicated" and planner is None:
        raise ValueError("A dedicated replica bank requires expert_placement")
    ep_size = _resolve_ep_size(ep_group)
    placement_options = _placement_options(planner, tuning.replica_bank, precision, ep_size, num_experts)
    return planner, ep_size, placement_options


def _resolve_recompute_options(recompute_options, precision, shared_intermediate_size):
    """Validate selective replay against precision and expert configuration."""
    recompute = MegaMoeRecomputeOptions() if recompute_options is None else recompute_options
    if not isinstance(recompute, MegaMoeRecomputeOptions):
        raise TypeError('recompute_options must be MegaMoeRecomputeOptions or None')
    if precision != 'mxfp8' and any((recompute.permute, recompute.activation, recompute.shared != "none")):
        raise ValueError('Selective MegaMoE recomputation requires MXFP8')
    if recompute.shared != "none" and shared_intermediate_size is None:
        raise ValueError('Shared activation recomputation requires a fused shared expert')
    return recompute


def _resolve_route_token_bound(tuning):
    """Validate the optional token ceiling for indexed Push."""
    if tuning.route_mode not in ("exact", "bounded_device"):
        raise ValueError("route_mode must be exact or bounded_device")
    device_route_token_bound = tuning.device_route_token_bound
    if device_route_token_bound is not None:
        if tuning.route_mode != "bounded_device":
            raise ValueError("device_route_token_bound requires bounded_device route_mode")
        # pylint: disable-next=unidiomatic-typecheck
        if type(device_route_token_bound) is not int or device_route_token_bound <= 0:
            raise ValueError("device_route_token_bound must be a positive integer")
        if tuning.dispatch_mode != "push" or tuning.forward_dispatch_dtype != "mxfp8":
            raise ValueError("device_route_token_bound requires indexed MXFP8 Push")
    return device_route_token_bound


def _resolve_dispatch_options(tuning, precision, numerics, recompute, indexed_push):
    """Resolve indexed transport and validate forward and backward payload types."""
    transport = requested_transport()
    indexed = (precision == "mxfp8" and numerics.apply_probs_before_fc2
               and (tuning.dispatch_mode == "pull" or indexed_push) and transport != "mte")
    dispatch_dtype = tuning.forward_dispatch_dtype
    if dispatch_dtype not in ("bf16", "mxfp8"):
        raise ValueError('forward_dispatch_dtype must be "bf16" or "mxfp8"')
    if dispatch_dtype == "mxfp8" and (
        not indexed or not recompute.permute
    ):
        raise ValueError('MXFP8 forward Dispatch requires MXFP8, UDMA, '
                         'FC2 preweighting and input recomputation')
    backward_dtype = tuning.backward_dispatch_dtype
    if backward_dtype not in ("bf16", "mxfp8"):
        raise ValueError('backward_dispatch_dtype must be "bf16" or "mxfp8"')
    if backward_dtype == "mxfp8" and (
        dispatch_dtype != "mxfp8" or not numerics.apply_probs_before_fc2
    ):
        raise ValueError('MXFP8 backward Dispatch requires indexed MXFP8 forward Dispatch and FC2 preweighting')
    return transport, indexed, dispatch_dtype, backward_dtype


def _expert_specification(
    hidden_size, intermediate_size, num_experts, top_k, ep_size, ep_group, precision,
    numerics, tuning, scheduler, recompute, activation_parameters, placement_options,
    shared_intermediate_size, shared_stage_endpoints, compute_split, shared_compute_split,
    device_route_token_bound, transport, indexed, dispatch_dtype, backward_dtype, indexed_push,
):
    """Bind validated constructor options into immutable execution choices."""
    for name in ("initial_token_capacity", "initial_receive_capacity"):
        value = getattr(tuning, name)
        if value is not None and (tuning.dispatch_mode != "push" or type(value) is not int or value <= 0
                                  or _align_capacity(value) * max(hidden_size, top_k) > 2**31 - 1):
            raise ValueError(f"{name} requires Push and a positive row count within INT32 offsets")
    specification = {
        'recompute': recompute,
        "route_mode": tuning.route_mode,
        "device_route_token_bound": device_route_token_bound,
        "local_num_tokens": _align_capacity(tuning.initial_token_capacity or _COMMUNICATION_SPLIT),
        "initial_receive_capacity": _align_capacity(tuning.initial_receive_capacity or 0),
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_experts": num_experts,
        "top_k": top_k,
        "partial_weight_grad_dtype": numerics.partial_weight_grad_dtype,
        "shared_intermediate_size": shared_intermediate_size,
        "shared_stage_endpoints": shared_stage_endpoints,
        "shared_single_axis": shared_intermediate_size is not None,
        "activation_parameters": activation_parameters,
        "apply_probs_before_fc2": numerics.apply_probs_before_fc2,
        "ep_size": ep_size,
        "ep_group": ep_group,
        "dispatch_mode": tuning.dispatch_mode,
        "initial_capacity_factor": tuning.initial_capacity_factor,
        "capacity_growth_factor": tuning.capacity_growth_factor,
        "dispatch_split": tuning.dispatch_split,
        "combine_split": tuning.combine_split,
        "compute_split": compute_split,
        "shared_compute_split": shared_compute_split,
        "fuse_backward_epilogue": precision == "mxfp8",
        "fuse_token_permute": indexed,
        "fuse_token_unpermute": indexed,
        "forward_dispatch_dtype": dispatch_dtype,
        "backward_dispatch_dtype": backward_dtype,
        "precision": precision,
        **placement_options,
        "transport_engine": transport,
        "udma_dual_qp": None,
        "pair_peer_puts": None if compute_split is None else False,
        "ready_depth": scheduler.queue_ready_lookahead,
        "prioritize_routed": (
            scheduler.priority.routed and precision == "mxfp8"
            and (tuning.dispatch_mode == "pull" or indexed_push)
            and recompute.permute and (compute_split is not None or scheduler.queue_ready_lookahead == 8)
        ),
        "schedule_policy": scheduler.policy or "auto",
        "input_replay_quant": scheduler.input_replay_quant,
        "forward_schedule": scheduler.forward,
        "backward_schedule": scheduler.backward,
        "batch_experts": bool(scheduler.batch_experts),
        "nominal_schedule": bool(scheduler.nominal_schedule),
        "lowering": scheduler.lowering,
    }
    if scheduler.input_replay_quant != 'deferred' and (
        not specification['prioritize_routed'] or compute_split is not None
    ):
        raise ValueError('input_replay_quant=first_expert requires whole-expert MXFP8 input replay, '
                         'routed priority and queue_ready_lookahead=8')
    return specification


class MegaMoeExperts(MulticoreModule):
    """Execute Router-selected local experts with the Torch MegaMoe kernel.

    The caller owns expert parameters and passes their current local tensors to
    each forward. Serial layers may share a workspace before their first forward.
    """

    def _resource_signature(self, tensor: Any) -> Any:
        """Compare static configuration without process-local group identities."""
        configuration = tuple(sorted((name, value) for name, value in self._resource_group.specification.items()
                                     if name != "ep_group"))
        return (super()._resource_signature(tensor), configuration,
                self._resource_group.shared, self._pending_layout)

    @property
    def _backend(self):
        """Choose the private precision provider behind the common public contract."""
        return get_backend(self.precision)

    def _register_runtime_release(self, manager: Any, resources: Any) -> None:
        """Register the Heap Manager's sole Runtime reference for final cleanup."""
        manager.runtime_release = resources.heap_manager.detach_runtime

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        ep_group: Any | None = None,
        precision: str = "bf16",
        activation: SwiGLUParameters | SiTUGLUParameters | None = None,
        numerics_options: MegaMoeNumericsOptions | None = None,
        tuning_options: MegaMoeTuningOptions | None = None,
        recompute_options: MegaMoeRecomputeOptions | None = None,
        shared_intermediate_size: int | None = None,
    ) -> None:
        """Initialize a parameterless lazy execution owner.

        Args:
            hidden_size: Input and output hidden dimension.
            intermediate_size: Intermediate dimension per expert after activation.
            num_experts: Global routed-expert count.
            top_k: Experts selected for every token.
            ep_group: Explicit EP group; expert ownership follows group-local rank order.
                Disjoint PP/DP groups bootstrap independently. Only one ordered EP membership
                can be active in SHMEM per process. Its size determines the local expert count.
                May be omitted for a standalone single-rank process.
            precision: ``"bf16"`` for standard weights or ``"mxfp8"`` for external MX roots.
            activation: Immutable algorithm parameters. None selects ordinary SwiGLU.
                SiTUGLUParameters requires an arch22 or arch35 BF16 backend.
            numerics_options: Probability placement and partial-gradient precision.
                None uses after-FC2 probability weighting and native partial dW.
            tuning_options: Public experimental tuning controls, imported from
                ``hyper_multicore.experimental``. None selects the default policy.
                Options are validated and copied into the instance configuration;
                they do not change the chosen probability or clamp semantics.
                An expert_placement planner enables BF16 MTE Push or Pull on ascend910_93 (NPU_ARCH=2201) in a
                multi-rank EP group. Pull requires a wheel with runtime-row GET support.
            recompute_options: MXFP8 selective saved-state replay; defaults to retaining both axes.
            shared_intermediate_size: Width of the local MXFP8 shared expert after activation.
                None selects routed-only execution.

        Numerical choices and tuning options are fixed for this instance.
        Construct another executor to change them.
        """
        numerics, tuning, scheduler, activation_parameters = _resolve_expert_options(
            precision, activation, numerics_options, tuning_options,
        )
        compute_split, shared_compute_split, shared_stage_endpoints = _resolve_shared_schedule(
            tuning, scheduler, precision, shared_intermediate_size,
        )
        indexed_push = tuning.dispatch_mode == "push" and tuning.forward_dispatch_dtype == "mxfp8"
        planner, ep_size, placement_options = _resolve_replica_options(tuning, precision, ep_group, num_experts)
        recompute = _resolve_recompute_options(recompute_options, precision, shared_intermediate_size)
        device_route_token_bound = _resolve_route_token_bound(tuning)
        transport, indexed, dispatch_dtype, backward_dtype = _resolve_dispatch_options(
            tuning, precision, numerics, recompute, indexed_push,
        )
        specification = _expert_specification(
            hidden_size, intermediate_size, num_experts, top_k, ep_size, ep_group, precision,
            numerics, tuning, scheduler, recompute, activation_parameters, placement_options,
            shared_intermediate_size, shared_stage_endpoints, compute_split, shared_compute_split,
            device_route_token_bound, transport, indexed, dispatch_dtype, backward_dtype, indexed_push,
        )
        specification["auto_tokens"] = True
        specification = self._resolve_specification(specification)
        compatibility_key = tuple(
            id(value) if name == "ep_group" else value for name, value in specification.items())
        super().__init__(
            resource_specification=specification,
            resource_compatibility_key=(compatibility_key, None),
            resource_scope_key=("mega_moe", shmem.root_members(ep_group) if dist.is_initialized() else id(ep_group)),
        )
        self._base_compatibility_key = compatibility_key
        self._planner = planner
        self._pending_layout = None
        self._initialize_module_state(specification)
        self._fx_id, self._fx_handle = _register_fx_executor(self)

    def _initialize_module_state(
        self, specification: Mapping[str, Any],
    ) -> None:
        """Bind normalized configuration and precompute valid weight shapes."""
        self.nograd_no_clone = True
        self.hidden_size = specification["hidden_size"]
        self.intermediate_size = specification["intermediate_size"]
        self.shared_intermediate_size = specification["shared_intermediate_size"]
        self.num_experts = specification["num_experts"]
        self.top_k = specification["top_k"]
        self.ep_size = specification["ep_size"]
        self.local_experts = self.num_experts // self.ep_size
        self._ep_group = specification["ep_group"]
        local, hidden, intermediate = self.local_experts, self.hidden_size, self.intermediate_size
        self._weight_shapes = {
            "EIO": ((local, hidden, intermediate * 2), (local, intermediate, hidden)),
            "EOI": ((local, intermediate * 2, hidden), (local, hidden, intermediate)),
        }

    @property
    def precision(self) -> str:
        """Return the precision fixed by this executor's resource configuration."""
        return self._resource_group.specification["precision"]

    @property
    def activation(self) -> SwiGLUParameters | SiTUGLUParameters:
        """Return the immutable activation parameters fixed for this executor."""
        return self._resource_group.specification["activation_parameters"]

    @property
    def apply_probs_before_fc2(self) -> bool:
        """Report the fixed position of routing-probability multiplication."""
        return self._resource_group.specification["apply_probs_before_fc2"]

    @classmethod
    def _resolve_specification(cls, specification: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize configuration before registering an execution owner."""
        initial_capacity_factor, capacity_growth_factor = _resolve_capacity_factors(
            specification["dispatch_mode"],
            specification["initial_capacity_factor"],
            specification["capacity_growth_factor"],
        )
        if specification.get("route_mode", "exact") == "bounded_device":
            if specification["hot_replica"]:
                raise ValueError("MegaMoE device routing does not support HotReplica placement")
            if specification["dispatch_mode"] != "pull" and specification["forward_dispatch_dtype"] != "mxfp8":
                raise ValueError("MegaMoE device routing requires Pull dispatch or indexed MXFP8 Push")
        cls._validate_topology(
            local_num_tokens=specification["local_num_tokens"],
            hidden_size=specification["hidden_size"],
            intermediate_size=specification["intermediate_size"],
            num_experts=specification["num_experts"],
            top_k=specification["top_k"],
            ep_size=specification["ep_size"],
            dispatch_split=specification["dispatch_split"],
            combine_split=specification["combine_split"],
            auto_tokens=specification.get("auto_tokens", False),
        )
        if (specification["precision"] == "mxfp8" and specification["apply_probs_before_fc2"]
                and specification["top_k"] > 512):
            raise ValueError("MXFP8 FC2 preweighting requires top_k <= 512 for output restoration")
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

    @staticmethod
    def _validate_topology(
        *,
        local_num_tokens: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        ep_size: int,
        dispatch_split: int,
        combine_split: int,
        auto_tokens: bool = False,
    ) -> None:
        """Validate static shape and topology values before allocation."""
        values = {
            "local_num_tokens": local_num_tokens,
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
        for name, split in (("dispatch_split", dispatch_split), ("combine_split", combine_split)):
            if (not isinstance(split, int) or isinstance(split, bool)
                    or split <= 0 or split % _COMMUNICATION_SPLIT):
                raise ValueError(
                    f"{name} must be a positive integer multiple of {_COMMUNICATION_SPLIT}, got {split!r}.")
            if not auto_tokens and local_num_tokens % split:
                raise ValueError(f"local_num_tokens ({local_num_tokens}) must be divisible by {name} ({split}).")

    def _root_group(self) -> Any:
        """Keep lifecycle coordination within this module's EP group."""
        return self._ep_group

    def _infer_weight_layout(self, shape1: tuple[int, ...], shape2: tuple[int, ...], shapes) -> str:
        """Classify the first pair using both logical shapes, including square matrices."""
        actual = (shape1, shape2)
        if actual == shapes["EIO"]:
            return "EIO"
        if actual == shapes["EOI"]:
            return "EOI"
        raise _InvalidExpertWeights(
            f"expert_weights must have EIO shapes {shapes['EIO']} or "
            f"EOI shapes {shapes['EOI']}, got {actual}.")

    @staticmethod
    def _validate_weight_storage(hidden_states, weight1, weight2, layout):
        """Validate device, dtype and layout without reading device values."""
        if (
            weight1.device != hidden_states.device
            or weight2.device != hidden_states.device
        ):
            raise _InvalidExpertWeights(
                "expert weights and hidden states must be on the same NPU."
            )
        if weight1.dtype != hidden_states.dtype or weight2.dtype != hidden_states.dtype:
            raise _InvalidExpertWeightType("expert weights and hidden states must all use BF16.")
        if layout == "EOI" and (
            not weight1.is_contiguous() or not weight2.is_contiguous()
        ):
            raise _InvalidExpertWeights("EOI expert weights must be contiguous for zero-copy execution.")

    def _validate_tensors(self, hidden_states: torch.Tensor, expert_weights: tuple, *, home_experts=None) -> None:
        """Validate activation and parameter metadata before acquiring resources."""
        if hidden_states.dtype != torch.bfloat16 or not getattr(hidden_states, "is_npu", False):
            raise TypeError("MegaMoeExperts requires BF16 NPU hidden states.")
        try:
            weight1, weight2 = expert_weights
            shape1, shape2 = tuple(weight1.shape), tuple(weight2.shape)
        except (AttributeError, TypeError, ValueError) as error:
            raise _InvalidExpertWeights("expert_weights must contain two tensors") from error
        if self.precision == "mxfp8" and home_experts is None:
            try:
                self._backend.validate_weights(self, expert_weights, hidden_states)
            except (AttributeError, TypeError, ValueError, RuntimeError) as error:
                raise _InvalidExpertWeights(str(error)) from error
            if self._resource_group.resources is None:
                self._pending_layout = "EIO"
                self._resource_group.compatibility_key = (self._base_compatibility_key, "EIO")
            return
        shapes = self._weight_shapes
        if home_experts is not None:
            if not 0 < home_experts <= self.local_experts:
                raise ValueError("Prepared MegaMoE home experts exceed the physical slot table")
            shapes = {name: tuple((home_experts, *shape[1:]) for shape in pair)
                      for name, pair in shapes.items()}
        resources = self._resource_group.resources
        if resources is None:
            layout = self._infer_weight_layout(shape1, shape2, shapes)
        else:
            layout = resources.spec.expert_weight_layout
            expected_weight1, expected_weight2 = shapes[layout]
            if shape1 != expected_weight1:
                raise _InvalidExpertWeights(
                    f"gate_up_weight must have shape {expected_weight1}, got {shape1}.")
            if shape2 != expected_weight2:
                raise _InvalidExpertWeights(
                    f"down_weight must have shape {expected_weight2}, got {shape2}.")
        self._validate_weight_storage(hidden_states, weight1, weight2, layout)
        if self.precision == "mxfp8" and layout != "EIO":
            raise ValueError("Prepared MXFP8 roots require EIO layout")
        if resources is None:
            self._pending_layout = layout
            self._resource_group.compatibility_key = (self._base_compatibility_key, layout)

    def _validate_forward_inputs(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_weights: tuple,
    ) -> torch.Tensor:
        """Validate input shapes and return flattened local token states."""
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                "hidden_states must have at least two dimensions and configured "
                f"hidden size {self.hidden_size}, got {tuple(hidden_states.shape)}."
            )
        hidden_flat = hidden_states.reshape(-1, self.hidden_size)
        route_shape = (hidden_flat.shape[0], self.top_k)
        if tuple(topk_ids.shape) != route_shape:
            raise ValueError(
                f"topk_ids must have shape {route_shape}, got {tuple(topk_ids.shape)}."
            )
        if tuple(topk_weights.shape) != route_shape:
            raise ValueError(
                f"topk_weights must have shape {route_shape}, "
                f"got {tuple(topk_weights.shape)}."
            )
        self._validate_tensors(hidden_flat, expert_weights)
        return hidden_flat

    def _prepare_forward_inputs(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_weights: tuple,
        shared_expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, bool, Any]:
        """Defer rank-local weight errors until the binding or route collective."""
        try:
            hidden_flat = self._validate_forward_inputs(
                hidden_states, topk_ids, topk_weights, expert_weights,
            )
            if (self.shared_intermediate_size is None) != (shared_expert_weights is None):
                raise _InvalidExpertWeights(
                    "shared_expert_weights and shared_intermediate_size must be specified together"
                )
            shared_weights = None
            if shared_expert_weights is not None:
                try:
                    shared_weights = self._backend.prepare_shared_weights(self, shared_expert_weights, hidden_flat)
                except (AttributeError, TypeError, ValueError, RuntimeError) as error:
                    raise _InvalidExpertWeights(str(error)) from error
            return hidden_flat, False, shared_weights
        except (_InvalidExpertWeights, _InvalidExpertWeightType):
            if self.ep_size == 1:
                raise
            # Every rank must reach the existing binding/route collective before
            # rejecting a rank-local weight error; otherwise peers may hang.
            if self._resource_group.resources is None:
                self._pending_layout = None
                self._resource_group.compatibility_key = (self._base_compatibility_key, None)
            return hidden_states.reshape(-1, self.hidden_size), True, None

    @torch.no_grad()
    def prepare_indexed_push(self, hidden: torch.Tensor):
        """Prepare an already bound fixed-size MXFP8 Push while external counts are in flight.

        The caller passes this single-use result to the matching prepared invocation.
        First bind, dynamic routes and workspace growth use ordinary demand preparation.
        """
        resources = self._resource_group.resources
        if resources is None or self._resource_closed:
            return None
        spec = resources.spec
        bound = spec.device_route_token_bound
        if (not bound or spec.route_mode != "bounded_device" or spec.dispatch_mode != "push"
                or not spec.fuse_token_permute or spec.precision != "mxfp8"
                or hidden.dtype != torch.bfloat16 or hidden.device.type != "npu"
                or hidden.shape[-1] != spec.hidden_size or hidden.numel() > bound * spec.hidden_size):
            return None
        tokens = _align_capacity(bound)
        capacity = _device_route_capacity(spec, bound)
        workspace = resources.workspace
        if (workspace.expert_buffer is None or workspace.expert_capacity < capacity
                or workspace.routed_slots < tokens * spec.top_k or workspace.device != hidden.device):
            return None
        return resources.prepare_indexed_push(tokens, capacity, hidden)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        expert_weights: tuple[torch.Tensor, torch.Tensor],
        tokens_per_expert: torch.Tensor | None = None,
        shared_expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
        weight_grad_buffers: Callable | None = None,
        routed_up_offload: Callable | None = None,
        prepared: PreparedExpertInvocation | None = None,
    ) -> torch.Tensor:
        """Route token states through the configured experts.

        Args:
            hidden_states: Tensor ending in ``hidden_size``.
            topk_ids: Global expert IDs shaped ``[tokens, top_k]`` for the current input.
            topk_weights: Router weights with the same shape as ``topk_ids``.
            expert_weights: Current local, unsharded gate/up and down weights owned by
                the outer module. BF16 accepts EIO ``([E,H,2I], [E,I,H])`` or EOI
                ``([E,2I,H], [E,H,I])``. Layout binds on first use; EOI must be
                contiguous. MXFP8 accepts EIO roots with packed column data and
                scales for forward, and packed row data and scales for backward.
            tokens_per_expert: Trusted exact global-expert histogram; skips histogram recomputation.
            shared_expert_weights: Current local Dense MXFP8 root weights in EOI order.
            weight_grad_buffers: Optional backward callback returning FP32 destination tensors,
                a bitmask of destinations to accumulate into, and a completion callback.
                FP32 partial dW writes directly into the destinations and requires a zero bitmask.
            routed_up_offload: Optional MXFP8 callback for the saved routed GMM1 output. It
                returns a zero-argument restore callback or None to keep the tensor resident.
            prepared: Externally admitted physical route and weight binding for BF16 or indexed MXFP8 Push.
                The module is sized by physical slot count. The caller supplies the original
                home weights to retain their autograd edges.

        Note:
            Returns the input shape and dtype. EOI noncontiguity raises ValueError;
            graph capture raises RuntimeError. Both transports require eager execution;
            trusted counts must match ``topk_ids`` without rebuilding the histogram.
        """
        if weight_grad_buffers is not None and not self._resource_group.specification["fuse_backward_epilogue"]:
            raise ValueError("Weight gradient destinations require the fused MXFP8 backward epilogue")
        if routed_up_offload is not None and self.precision != "mxfp8":
            raise ValueError("Routed GMM1 output offload requires MXFP8 MegaMoE")
        callbacks = int(weight_grad_buffers is not None) | (int(routed_up_offload is not None) << 1)
        if prepared is not None:
            if shared_expert_weights is not None or callbacks:
                raise ValueError("Prepared MegaMoE does not support shared experts or MXFP8 callbacks")
            spec = self._resource_group.specification
            if (spec["dispatch_mode"] != "push"
                    or (self.precision != "mxfp8" and spec["route_mode"] != "exact")
                    or (self.precision == "mxfp8" and not spec["fuse_token_permute"])
                    or self._planner is not None or tokens_per_expert is not None):
                raise ValueError("Prepared MegaMoE requires exact BF16 Push or indexed MXFP8 Push without internal routing")
            hidden_flat = hidden_states.reshape(-1, self.hidden_size)
            if topk_weights.shape != prepared.virtual_ids.shape:
                raise ValueError("Prepared MegaMoE scores must preserve source token/choice shape")
            self._validate_tensors(hidden_flat, expert_weights, home_experts=prepared.weight_binding.home_experts)
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("Prepared MegaMoE requires eager execution")
            resources = self._get_execution_resources(hidden_flat)
            route = (prepared.prepare(hidden_flat, resources, topk_weights)
                     if self.precision == "mxfp8" else prepared.prepare(hidden_flat, resources))
            return self._backend.forward(
                self, hidden_states, hidden_flat, prepared.virtual_ids, topk_weights, expert_weights, resources, route,
                managed=True,
            )
        with self._prepare_invocation(hidden_states, topk_ids, topk_weights,
                                      tokens_per_expert, expert_weights, shared_expert_weights,
                                      framework_callbacks=callbacks) as (
                                          hidden_flat, resources, route):
            shared = {}
            if shared_expert_weights is not None:
                shared.update(shared_weights=route.shared_weights, shared_tilings=route.shared_tilings)
            if weight_grad_buffers is not None:
                shared["weight_grad_buffers"] = weight_grad_buffers
            if routed_up_offload is not None:
                shared["routed_up_offload"] = routed_up_offload
            return self._backend.forward(
                self, hidden_states, hidden_flat, topk_ids, topk_weights, expert_weights, resources, route, **shared,
            )

    def forward_fx(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        expert_weights: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Run BF16 experts through FX-capturable forward and backward operators.

        Requires pre-FC2 router weights and no expert placement. Keep this executor
        alive for every replay of the captured graph in the current process.
        """
        return _forward_fx(self, hidden_states, topk_ids, topk_weights, expert_weights)

    @contextmanager
    def _prepare_invocation(self, hidden_states, topk_ids, topk_weights, tokens_per_expert, weights,
                            shared_expert_weights=None, *, framework_callbacks=0):
        """Validate inputs and yield the prepared route with its execution resources."""
        hidden_flat, weight_error, shared_weights = self._prepare_forward_inputs(
            hidden_states, topk_ids, topk_weights, weights, shared_expert_weights,
        )
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("MegaMoe push heap growth and dynamic tokens do not support graph capture")
        resources = self._get_execution_resources(hidden_flat)
        shared = {} if shared_expert_weights is None else {"shared_expert_weights": shared_expert_weights}
        shared_tilings = None
        tiling_error = None
        if shared and not weight_error:
            with_backward = torch.is_grad_enabled() and any(
                tensor.requires_grad for tensor in (hidden_states, topk_weights, *weights, *shared_expert_weights)
            )
            try:
                shared_tilings = self._backend.prepare_shared_tilings(
                    resources.spec, hidden_flat.shape[0], hidden_flat.device, with_backward=with_backward,
                )
            except ValueError as error:
                if self.ep_size == 1:
                    raise
                tiling_error = error
        prepare_execution = None
        prepare_local = None
        if shared_tilings is not None:
            bounded = resources.spec.route_mode == "bounded_device"
            indexed_pull = resources.spec.fuse_token_permute and resources.spec.dispatch_mode == "pull"
            if bounded or indexed_pull:
                prepare_execution = partial(resources.prepare_forward, shared_tilings=shared_tilings)
            if bounded:
                prepare_local = partial(resources.prepare_bounded_shared, hidden_flat, shared_tilings)
        if framework_callbacks:
            shared["framework_callbacks"] = framework_callbacks
        with prepare_expert_invocation(
            hidden_flat, topk_ids, topk_weights, tokens_per_expert, weights, resources,
            weight_error=weight_error, tiling_error=tiling_error, planner=self._planner,
            prepare_execution=prepare_execution, prepare_local=prepare_local, **shared,
        ) as route:
            if shared_weights is not None:
                route = replace(route, shared_tilings=shared_tilings, shared_weights=shared_weights)
            yield hidden_flat, resources, route

    def _create_execution_resources(
        self,
        tensor: torch.Tensor,
        *,
        shared: bool,
        active_specifications: tuple[Mapping[str, Any], ...],
    ) -> _MegaMoeExecutionResources:
        """Create the plan and workspace owned by this resource group."""
        return self._backend.Resources(
            self._resource_group.specification,
            tensor,
            expert_weight_layout=self._require_pending_layout(),
            shared=shared,
            active_specifications=active_specifications,
        )

    def _require_pending_layout(self) -> str:
        """Reject an invalid first weight pair after rank-wide binding agreement."""
        if self._pending_layout is None:
            raise ValueError("expert weights do not match a supported layout on all EP ranks")
        return self._pending_layout
