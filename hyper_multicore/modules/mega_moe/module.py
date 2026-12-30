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
from hyper_multicore._loader import query_npu_arch
from hyper_multicore.modules.mega_moe.numerics import (
    MegaMoeNumericsOptions, SiTUGLUParameters, SwiGLUParameters,
)
from hyper_multicore.experimental import MegaMoeTuningOptions

from ..module import MulticoreModule
from .backends import get_backend
from .formats import format_profile
from .backends.bf16.graph import forward_fx as _forward_fx
from .backends.graph import register_executor as _register_fx_executor
from .invocation import prepare_expert_invocation
from .resources import _MegaMoeExecutionResources
from .route import _reject_route_input, _validate_supplied_counts, _validate_topk_inputs, _validate_topk_shapes
from .routing import MegaMoeRoutingOptions
from .preset import DEFAULT_PRESET
from .recompute import MegaMoeRecomputeOptions
from .configuration import resolve_expert_options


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


def _invocation_options(bound, callbacks):
    """Pass per-call limits and participation flags only to routes that request them."""
    options = {}
    if bound is not None:
        options["receive_bound"] = bound
    if callbacks:
        options["framework_callbacks"] = callbacks
    return options


def _framework_callback_mask(precision, gradients, offload):
    """Validate the framework hooks before binding the route participation flags."""
    if gradients is not None:
        if not format_profile(precision).uses_scales:
            raise ValueError("Weight gradient destinations require MXFP8 MegaMoE")
        if not callable(gradients):
            raise TypeError("weight_grad_buffers must be callable")
    if offload is not None:
        if not format_profile(precision).uses_scales:
            raise ValueError("Routed GMM1 output offload requires MXFP8 MegaMoE")
        if not callable(offload):
            raise TypeError("routed_up_offload must be callable")
    return int(gradients is not None) | (int(offload is not None) << 1)


def _execution_precision(precision: str, shared_intermediate_size: int | None) -> str:
    """Block FP8 changes routed weight storage while retaining the MX schedule."""
    if precision != "block_fp8":
        return precision
    if shared_intermediate_size is not None:
        raise ValueError("Block FP8 currently supports routed experts only")
    return "mxfp8"


def _shared_route_callbacks(resources, hidden, tilings):
    """Prepare ordinary shared work early. Replicas need the slot count from placement first."""
    if tilings is None or resources.spec.device_replica_planner:
        return None, None
    spec = resources.spec
    bounded = spec.route_mode == "bounded_device"
    if not bounded and not (spec.fuse_token_permute and spec.dispatch_mode == "pull"):
        return None, None
    prepare = partial(resources.prepare_forward, shared_tilings=tilings)
    local = partial(resources.prepare_bounded_shared, hidden, tilings) if bounded else None
    return prepare, local


class MegaMoeExperts(MulticoreModule):
    """Execute Router-selected local experts with the Torch MegaMoe kernel.

    The caller owns expert parameters and passes their current local tensors to
    each forward. Serial layers may share a workspace before their first forward.
    """

    # Only the explicit single-replay Joint adapter opts into a separate receive plane.
    _separate_replay_receive = False

    def _resource_signature(self, tensor: Any) -> Any:
        """Compare static configuration without process-local group identities."""
        configuration = tuple(sorted((name, value) for name, value in self._resource_group.specification.items()
                                     if name != "ep_group"))
        return (super()._resource_signature(tensor), configuration,
                self._resource_group.shared, self._pending_layout)

    @property
    def _backend(self):
        """Load the worker selected during configuration."""
        return get_backend(self._resource_group.specification["graph_kind"])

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
        preset: str | None = DEFAULT_PRESET,
        routing_options: MegaMoeRoutingOptions | None = None,
    ) -> None:
        """Initialize a parameterless lazy execution owner.

        Args:
            preset: "aiv_bound" selects defaults for whole-expert indexed MXFP8.
                Explicit options take precedence. None keeps base settings on all paths.
            hidden_size: Input and output hidden dimension.
            intermediate_size: Intermediate dimension per expert after activation.
            num_experts: Global routed-expert count.
            top_k: Experts selected for every token.
            ep_group: Explicit EP group; expert ownership follows group-local rank order.
                Disjoint PP/DP groups bootstrap independently. Only one ordered EP membership
                can be active in SHMEM per process. Its size determines the local expert count.
                May be omitted for a standalone single-rank process.
            precision: ``"bf16"`` for standard weights or ``"mxfp8"`` / ``"block_fp8"`` for external MX roots.
            activation: Immutable algorithm parameters. None selects ordinary SwiGLU.
                SiTUGLUParameters requires an arch22 or arch35 BF16 backend.
            numerics_options: Probability placement, token reduction and partial-gradient precision.
                None uses after-FC2 probability weighting and native partial dW.
            routing_options: Device placement, token bounds and transfer formats.
                HotReplicaPlanner and MoonEPPlanner require a multi-rank EP group.
            tuning_options: Optional experimental tuning controls. When routing_options
                is set, leave the legacy placement, route and payload fields at their
                defaults. Scheduling and workspace tuning remain available.

        Numerical choices and tuning options are fixed for this instance.
        Construct another executor to change them.
        """
        self._weight_precision = precision
        exec_precision = _execution_precision(precision, shared_intermediate_size)
        options = resolve_expert_options(
            precision=exec_precision, activation=activation, numerics_options=numerics_options,
            tuning_options=tuning_options, routing_options=routing_options, recompute_options=recompute_options,
            shared_intermediate_size=shared_intermediate_size, preset=preset,
            indexed_joint=getattr(self, "_indexed_joint", False),
        )
        planner = options.tuning.expert_placement
        specification = options.specification(
            hidden_size=hidden_size, intermediate_size=intermediate_size, num_experts=num_experts, top_k=top_k,
            ep_size=_resolve_ep_size(ep_group), ep_group=ep_group,
        )
        if self._separate_replay_receive:
            specification["separate_replay_receive"] = True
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
        return self._weight_precision

    @property
    def activation(self) -> SwiGLUParameters | SiTUGLUParameters:
        """Return the immutable activation parameters fixed for this executor."""
        return self._resource_group.specification["activation_parameters"]

    @property
    def apply_probs_before_fc2(self) -> bool:
        """Report the fixed position of routing-probability multiplication."""
        return self._resource_group.specification["apply_probs_before_fc2"]

    @property
    def token_reduction(self) -> str:
        """Return the Top-K summation policy for routed outputs and input gradients."""
        return self._resource_group.specification["token_reduction"]

    def _root_group(self) -> Any:
        """Keep lifecycle coordination within this module's EP group."""
        return self._ep_group

    def _infer_weight_layout(self, shape1: tuple[int, ...], shape2: tuple[int, ...]) -> str:
        """Classify the first pair using both logical shapes, including square matrices."""
        actual = (shape1, shape2)
        if actual == self._weight_shapes["EIO"]:
            return "EIO"
        if actual == self._weight_shapes["EOI"]:
            return "EOI"
        raise _InvalidExpertWeights(
            f"expert_weights must have EIO shapes {self._weight_shapes['EIO']} or "
            f"EOI shapes {self._weight_shapes['EOI']}, got {actual}.")

    def _accepts_fp32_weights(self, device: torch.device) -> bool:
        """Use the bound accumulation type after the first BF16 replica call."""
        group = self._resource_group
        partials = group.specification["partial_weight_grad_dtype"]
        if partials is not None or not group.specification["device_replica_planner"]:
            return partials == "float32"
        if group.resources is not None:
            return group.resources.spec.partial_weight_grad_dtype == "float32"
        try:
            index = device.index if device.index is not None else torch.npu.current_device()
            return query_npu_arch(index) == 3510
        except RuntimeError as error:
            raise _InvalidExpertWeights(f"Cannot resolve the BF16 replica gradient dtype: {error}") from error

    def _validate_weight_storage(self, hidden_states, weight1, weight2, layout):
        """Validate device, dtype and layout without reading device values."""
        if (
            weight1.device != hidden_states.device
            or weight2.device != hidden_states.device
        ):
            raise _InvalidExpertWeights(
                "expert weights and hidden states must be on the same NPU."
            )
        if weight1.dtype != hidden_states.dtype or weight2.dtype != hidden_states.dtype:
            fp32 = self._accepts_fp32_weights(hidden_states.device)
            if not fp32 or weight1.dtype != torch.float32 or weight2.dtype != torch.float32:
                raise _InvalidExpertWeightType(
                    "BF16 experts require BF16 weights or two FP32 roots with FP32 dW.")
        if layout == "EOI" and (
            not weight1.is_contiguous() or not weight2.is_contiguous()
        ):
            raise _InvalidExpertWeights("EOI expert weights must be contiguous for zero-copy execution.")

    def _validated_weight_layout(self, shape1, shape2, resources):
        """Reuse the initial layout and reject shape changes after resource creation."""
        if resources is None:
            return self._infer_weight_layout(shape1, shape2)
        layout = resources.spec.expert_weight_layout
        expected_weight1, expected_weight2 = self._weight_shapes[layout]
        if shape1 != expected_weight1:
            raise _InvalidExpertWeights(
                f"gate_up_weight must have shape {expected_weight1}, got {shape1}.")
        if shape2 != expected_weight2:
            raise _InvalidExpertWeights(
                f"down_weight must have shape {expected_weight2}, got {shape2}.")
        return layout

    def _validate_tensors(self, hidden_states: torch.Tensor, expert_weights: tuple) -> Any:
        """Validate activation and parameter metadata before acquiring resources."""
        if hidden_states.dtype != torch.bfloat16 or not getattr(hidden_states, "is_npu", False):
            raise TypeError("MegaMoeExperts requires BF16 NPU hidden states.")
        try:
            weight1, weight2 = expert_weights
            shape1, shape2 = tuple(weight1.shape), tuple(weight2.shape)
        except (AttributeError, TypeError, ValueError) as error:
            raise _InvalidExpertWeights("expert_weights must contain two tensors") from error
        profile = format_profile(self._resource_group.specification["precision"])
        if profile.uses_scales:
            try:
                prepared = self._backend.prepare_weights(self, expert_weights, hidden_states)
                if self._planner is not None and (weight1.dtype != torch.float32 or weight2.dtype != torch.float32):
                    raise ValueError("MXFP8 HotReplica requires FP32 expert roots for FP32 parameter gradients")
            except (AttributeError, TypeError, ValueError, RuntimeError) as error:
                raise _InvalidExpertWeights(str(error)) from error
            if self._resource_group.resources is None:
                self._pending_layout = profile.weight_layout
                self._resource_group.compatibility_key = (self._base_compatibility_key, profile.weight_layout)
            return prepared
        resources = self._resource_group.resources
        layout = self._validated_weight_layout(shape1, shape2, resources)
        self._validate_weight_storage(hidden_states, weight1, weight2, layout)
        if self._resource_group.specification["graph_kind"] != "classic" and not getattr(self, "_indexed_joint", False):
            expert_weights = self._backend.prepare_weights(self, expert_weights, hidden_states, layout=layout)
        if resources is None:
            self._pending_layout = layout
            self._resource_group.compatibility_key = (self._base_compatibility_key, layout)
        return expert_weights

    def _validate_forward_inputs(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_weights: tuple,
        tokens_per_expert: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Return flattened token states and the checked backend weights for this call."""
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError("hidden_states must be a Tensor.")
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                "hidden_states must have at least two dimensions and configured "
                f"hidden size {self.hidden_size}, got {tuple(hidden_states.shape)}."
            )
        hidden_flat = hidden_states.reshape(-1, self.hidden_size)
        _validate_topk_shapes(hidden_flat.shape[0], self.top_k, topk_ids, topk_weights)
        spec = self._resource_group.specification
        if spec["fuse_route_metadata"] or spec["device_replica_planner"] or spec.get("host_replica_planner"):
            self._validate_device_route(hidden_flat, topk_ids, topk_weights, tokens_per_expert)
        return hidden_flat, self._validate_tensors(hidden_flat, expert_weights)

    def _validate_device_route(self, hidden, ids, probs, counts) -> None:
        """Validate once before the first binding vote or the active route generation."""
        spec = self._resource_group.specification
        bound = spec["device_route_token_bound"]
        if bound is not None and hidden.shape[0] > bound:
            raise ValueError("MegaMoE input exceeds device_route_token_bound")
        _validate_topk_inputs(hidden, ids, probs)
        # A bound exact replica invocation votes on count errors in its
        # existing EP summary. The first binding still validates everything.
        exact_replica = (spec["device_replica_planner"] or spec.get("host_replica_planner")) and (
            spec["route_mode"] == "exact")
        if counts is not None and not (exact_replica and self._resource_group.resources is not None):
            _validate_supplied_counts(counts, self.num_experts, hidden.device)

    def _prepare_forward_inputs(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_weights: tuple,
        shared_expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
        *, tokens_per_expert: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any, Any]:
        """Validate local inputs and converge failures through binding or routing."""
        group = self._resource_group
        try:
            hidden_flat, weights = self._validate_forward_inputs(
                hidden_states, topk_ids, topk_weights, expert_weights, tokens_per_expert,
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
            return hidden_flat, weights, shared_weights
        except (TypeError, ValueError) as error:
            if (group.specification["fuse_route_metadata"]
                    or group.specification["device_replica_planner"]
                    or group.specification.get("host_replica_planner")):
                self._reject_device_input(hidden_states, error)
                raise
            self._reset_unbound_layout()
            if self.ep_size == 1 or not isinstance(error, (_InvalidExpertWeights, _InvalidExpertWeightType)):
                raise
            # Every rank must reach the existing binding/route collective before
            # rejecting a rank-local weight error; otherwise peers may hang.
            return hidden_states.reshape(-1, self.hidden_size), None, None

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
            tokens_per_expert: Exact global-expert histogram. Fused routes and built-in BF16
                host placement check supplied counts against the final IDs. Other routes reuse them.
            shared_expert_weights: Current local Dense root weights in EOI order.
            weight_grad_buffers: Optional backward callback returning FP32 destination tensors,
                a bitmask of destinations to accumulate into, and a completion callback.
                FP32 partial dW writes directly into the destinations and requires a zero bitmask.
            routed_up_offload: Optional MXFP8 callback for the saved routed GMM1 output. It
                returns a zero-argument restore callback or None to keep the tensor resident.

        Note:
            Returns the input shape and dtype. EOI noncontiguity raises ValueError;
            graph capture raises RuntimeError. Both transports require eager execution;
            trusted counts must match ``topk_ids`` without rebuilding the histogram.
        """
        callbacks = 0
        if weight_grad_buffers is not None or routed_up_offload is not None:
            try:
                callbacks = _framework_callback_mask(self.precision, weight_grad_buffers, routed_up_offload)
            except (TypeError, ValueError) as error:
                self._reject_device_input(hidden_states, error)
                raise
        with self._prepare_invocation(hidden_states, topk_ids, topk_weights,
                                      tokens_per_expert, expert_weights, shared_expert_weights,
                                      framework_callbacks=callbacks) as (
                                          hidden_flat, weights, resources, route):
            shared = {}
            if shared_expert_weights is not None:
                shared.update(shared_weights=route.shared_weights, shared_tilings=route.shared_tilings)
            if weight_grad_buffers is not None:
                shared["weight_grad_buffers"] = weight_grad_buffers
            if routed_up_offload is not None:
                shared["routed_up_offload"] = routed_up_offload
            return self._backend.forward(
                self, hidden_states, hidden_flat, topk_ids, topk_weights, weights, resources, route, **shared,
            )

    def forward_fx(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        expert_weights: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Run BF16 or Block FP8 experts through FX operators. Block FP8 accepts BF16 EIO weights.

        Requires pre-FC2 router weights, no expert placement and no selective
        recomputation. Keep this executor alive for every replay of the captured graph.
        """
        if self.precision == "block_fp8":
            # Keep the NPU runtime out of CPU-only imports of the public executor.
            from .indexed.fx import forward_fx as block_forward_fx  # pylint: disable=import-outside-toplevel

            return block_forward_fx(self, hidden_states, topk_ids, topk_weights, expert_weights)
        if self._resource_group.specification["graph_kind"] != "classic":
            raise ValueError("MegaMoE FX requires classic BF16 execution")
        recompute = self._resource_group.specification["recompute"]
        if recompute.activation or recompute.permute:
            raise ValueError("MegaMoE FX does not support selective recomputation")
        return _forward_fx(self, hidden_states, topk_ids, topk_weights, expert_weights)

    def _reset_unbound_layout(self) -> None:
        """Discard tentative compatibility state on both sides of a failed first binding."""
        group = self._resource_group
        if group.resources is None:
            self._pending_layout = None
            group.compatibility_key = (self._base_compatibility_key, None)

    def _reject_device_input(self, hidden: torch.Tensor, error: Exception) -> None:
        """Join exactly one protocol for a rank-local validation failure."""
        group = self._resource_group
        spec = group.specification
        if self.ep_size == 1:
            return
        if group.resources is None:
            self._reset_unbound_layout()
            self._reject_execution_binding(error)
        elif spec["fuse_route_metadata"]:
            group.resources.reject_fused_route(hidden, error)
        elif spec["device_replica_planner"] or spec.get("host_replica_planner"):
            group.resources.placement.reject_input(error)
        else:
            resources = group.resources
            _reject_route_input(resources.spec, resources.heap_manager.device, error, invalid_callback=True)

    @contextmanager
    def _prepare_invocation(self, hidden_states, topk_ids, topk_weights, tokens_per_expert, expert_weights,
                            shared_expert_weights=None, *, framework_callbacks=0, receive_bound=None):
        """Validate inputs and yield the prepared route with its execution resources."""
        hidden_flat, weights, shared_weights = self._prepare_forward_inputs(
            hidden_states, topk_ids, topk_weights, expert_weights, shared_expert_weights,
            tokens_per_expert=tokens_per_expert,
        )
        weight_error = weights is None
        try:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("MegaMoe push heap growth and dynamic tokens do not support graph capture")
            resources = self._get_execution_resources(hidden_flat)
        except Exception:
            self._reset_unbound_layout()
            raise
        shared = {} if shared_expert_weights is None else {"shared_expert_weights": shared_expert_weights}
        shared_tilings = None
        tiling_error = None
        if shared and not weight_error:
            with_backward = torch.is_grad_enabled() and any(
                tensor.requires_grad
                for tensor in (hidden_states, topk_weights, *expert_weights, *shared_expert_weights)
            )
            try:
                shared_tilings = self._backend.prepare_shared_tilings(
                    resources.spec, hidden_flat.shape[0], hidden_flat.device, with_backward=with_backward,
                )
            except ValueError as error:
                if self.ep_size == 1:
                    raise
                if (resources.spec.fuse_route_metadata or resources.spec.device_replica_planner
                        or getattr(resources.spec, "host_replica_planner", False)):
                    self._reject_device_input(hidden_flat, error)
                    raise
                tiling_error = error
        prepare_execution, prepare_local = _shared_route_callbacks(resources, hidden_flat, shared_tilings)
        shared.update(_invocation_options(receive_bound, framework_callbacks))
        with prepare_expert_invocation(
            hidden_flat, topk_ids, topk_weights, tokens_per_expert, expert_weights, resources,
            weight_error=weight_error, tiling_error=tiling_error, planner=self._planner,
            prepare_execution=prepare_execution, prepare_local=prepare_local, **shared,
        ) as route:
            if shared_weights is not None:
                route = replace(route, shared_tilings=shared_tilings, shared_weights=shared_weights)
            yield hidden_flat, weights, resources, route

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
