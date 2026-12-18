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
"""Precision-independent workspace, lease and distributed resource ownership."""
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
import socket
from typing import Any
import torch
import torch.distributed as dist
from hyper_multicore import _collective
from hyper_multicore._device import device_ub_bytes
from hyper_multicore._loader import load_torch_npu, query_npu_arch
from . import transport as moe_transport
from .heap_manager import _get_heap_manager, _workspace_layout
from .hot_replica.bf16.native import load_replica_capabilities
from .hot_replica.bf16.resources import PlacementResources
from .spec import MegaMoeSpec, bind_mega_moe_spec
from .workspace import MegaMoeWorkspace, _workspace_event_experts


def _require_a3(tensor, *, dispatch_mode: str = "push") -> bool:
    """Require ascend910_93 within NPU_ARCH=2201 for HotReplica."""
    if tensor.device.type != "npu" or tensor.dtype != torch.bfloat16:
        raise ValueError("HotReplica requires BF16 input on ascend910_93 (NPU_ARCH=2201)")
    load_torch_npu()
    index = torch.npu.current_device() if tensor.device.index is None else tensor.device.index
    name, arch = torch.npu.get_device_name(index).lower(), query_npu_arch(index)
    if arch != 2201 or not any(part in name for part in ("910_93", "910c")):
        raise ValueError(
            f"HotReplica requires ascend910_93 (NPU_ARCH=2201); "
            f"device {index} reports {name} and NPU_ARCH={arch}"
        )
    capabilities = load_replica_capabilities(arch)
    if dispatch_mode == "pull" and not capabilities.get("bf16_pull_runtime_rows", False):
        raise RuntimeError("BF16 HotReplica Pull on ascend910_93 requires a wheel with runtime-row GET support")
    return bool(capabilities.get("bf16_replica_partials", False))


def require_capability(
    tensor: torch.Tensor, group: torch.distributed.ProcessGroup, *, dispatch_mode: str = "push",
) -> tuple[bool, tuple[int, ...]]:
    """Agree on the device artifacts and node labels before planning any route."""
    local_error, bf16_partials = None, False
    try:
        bf16_partials = _require_a3(tensor, dispatch_mode=dispatch_mode)
    except Exception as error:  # pylint: disable=broad-exception-caught
        local_error = error
    try:
        node = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        node = ""
    failure = None if local_error is None else _collective.failure_report(local_error)
    reports = _collective.exchange(
        (bf16_partials, node or socket.gethostname(), failure), group=group,
        failure_prefix="HotReplica capability failed while converging ranks",
    )
    capabilities, nodes, failures = zip(*reports)
    if any(failure is not None for failure in failures):
        details = _collective.format_collective_failures(failures)
        raise RuntimeError(f"HotReplica capability failed on {details}") from local_error
    labels = {node: rank for rank, node in enumerate(dict.fromkeys(nodes))}
    return all(capabilities), tuple(labels[node] for node in nodes)


class _MegaMoeExecutionResources:
    """Own one shape-bound plan and workspace in the shared SHMEM lifecycle."""

    @torch.inference_mode(False)
    def __init__(
        self,
        specification: dict[str, Any],
        tensor: torch.Tensor,
        *,
        expert_weight_layout: str,
        shared: bool,
        active_specifications: tuple[Mapping[str, Any], ...],
    ) -> None:
        """Bind resources once to the first NPU tensor."""
        bound_specification = {**specification, "expert_weight_layout": expert_weight_layout}
        self.spec = bind_mega_moe_spec(bound_specification, tensor)
        self._token_capacity = self.spec.local_num_tokens
        self._plans = {}
        has_route_ub = self._validate_distributed_configuration(active_specifications, device=tensor.device)
        if not has_route_ub:
            if (self.spec.route_mode == "bounded_device"
                    or "mxfp8" in (self.spec.forward_dispatch_dtype, self.spec.backward_dispatch_dtype)
                    or self.spec.shared_single_axis or self.spec.reduction_cores):
                raise ValueError(
                    "The selected MegaMoE configuration requires a packaged UB size for every EP device "
                    "(bounded routing, low-precision Dispatch, ordered reduction or shared quantization)."
                )
            self.spec = replace(self.spec, fuse_token_permute=False, fuse_token_unpermute=False)
        # Agree on optional stages before any HotReplica-only collective.
        placement = specification.get("hot_replica", False)
        replica_bf16_partials = False
        rank_nodes = ()
        if placement:
            replica_bf16_partials, rank_nodes = require_capability(
                tensor, specification["ep_group"],
                dispatch_mode=self.spec.dispatch_mode,
            )
            if self.spec.architecture == 2201 and self.spec.dispatch_mode == "pull":
                self.spec = replace(self.spec, compact_pull=True)
        has_indexed_dispatch = any(item.get("fuse_token_permute") for item in active_specifications)
        allow_indexed_dispatch = not has_indexed_dispatch or (
            has_route_ub and moe_transport.can_reserve_indexed_dispatch()
        )
        reservations = tuple(
            (item, _workspace_layout(item, tensor.dtype, allow_indexed_dispatch=allow_indexed_dispatch))
            for item in active_specifications
        )
        self.heap_manager = _get_heap_manager(self.spec.ep_group, tensor)
        added_specifications = self.heap_manager.reserve(
            reservations,
            allow_resize=any(item.get("dispatch_mode", "push") == "push" or item.get("auto_tokens", False)
                             for item in active_specifications),
        )
        attached = False
        self.plan = None
        self.workspace = None
        try:
            attached = self.heap_manager.attach_runtime()

            def construct() -> None:
                """Build and bind local resources before converging construction results."""
                self.spec = moe_transport.bind_runtime_transport(
                    self.spec,
                    dual_qp=specification.get("udma_dual_qp", False),
                    paired_put=specification.get("pair_peer_puts", False),
                )
                self.plan = self._initial_plan(tensor)
                self.workspace = MegaMoeWorkspace(
                    shared=shared, event_experts=_workspace_event_experts(specification) if placement else None,
                )
                self.workspace.transport_engine = self.spec.transport_engine
                self.workspace.capacity_floor = self.heap_manager.bind(self.workspace, self.spec, specification)
                self.workspace.heap_manager = self.heap_manager
                self.spec = self.heap_manager.workspace_spec(self.workspace)
                self._token_capacity = self.spec.local_num_tokens

            _collective.collective_call(
                construct, stage="MegaMoe resource construction", group=self.heap_manager.root_group,
            )
        except Exception:
            self.heap_manager.rollback_reservations(added_specifications, self.workspace)
            if attached and not self.heap_manager.workspaces:
                self.heap_manager.detach_runtime()
            raise
        self._closed = False
        self._workspace_closed = False
        self.placement = None
        if placement:
            self.placement = PlacementResources(
                self, specification, shared, bf16_partials=replica_bf16_partials, rank_nodes=rank_nodes,
            )

    def _route_spec(self, experts: int | None) -> MegaMoeSpec:
        """Change the graph's logical width within the same physical workspace."""
        spec = self.spec
        if experts is None or experts == spec.num_experts:
            return spec
        limit = self.workspace.event_experts or spec.num_experts
        if not spec.num_experts < experts <= limit or experts % spec.ep_size:
            raise ValueError("HotReplica route geometry exceeds the shared workspace")
        return replace(spec, num_experts=experts)

    def ensure_capacity(self, maximum_received_slots: int) -> None:
        """Submit a larger layout for the validated route.

        Args:
            maximum_received_slots: Maximum destination load from the root count exchange.
        """
        self.heap_manager.ensure_capacity(self.workspace, maximum_received_slots)

    def lifecycle_signature(self) -> tuple[Any, ...]:
        """Identify allocations independently of process-local group addresses."""
        placement_signature = (
            None if self.placement is None else (
                self.placement.dedicated_bank,
                self.placement.replica_slots_per_rank,
                self.placement.receive_capacity_percent,
                self.placement.cross_node_cost,
            )
        )
        return (
            "mega_moe", placement_signature, self.spec.local_num_tokens, self.spec.hidden_size,
            self.spec.intermediate_size, self.spec.num_experts, self.spec.top_k,
            self.spec.receive_capacity, self.spec.ep_size, self.spec.dispatch_mode,
            self.spec.expert_weight_layout, self.spec.apply_probs_before_fc2, self.spec.partial_weight_grad_dtype,
            self.spec.activation_parameters,
            self.spec.precision, self.spec.transport_engine, self.spec.ready_depth, self.spec.prioritize_routed,
            self.spec.udma_dual_qp, self.spec.pair_peer_puts,
            self.spec.schedule_policy, self.spec.lowering,
            self.spec.forward_dispatch_dtype, self.spec.backward_dispatch_dtype, self.spec.input_replay_dtype,
            self.spec.early_replay_quant_experts,
            self.spec.forward_schedule, self.spec.backward_schedule,
            self.spec.initial_capacity_factor, self.spec.capacity_growth_factor,
            self.spec.dispatch_split, self.spec.combine_split, self.spec.compute_split,
            self.spec.max_local_num_tokens, self.spec.auto_tokens, self.spec.route_mode,
            self.spec.device_route_token_bound, self.spec.device_route_receive_factor, self.spec.fuse_route_metadata,
            self.spec.fuse_token_permute, self.spec.recompute.permute,
        )

    def prepare_auto_workspace(self, tokens: int, received: int) -> None:
        """Commit physical capacity before taking a pull lease and publishing source rows.

        Standalone Pull publishes during preparation. Fused Pull claims at launch.

        Args:
            tokens: Aligned group input length or configured source bound.
            received: Group-maximum received route rows or bounded capacity.
        """
        physical_spec = self.heap_manager.ensure_token_capacity(self.workspace, tokens, received)
        self.workspace.ensure(physical_spec, self.heap_manager.dtype, self.heap_manager.device)
        self._token_capacity = physical_spec.local_num_tokens
        if self.spec.dispatch_mode == "pull" and not self.spec.fuse_route_metadata:
            self.workspace.claim()

    def prepare_forward(self, tokens: int, capacity: int, rows: torch.Tensor) -> Any:
        """Optionally prepare backend-owned, count-independent per-call storage."""
        del tokens, capacity, rows

    def can_close(self) -> bool:
        """Report whether neither an active call nor a backward graph needs buffers."""
        return ((self._workspace_closed or self.workspace.can_close())
                and (self.placement is None or self.placement.can_close()))

    def _validate_distributed_configuration(
        self, specifications: tuple[Mapping[str, Any], ...], *, device: torch.device | None = None,
    ) -> bool:
        """Agree on allocation manifests and UB-dependent routing before reserving memory."""
        needs_ub = any(
            spec.get("route_mode") == "bounded_device"
            or "mxfp8" in (spec.get("forward_dispatch_dtype"), spec.get("backward_dispatch_dtype"))
            or spec.get("shared_single_axis") or spec.get("fuse_token_permute")
            for spec in specifications
        )
        has_ub, local_error = True, None
        if needs_ub:
            try:
                index = torch.device(device).index if device is not None else None
                index = torch.npu.current_device() if index is None else index
                size = device_ub_bytes(index)
                has_ub = size is not None and size > 0
            except Exception as error:  # pylint: disable=broad-exception-caught
                # Converge lookup errors before any rank enters symmetric allocation.
                local_error = error
        if self.spec.ep_size == 1:
            if local_error is not None:
                raise local_error
        else:
            has_ub = self._agree_distributed_configuration(specifications, has_ub, local_error)
        return has_ub

    def _agree_distributed_configuration(
        self, specifications: tuple[Mapping[str, Any], ...], has_ub: bool, local_error: Exception | None,
    ) -> bool:
        """Keep capability votes separate from the equal configuration fields."""
        fields = ("local_num_tokens", "max_local_num_tokens", "hidden_size", "intermediate_size",
                  "num_experts", "top_k", "initial_capacity_factor", "capacity_growth_factor", "dispatch_mode",
                  "dispatch_split", "combine_split", "activation_parameters",
                  "apply_probs_before_fc2", "token_reduction", "partial_weight_grad_dtype", "expert_weight_layout",
                  "shared_intermediate_size", "shared_stage_endpoints", "shared_single_axis",
                  "ep_size", "auto_tokens", "route_mode", "device_route_token_bound",
                  "device_route_receive_factor", "fuse_route_metadata",
                  "fuse_token_permute", "fuse_token_unpermute", "forward_dispatch_dtype", "backward_dispatch_dtype",
                  "precision", "transport_engine", "udma_dual_qp", "pair_peer_puts",
                  "ready_depth", "prioritize_routed", "schedule_policy", "lowering", "compute_split",
                  "shared_compute_split", "input_replay_dtype", "early_replay_quant_experts",
                  "forward_schedule", "backward_schedule", "batch_experts", "nominal_schedule",
                  "hot_replica", "planner_key", "replica_bank", "recompute")
        # BF16 is the sole supported dtype; the literal tags also identify the protocol.
        manifest = ("dynamic_tokens_v4", "bfloat16", self.spec.expert_weight_layout, self.spec.architecture,
                    tuple(tuple(spec.get(key) for key in fields) for spec in specifications))
        failure = None if local_error is None else _collective.failure_report(local_error)
        reports = [None] * self.spec.ep_size
        dist.all_gather_object(reports, (manifest, has_ub, failure), group=self.spec.ep_group)
        if any(report[0] != manifest for report in reports):
            raise ValueError("MegaMoe resource configurations differ across EP ranks")
        _, capabilities, failures = zip(*reports)
        if any(failures):
            details = _collective.format_collective_failures(failures)
            raise RuntimeError(f"MegaMoE UB capacity lookup failed on {details}") from local_error
        return all(capabilities)

    def close(self) -> None:
        """Release the workspace and leave the shared SHMEM lifecycle."""
        if self._closed:
            return
        if self.placement is not None:
            self.placement.close()
        if not self._workspace_closed:
            self.heap_manager.close_workspace(self.workspace)
            self._workspace_closed = True
        self._plans.clear()
        self._closed = True

    def _initial_plan(self, tensor):
        raise NotImplementedError("Precision backend must supply an initial plan")
