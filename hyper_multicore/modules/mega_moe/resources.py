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
from collections.abc import Callable, Mapping
from dataclasses import replace
import os
from pathlib import Path
import socket
from typing import Any
import torch
import torch.distributed as dist
from hyper_multicore import _collective, shmem
from hyper_multicore._device import device_ub_bytes
from hyper_multicore._loader import load_torch_npu, query_npu_arch
from hyper_multicore.torch import ops as multicore_ops
from . import transport as moe_transport
from .execution import uses_staged_graph
from .formats import operands
from .heap_manager import _default_udma_qp_count, _get_heap_manager, _workspace_layout
from .hot_replica.bf16.native import replica_mte_edges, load_bridge, load_replica_capabilities
from .hot_replica.bf16.resources import DeviceBF16Placement
from .hot_replica.bf16.host import HostBF16Placement
from .indexed.launch import _require_mxfp8_capability
from .hot_replica.mx_adapter import MXPlacementResources
from .hot_replica.mx_gradient import GRADIENT_HELPERS, replica_qp_count
from .schedule import MX_GRADIENT_CUBE_CORES
from .spec import MegaMoeSpec, bind_mega_moe_spec, is_indexed_bf16
from .workspace import MegaMoeWorkspace, _workspace_event_experts


def _bf16_replica_arch(tensor: torch.Tensor) -> int:
    """Validate the input and supported hardware before probing the native runtime."""
    if tensor.device.type != "npu" or tensor.dtype != torch.bfloat16:
        raise ValueError("BF16 HotReplica requires a BF16 NPU input")
    load_torch_npu()
    index = torch.npu.current_device() if tensor.device.index is None else tensor.device.index
    name, arch = torch.npu.get_device_name(index).lower(), query_npu_arch(index)
    is_a3 = arch == 2201 and any(part in name for part in ("910_93", "910c"))
    if not is_a3 and arch != 3510:
        supported = "ascend910_93 or Ascend950"
        raise ValueError(f"BF16 HotReplica requires {supported}, device {index} reports {name} and NPU_ARCH={arch}")
    return arch


def _require_bf16(tensor, *, dispatch_mode: str = "push") -> bool:
    """Check the classic BF16 placement and gradient-band protocol."""
    arch = _bf16_replica_arch(tensor)
    capabilities = load_replica_capabilities(arch)
    if not capabilities.get("bf16_device_placement"):
        raise RuntimeError("The loaded artifact lacks BF16 device placement")
    if arch == 3510:
        if not capabilities.get("bf16_replica_fp32_return"):
            raise RuntimeError("The loaded Ascend950 artifact lacks BF16 device gradient return")
        return False
    if dispatch_mode == "pull" and not capabilities.get("bf16_pull_runtime_rows", False):
        raise RuntimeError("BF16 HotReplica Pull on ascend910_93 requires a wheel with runtime-row GET support")
    return bool(capabilities.get("bf16_replica_partials", False))


def _without_route_ub(spec):
    """Only standalone permutations can be lowered without the device UB size."""
    if (spec.device_replica_planner or spec.route_mode == "bounded_device"
            or is_indexed_bf16(spec)
            or "mxfp8" in (spec.forward_dispatch_dtype, spec.backward_dispatch_dtype)
            or spec.shared_single_axis or spec.reduction_cores):
        raise ValueError(
            "The selected MegaMoE configuration requires a packaged UB size for every EP device "
            "(bounded routing, low-precision Dispatch, ordered reduction or shared quantization)."
        )
    return moe_transport.without_indexed_rows(spec)


def _require_device_route_ops(ordered, top_k):
    """Check the public placement and reduction contract before entering a kernel."""
    # A first-use HotReplica call can precede every ordinary Torch operator.
    multicore_ops._load_native()  # pylint: disable=protected-access
    if not hasattr(torch.ops.hyper_multicore, "capacity_replica_route_k64"):
        raise RuntimeError("The loaded artifact lacks K64 replica capacity repair")
    # Older fused MXFP8 kernels accept MoonEP Top8 only, even for indexed
    # Push. The general ordered reduction was added with the extended ABI.
    reduction = "mx_top8_ordered_sum" if top_k == 8 else "ordered_route_sum"
    if ordered and not hasattr(torch.ops.hyper_multicore, reduction):
        raise RuntimeError(f"The loaded artifact lacks ordered Top-{top_k} replica reduction")


def _require_indexed_replica(spec):
    """Mapped peers and UDMA have distinct edge providers."""
    if moe_transport.uses_mte_indexing(spec):
        # The mapped worker advertises its own capability in _initial_plan.
        return
    edges_op = getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_device_edges", None)
    if edges_op is None or not edges_op():
        raise RuntimeError("The loaded A5 staged worker lacks device replica edge support")


def _require_device_replica(spec, bf16_partials, slots):
    """Check the selected executor before asymmetric publication."""
    if uses_staged_graph(spec.graph_kind):
        _require_indexed_replica(spec)
        return
    if spec.architecture == 3510 and spec.partial_weight_grad_dtype != "float32":
        raise ValueError("Ascend950 BF16 HotReplica requires float32 partial weight gradients")
    if (spec.architecture == 2201 and spec.transport_engine != "mte") or spec.hidden_size * spec.intermediate_size % 16:
        raise ValueError("Device BF16 HotReplica requires MTE and aligned BF16 projections")
    if spec.partial_weight_grad_dtype != "float32" and not bf16_partials:
        raise RuntimeError("The loaded artifact lacks BF16 partial-gradient bands")
    if 2 * spec.hidden_size * spec.intermediate_size * spec.local_experts > 2**31 - 1:
        raise ValueError("Device BF16 HotReplica projection offsets must fit INT32")
    bridge = load_bridge()
    # Older prototypes accepted a boolean partial dtype and inferred the
    # destination dtype from a per-rank scratch pointer. Never bind that ABI.
    if (getattr(bridge, "replica_launch_version", None) != 2 or
            not all(hasattr(bridge, name) for name in ("replica_role_words", "replica_gradient_bands"))):
        raise RuntimeError("The loaded artifact lacks device BF16 replica execution")
    bridge.replica_role_words(spec.ep_size, spec.local_experts, slots)


def _require_mx(tensor, cube_cores):
    """Check the device and helper budget before SHMEM initialization."""
    if tensor.device.type != "npu" or tensor.dtype != torch.bfloat16:
        raise ValueError("MXFP8 HotReplica requires BF16 input on Ascend950")
    load_torch_npu()
    index = torch.npu.current_device() if tensor.device.index is None else tensor.device.index
    if query_npu_arch(index) != 3510:
        raise ValueError("MXFP8 HotReplica requires Ascend950")
    if cube_cores != MX_GRADIENT_CUBE_CORES:
        raise ValueError(f"MXFP8 HotReplica requires {MX_GRADIENT_CUBE_CORES} Cube cores, got {cube_cores}")


def require_capability(
    tensor: torch.Tensor, spec: MegaMoeSpec, *,
    prepare_workspace: Callable[[], None] | None = None,
) -> tuple[bool, tuple[int, ...]]:
    """Converge artifact checks and local workspace sizing before any Heap collective."""
    local_error, bf16_partials, node = None, False, ""
    try:
        if spec.graph_kind == "classic":
            bf16_partials = _require_bf16(tensor, dispatch_mode=spec.dispatch_mode)
        elif operands(spec).uses_scales:
            _require_mx(tensor, spec.num_cube_cores)
        else:
            # The staged worker checks its row provider and return protocol after binding SHMEM.
            _bf16_replica_arch(tensor)
        if prepare_workspace is not None:
            prepare_workspace()
        try:
            node = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        except OSError:
            pass
        node = node or socket.gethostname()
    except Exception as error:  # pylint: disable=broad-exception-caught
        local_error = error
    failure = None if local_error is None else _collective.failure_report(local_error)
    reports = _collective.exchange(
        (bf16_partials, node, failure), group=spec.ep_group,
        failure_prefix="HotReplica capability failed while converging ranks",
    )
    capabilities, nodes, failures = zip(*reports)
    if any(failure is not None for failure in failures):
        details = _collective.format_collective_failures(failures)
        raise RuntimeError(f"HotReplica capability failed on {details}") from local_error
    labels = {node: rank for rank, node in enumerate(dict.fromkeys(nodes))}
    return all(capabilities), tuple(labels[node] for node in nodes)


def _agree_configuration(ep_size, group, manifest, has_ub, local_error):
    """Use the same first-binding vote even if one device cannot produce its manifest."""
    failure = None if local_error is None else _collective.failure_report(local_error)
    reports = [None] * ep_size
    dist.all_gather_object(reports, (manifest, has_ub, failure), group=group)
    manifests, capabilities, failures = zip(*reports)
    if any(failures):
        details = _collective.format_collective_failures(failures)
        stage = "device binding" if None in manifests else "UB capacity lookup"
        raise RuntimeError(f"MegaMoE {stage} failed on {details}") from local_error
    if any(peer != manifest for peer in manifests):
        raise ValueError("MegaMoe resource configurations differ across EP ranks")
    return all(capabilities)


def _bind_device(specification, tensor):
    """Keep local hardware queries ahead of the first workspace collective."""
    try:
        return bind_mega_moe_spec(specification, tensor)
    except Exception as error:
        if specification["ep_size"] > 1:
            _agree_configuration(specification["ep_size"], specification["ep_group"], None, False, error)
        raise


def _compact_classic_pull(spec, placement, staged):
    """Use compact replica Pull only for the classic direct-MTE graph."""
    if placement and not staged and spec.architecture == 2201 and spec.dispatch_mode == "pull":
        return replace(spec, compact_pull=True)
    return spec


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
        joint_weight_source: Mapping[str, Any] | None = None,
    ) -> None:
        """Bind resources once to the first NPU tensor."""
        bound_specification = {**specification, "expert_weight_layout": expert_weight_layout}
        self.spec = _bind_device(bound_specification, tensor)
        self._token_capacity = self.spec.local_num_tokens
        self._plans = {}
        self._joint_weight_source = joint_weight_source
        has_route_ub = self._validate_distributed_configuration(active_specifications, device=tensor.device)
        if not has_route_ub:
            self.spec = _without_route_ub(self.spec)
        # Agree on optional stages before any HotReplica-only collective.
        host = specification.get("host_replica_planner", False)
        placement = specification.get("device_replica_planner", False) or host
        staged = placement and uses_staged_graph(self.spec.graph_kind)
        self.spec = _compact_classic_pull(self.spec, placement, staged)
        self.heap_manager = None
        device_class = MXPlacementResources if staged else DeviceBF16Placement
        if host:
            device_class = HostBF16Placement
        added_specifications, replica_bf16_partials, rank_nodes = self._reserve_workspace(
            tensor, specification, active_specifications, has_route_ub, device_class,
        )
        attached = False
        self.plan = None
        self.workspace = None
        try:
            attached = self.heap_manager.attach_runtime()
            # This probe is itself collective. Never put it after a rank-local
            # construction step inside the error agreement below.
            edges = replica_mte_edges(tensor, self.heap_manager) if placement else ()
            if edges and (not staged or self.spec.architecture == 2201):
                raise RuntimeError("Device BF16 HotReplica requires direct MTE access between all ranks")

            def construct() -> None:
                """Build and bind local resources before converging construction results."""
                self.spec = moe_transport.bind_runtime_transport(
                    self.spec,
                    dual_qp=specification.get("udma_dual_qp", False),
                    paired_put=specification.get("pair_peer_puts", False),
                )
                if staged and not moe_transport.uses_mte_indexing(self.spec):
                    if self.spec.transport_engine != "udma":
                        raise ValueError("Staged HotReplica on Ascend950 requires mte_udma")
                    if replica_qp_count(shmem.debug_state()["config"]) <= GRADIENT_HELPERS:
                        _require_mxfp8_capability("replica_shared_qp")
                if placement:
                    if not host:
                        _require_device_route_ops(specification["ordered_replica"], self.spec.top_k)
                    slots = specification["replica_slots_per_rank"] or self.spec.local_experts
                    _require_device_replica(self.spec, replica_bf16_partials, slots)
                self.plan = self._initial_plan(tensor)
                self.workspace = MegaMoeWorkspace(
                    shared=shared, event_experts=_workspace_event_experts(specification) if placement else None,
                )
                self.workspace.transport_engine = self.spec.transport_engine
                self.workspace.capacity_floor = self.heap_manager.bind(self.workspace, self.spec, specification)
                self.workspace.heap_manager = self.heap_manager
                self.spec = self.heap_manager.workspace_spec(self.workspace)
                self._token_capacity = self.spec.local_num_tokens
                self.placement = None
                if placement:
                    self.placement = device_class(
                        self, replica_slots_per_rank=slots,
                        dedicated_bank=specification.get("replica_bank") == "dedicated",
                        receive_percent=specification["receive_percent"], rank_nodes=rank_nodes, mte_edges=edges,
                    )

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

    def _reserve_workspace(self, tensor, specification, active_specifications, has_route_ub, device_class):
        """Size locally in the HotReplica vote, then enter Heap reservation on every rank."""
        reservations, bank_bytes = (), 0

        def prepare() -> None:
            """Calculate the rank's layout before voting on the shared reservation."""
            nonlocal reservations, bank_bytes
            self.heap_manager = _get_heap_manager(self.spec.ep_group, tensor)
            # A host plan may stay home-only. Its first actual placement reserves the bank with the workspace.
            if self.spec.device_replica_planner:
                bank_bytes = device_class.initial_bank_bytes(self, tensor, specification)
            needs_udma = any(item.get("fuse_token_permute") and item.get("precision") != "bf16"
                             for item in active_specifications)
            allow_indexed = has_route_ub and (not needs_udma or moe_transport.can_reserve_indexed_dispatch())
            reservations = tuple(
                (item, _workspace_layout(item, tensor.dtype, defer_push=item is self._joint_weight_source,
                                         allow_indexed_dispatch=(
                                             allow_indexed or (has_route_ub and item.get("precision") == "bf16"))))
                for item in active_specifications
            )

        partials, nodes = False, ()
        if specification.get("device_replica_planner") or specification.get("host_replica_planner"):
            partials, nodes = require_capability(
                tensor, self.spec, prepare_workspace=prepare,
            )
        else:
            prepare()
        added = self.heap_manager.reserve(
            reservations,
            initial_bank_bytes=bank_bytes,
            allow_resize=any(item.get("dispatch_mode", "push") == "push" or item.get("auto_tokens", False)
                             for item in active_specifications),
        )
        return added, partials, nodes

    def route_spec(self, experts: int | None) -> MegaMoeSpec:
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
                self.placement.receive_percent,
            )
        )
        return (
            "mega_moe", placement_signature, self.spec.local_num_tokens, self.spec.hidden_size,
            self.spec.intermediate_size, self.spec.num_experts, self.spec.top_k,
            self.spec.receive_capacity, self.spec.ep_size, self.spec.dispatch_mode,
            self.spec.expert_weight_layout, self.spec.apply_probs_before_fc2, self.spec.partial_weight_grad_dtype,
            self.spec.activation_parameters,
            self.spec.max_receive_rows, self.spec.device_replica_planner,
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
            self.spec.graph_kind, self.spec.fuse_token_permute, self.spec.fuse_token_unpermute,
            self.spec.fuse_backward_epilogue, self.spec.reduction_cores, self.spec.recompute,
            self.spec.indexed_joint, self.spec.compact_transport, self.spec.separate_replay_receive,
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
            spec.get("device_replica_planner") or spec.get("route_mode") == "bounded_device"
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
                  "max_receive_rows", "device_replica_planner", "host_replica_planner", "receive_percent",
                  "graph_kind", "fuse_backward_epilogue", "planner_key", "replica_bank", "recompute",
                  "indexed_joint", "compact_transport", "separate_replay_receive")
        # BF16 is the sole supported dtype; the literal tags also identify the protocol.
        manifest = ("dynamic_tokens_v4", "bfloat16", self.spec.expert_weight_layout, self.spec.architecture,
                    tuple(tuple(spec.get(key) for key in fields) for spec in specifications))
        if self.spec.architecture == 3510:
            default_qps = _default_udma_qp_count(specifications) or 2
            manifest = (*manifest[:-1], os.environ.get("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", str(default_qps)),
                        os.environ.get("HYPER_MULTICORE_SHMEM_UDMA_LOCAL_ROUTE", "auto"), manifest[-1])
        return _agree_configuration(self.spec.ep_size, self.spec.ep_group, manifest, has_ub, local_error)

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
