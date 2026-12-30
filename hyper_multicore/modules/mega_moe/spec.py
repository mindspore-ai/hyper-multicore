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
"""Validated shape, topology, and hardware specification for MegaMoe."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.distributed as dist

from hyper_multicore._core_spec import get_device_core_spec
from hyper_multicore._loader import query_npu_arch, validate_native_compatibility
from hyper_multicore._native_manifest import select_shmem_backend
from hyper_multicore.scheduler.config import ATOMIC_ADD_VALUE_LEN, EVENT_INVALID_ID, align_event_capacity
from .capabilities import indexed_features
from .capacity import _DEFAULT_CAPACITY_FACTOR
from .execution import select_graph, uses_staged_graph
from .formats import operands
from .numerics import SiTUGLUParameters, SwiGLUParameters, uses_packed_situ
from .recompute import MegaMoeRecomputeOptions

if TYPE_CHECKING:
    from hyper_multicore.experimental import PhaseScheduleOptions


_COMMUNICATION_SPLIT = 128


class SharedForwardStage(str, Enum):
    """Stage names used by the forward shared graph and scheduler options."""

    QUANT_X = 'quant_x'
    UP = 'up'
    SWIGLU_QUANT = 'swiglu_quant'
    DOWN = 'down'


class SharedBackwardStage(str, Enum):
    """Stage names used by the backward shared graph and scheduler options."""

    QUANT_DY = 'quant_dy'
    RESTORE_ACTIVATION = 'restore_activation'
    DW2 = 'dw2'
    DA = 'da'
    SWIGLU_GRAD_QUANT = 'swiglu_grad_quant'
    DW1 = 'dw1'
    DX = 'dx'


# Routed completion, one event per logical stage and up to four Stream-K partial events.
_SHARED_EXPERT_EVENTS = 1 + len(SharedBackwardStage) + 4


def is_indexed_joint(spec: MegaMoeSpec) -> bool:
    """Only the dual-bank joint frontend enables indexed joint BF16 execution."""
    return bool(getattr(spec, "indexed_joint", False))


def is_indexed_bf16(spec: MegaMoeSpec) -> bool:
    """Older MX graph plans without an explicit precision use packed operands."""
    return getattr(spec, "fuse_token_permute", False) and not operands(spec).uses_scales


def expert_event_layout(
    num_experts: int, ep_size: int, graph_kind: str = 'classic', shared_intermediate_size: int | None = None,
    *, shared_events: int = _SHARED_EXPERT_EVENTS,
) -> tuple[int, int]:
    """Return the capacity and the shared event cursor for either direction."""
    return _event_layout(num_experts, ep_size, shared_intermediate_size, shared_events,
                         staged=uses_staged_graph(graph_kind))


def staged_event_layout(spec: MegaMoeSpec, *, shared_events: int = _SHARED_EXPERT_EVENTS) -> tuple[int, int]:
    """Use the staged graph's event layout for both packed and dense operands."""
    return _event_layout(spec.num_experts, spec.ep_size, spec.shared_intermediate_size, shared_events, staged=True)


def _event_layout(num_experts, ep_size, shared_intermediate_size, shared_events, *, staged):
    """Reserve counters using the stages materialized by the selected graph."""
    if ep_size <= 0 or num_experts <= 0 or num_experts % ep_size:
        raise ValueError("num_experts must be positive and divisible by ep_size")
    compute_stages = 7 if staged else 3
    # Route and compute events, followed by termination and separate ready/completion atomic writes.
    routed_slots = num_experts + compute_stages * (num_experts // ep_size) + 4 + 2 * ATOMIC_ADD_VALUE_LEN
    if staged:
        # A fused input replay has an independent Dispatch counter per expert.
        # Keep this geometry identical in forward, replay and backward launches.
        # Banded replica Push reuses four local banks for waves and needs
        # two more for replay. The Dispatch credits are per destination slot.
        local = num_experts // ep_size
        routed_slots += max(num_experts + local, 6 * local + 1) + 1 + ATOMIC_ADD_VALUE_LEN
    # Place the shared events at the end, allowing a full atomic write at the last event.
    shared_slots = (max(_SHARED_EXPERT_EVENTS, shared_events) + ATOMIC_ADD_VALUE_LEN - 1
                    if shared_intermediate_size is not None else 0)
    capacity = align_event_capacity(routed_slots + shared_slots)
    return capacity, capacity - shared_slots if shared_slots else EVENT_INVALID_ID


@dataclass(frozen=True)
class MegaMoeSpec:
    """Shape, capacity, topology, and Device core limits bound on first use."""

    local_num_tokens: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    initial_capacity_factor: float | None
    receive_capacity: int
    ep_size: int
    ep_group: Any | None
    rank_id: int
    num_cube_cores: int
    dispatch_mode: str = "push"
    capacity_growth_factor: float | None = _DEFAULT_CAPACITY_FACTOR
    dispatch_split: int = _COMMUNICATION_SPLIT
    combine_split: int = _COMMUNICATION_SPLIT
    swiglu_split: int = _COMMUNICATION_SPLIT
    partial_weight_grad_dtype: str | None = None
    activation_parameters: SwiGLUParameters | SiTUGLUParameters = field(default_factory=SwiGLUParameters)
    max_local_num_tokens: int | None = None
    schedule_tokens: int | None = None
    expert_weight_layout: str = "EIO"
    auto_tokens: bool = False
    route_mode: Literal["exact", "bounded_device"] = "exact"
    device_route_token_bound: int | None = None
    device_route_receive_factor: float | None = _DEFAULT_CAPACITY_FACTOR
    batch_experts: bool = False
    nominal_schedule: bool = False
    apply_probs_before_fc2: bool = False
    architecture: int = 2201
    precision: str = "bf16"
    transport_engine: str | None = "mte"
    udma_dual_qp: bool = False
    pair_peer_puts: bool = False
    ready_depth: int | None = None
    schedule_policy: str = "auto"
    lowering: str = "auto"
    compact_pull: bool = False
    shared_intermediate_size: int | None = None
    shared_stage_endpoints: tuple[str | None, str | None] = (None, None)
    shared_single_axis: bool = False
    recompute: MegaMoeRecomputeOptions = field(default_factory=MegaMoeRecomputeOptions)
    compute_split: int | None = None
    shared_compute_split: int | None = None
    fuse_backward_epilogue: bool = False
    fuse_token_permute: bool = False
    fuse_route_metadata: bool = False
    forward_dispatch_dtype: str = "bf16"
    backward_dispatch_dtype: str = "bf16"
    input_replay_dtype: str = "bf16"
    fuse_token_unpermute: bool = False
    reduction_cores: int = 0  # FP32 reduction segments. One preserves serial Top-K, zero uses the default kernel.
    prioritize_routed: bool = False
    early_replay_quant_experts: int = 0
    forward_schedule: PhaseScheduleOptions | None = None
    backward_schedule: PhaseScheduleOptions | None = None
    max_receive_rows: int | None = None
    device_replica_planner: bool = False
    # Physical indexed plans add guest slots after these logical experts.
    indexed_home_experts: int = 0
    indexed_joint: bool = False
    separate_replay_receive: bool = False
    compact_transport: bool = False
    indexed_moonep: bool = False
    graph_kind: str | None = None

    def __post_init__(self):
        # Legacy direct constructors omit the graph. Preserve an explicit graph
        # across dataclasses.replace, including temporary changes to row access.
        if self.graph_kind is None:
            graph = select_graph(self.precision, self.fuse_token_permute, self.device_replica_planner)
            object.__setattr__(self, "graph_kind", graph)

    @property
    def dynamic_tokens(self) -> bool:
        """Report variable-length execution with automatic or bounded storage."""
        return self.auto_tokens or self.max_local_num_tokens is not None

    @property
    def plan_tokens(self) -> int:
        """Return schedule coverage independently of reserved source storage."""
        return self.local_num_tokens if self.schedule_tokens is None else self.schedule_tokens

    @property
    def local_experts(self) -> int:
        """Return experts owned by this expert-parallel rank."""
        return self.num_experts // self.ep_size

    @property
    def routed_slots(self) -> int:
        """Return routed rows produced by local Top-K expansion."""
        return self.local_num_tokens * self.top_k


def _device_route_capacity(spec: MegaMoeSpec, tokens: int) -> int:
    """Bound receive storage without reading this invocation's counts to Host."""
    if spec.route_mode != "bounded_device":
        raise ValueError("Device routing capacity requires bounded_device routing")
    if _align_capacity(tokens) * max(spec.hidden_size, spec.top_k) > 2**31 - 1:
        raise ValueError("Device routing source capacity exceeds int32 element offsets")
    rows = tokens * spec.top_k
    if spec.fuse_token_permute or spec.dispatch_mode == "push":
        # A token can select at most one copy of each local expert on a destination.
        max_rows_per_token = spec.ep_size * min(spec.top_k, spec.local_experts)
        rows = math.ceil(tokens * min(spec.top_k * spec.device_route_receive_factor, max_rows_per_token))
    rows = max(128, _align_capacity(rows))
    if rows * spec.hidden_size > 2**31 - 1:
        raise ValueError(f"Device routing receive capacity exceeds int32 element offsets: "
                         f"{rows} rows x {spec.hidden_size} hidden elements")
    return rows


def _route_plan_tokens(tokens: int) -> int:
    """Compile a nonempty tile for the logical source envelope, independent of heap headroom."""
    return max(_COMMUNICATION_SPLIT, _align_capacity(tokens))


def _align_capacity(capacity: int) -> int:
    """Align receive capacity to the baseline compute tile, independent of communication tiles."""
    return (
        (capacity + _COMMUNICATION_SPLIT - 1)
        // _COMMUNICATION_SPLIT
        * _COMMUNICATION_SPLIT
    )


def token_wave_tile_capacity(receive_capacity: int, local_experts: int, compute_split: int) -> int:
    """Bound the number of expert-local Tiles in the receive capacity."""
    active = min(receive_capacity, local_experts)
    return active + (receive_capacity - active) // compute_split


def _resolve_receive_capacity(
    initial_capacity_factor: float | None,
    routed_slots: int,
    ep_size: int,
) -> int:
    """Resolve initial receive rows without exceeding the lossless route bound."""
    factor = 1.0 if initial_capacity_factor is None else initial_capacity_factor
    requested = math.ceil(min(factor, ep_size) * routed_slots)
    return _align_capacity(requested)


def _initial_receive_capacity(specification: Mapping[str, Any]) -> int:
    """Share the fixed-bound or adaptive initial layout with the heap manifest."""
    maximum = specification.get("max_receive_rows")
    if maximum is not None:
        return _align_capacity(maximum)
    return _resolve_receive_capacity(
        specification["initial_capacity_factor"] if specification.get("dispatch_mode", "push") == "push" else None,
        specification["local_num_tokens"] * specification["top_k"],
        specification["ep_size"],
    )


def _grow_receive_capacity(spec: MegaMoeSpec, current: int, required: int) -> int:
    """Return geometric capacity without exceeding the lossless bound."""
    upper = _align_capacity(spec.ep_size * spec.routed_slots)
    if required > upper:
        raise ValueError("MegaMoe route exceeds the lossless token bound")
    requested = max(required, math.ceil(min(upper, current * spec.capacity_growth_factor)))
    return min(upper, _align_capacity(requested))


def _grow_source_capacity(current: int, required: int, factor: float, hidden_size: int, top_k: int) -> int:
    """Size the source token reservation within the descriptor's INT32 range."""
    limit = ((2**31 - 1) // max(hidden_size, top_k) // _COMMUNICATION_SPLIT) * _COMMUNICATION_SPLIT
    return _align_capacity(max(required, math.ceil(min(limit, current * factor))))


def _bind_ep_rank(ep_group, ep_size: int) -> int:
    """Validate the live EP process group and return the local rank."""
    if dist.is_initialized():
        if ep_group is None and dist.get_world_size() > 1:
            raise ValueError("Pass ep_group explicitly for distributed MegaMoeExperts")
        group_size = dist.get_world_size(ep_group)
        rank_id = dist.get_rank(ep_group)
    else:
        if ep_group is not None:
            raise RuntimeError(
                "ep_group cannot be used before torch.distributed initialization."
            )
        group_size = 1
        rank_id = 0
    if group_size != ep_size:
        raise ValueError(
            f"ep_group world size ({group_size}) does not match ep_size ({ep_size})."
        )
    return rank_id


def _validate_piecewise_situ(activation: SiTUGLUParameters, width: int, architecture: int, *,
                             indexed: bool = False) -> None:
    """Old A3 binaries only handle a single packed specialization."""
    if architecture != 2201:
        raise ValueError("Piecewise SiTU requires A3")
    _, backend = select_shmem_backend(validate_native_compatibility()["manifest"], architecture)
    capabilities = backend.get("capabilities", {})
    if indexed and not capabilities.get("indexed_piecewise_situ", False):
        raise RuntimeError("The loaded kernel lacks preweighted indexed SiTU support")
    if capabilities.get("piecewise_situ_tiled", False):
        return
    if uses_packed_situ(activation, width) and capabilities.get("piecewise_situ_fp32", False):
        return
    raise RuntimeError("The loaded kernel lacks piecewise SiTU support for this width and thresholds")


def _bind_activation(specification: Mapping[str, Any], architecture: int):
    """Check the activation on the bound processor before selecting a transport."""
    activation = specification["activation_parameters"]
    if isinstance(activation, SiTUGLUParameters):
        if architecture not in (2201, 3510):
            raise ValueError("SiTUGLU requires NPU_ARCH=2201 or NPU_ARCH=3510")
        activation.validate_bf16()
        if activation.piecewise:
            indexed = specification.get("fuse_token_permute") and not specification.get("indexed_joint")
            if indexed and specification.get("compute_split") is not None:
                raise ValueError("Preweighted indexed SiTU requires whole-expert scheduling")
            _validate_piecewise_situ(activation, specification["intermediate_size"], architecture, indexed=indexed)
        if specification["intermediate_size"] % 16:
            raise ValueError("SiTUGLU intermediate_size must be a multiple of 16")
    return activation


def _initial_transport(specification: Mapping[str, Any], architecture: int) -> str | None:
    """Resolve mapped indexed transport before sizing the bank or acquiring SHMEM."""
    transport_engine = specification.get("transport_engine", "mte")
    if (architecture == 2201 and transport_engine is None and specification.get("precision") == "bf16"
            and specification.get("fuse_token_permute")):
        return "mte"
    return transport_engine


def _bind_execution_options(specification: Mapping[str, Any], architecture: int):
    """Validate architecture-dependent activation, transport and scheduler choices."""
    forward_schedule = specification.get("forward_schedule")
    backward_schedule = specification.get("backward_schedule")
    activation = _bind_activation(specification, architecture)
    transport_engine = _initial_transport(specification, architecture)
    if specification.get("compact_transport") and (architecture != 2201 or transport_engine != "mte"):
        raise ValueError("Compact indexed transport requires A3 MTE")
    indexed = specification.get("fuse_token_permute") and indexed_features(
        architecture, transport_engine, specification.get("precision"))
    if architecture != 3510 and not indexed and (forward_schedule is not None or backward_schedule is not None):
        raise ValueError("MegaMoE phase schedule overrides require NPU_ARCH=3510 or indexed BF16 on 910C")
    if transport_engine == "udma" and architecture != 3510:
        raise ValueError("UDMA expert transport requires NPU_ARCH=3510")

    if specification.get("udma_dual_qp", False) and architecture != 3510:
        raise ValueError("Dual-QP expert transport requires NPU_ARCH=3510")
    if specification.get("udma_dual_qp", False) and transport_engine == "mte":
        raise ValueError("Dual-QP expert transport requires UDMA")
    return transport_engine, activation


def _reduction_segments(specification, core_spec):
    """Use one FP32 segment across all routes for ordered Top-K, regardless of token count."""
    if specification.get("indexed_moonep"):
        return 1
    return core_spec.num_vector_cores if specification.get("token_reduction") == "expert_order_fp32" else 0


def _bind_partial_gradient_dtype(specification, architecture, max_receive_rows):
    """Check platform support before selecting the physical gradient accumulator."""
    bf16_device = specification.get("precision") == "bf16" and specification.get("device_replica_planner")
    if max_receive_rows is not None and architecture != 3510 and not (bf16_device and architecture == 2201):
        raise ValueError("Bounded device routing requires Ascend950")
    partial_dtype = specification.get("partial_weight_grad_dtype")
    if bf16_device and architecture == 3510 and partial_dtype is None:
        partial_dtype = "float32"
    return partial_dtype


def bind_mega_moe_spec(
    specification: Mapping[str, Any],
    tensor: torch.Tensor,
) -> MegaMoeSpec:
    """Bind hardware and process-group values to the first NPU input.

    Args:
        specification: Constructor-validated static resource specification.
        tensor: First input tensor used to resolve device-specific limits.

    Returns:
        Bound specification cached for subsequent forwards.

    Raises:
        ValueError: If the device or EP process group does not match the specification.
        TypeError: If the activation dtype is unsupported.
        RuntimeError: If the device does not report a valid Cube-core count.
    """
    device = torch.device(tensor.device)
    if device.type != "npu":
        raise ValueError(f"MegaMoeExperts requires an NPU input, got {device}.")
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"MegaMoeExperts supports BF16 activations, got {tensor.dtype}.")

    ep_group = specification["ep_group"]
    ep_size = specification["ep_size"]
    rank_id = _bind_ep_rank(ep_group, ep_size)

    device_index = device.index if device.index is not None else torch.npu.current_device()
    core_spec = get_device_core_spec(device_index)
    if specification.get("fuse_route_metadata") and core_spec.num_cube_cores < 2:
        raise ValueError("fuse_route_metadata requires separate Ready and counting workers")
    architecture = query_npu_arch(device_index)
    transport_engine, activation = _bind_execution_options(specification, architecture)
    local_num_tokens = specification["local_num_tokens"]
    top_k = specification["top_k"]
    dispatch_mode = specification.get("dispatch_mode", "push")
    max_receive_rows = specification.get("max_receive_rows")
    partial_dtype = _bind_partial_gradient_dtype(specification, architecture, max_receive_rows)
    return MegaMoeSpec(
        local_num_tokens=local_num_tokens,
        hidden_size=specification["hidden_size"],
        intermediate_size=specification["intermediate_size"],
        num_experts=specification["num_experts"],
        top_k=top_k,
        initial_capacity_factor=specification["initial_capacity_factor"],
        receive_capacity=_initial_receive_capacity(specification),
        ep_size=ep_size,
        ep_group=ep_group,
        rank_id=rank_id,
        num_cube_cores=core_spec.num_cube_cores,
        indexed_moonep=specification.get("indexed_moonep", False),
        indexed_joint=specification.get("indexed_joint", False),
        separate_replay_receive=specification.get("separate_replay_receive", False),
        compact_transport=specification.get("compact_transport", False),
        reduction_cores=_reduction_segments(specification, core_spec),
        activation_parameters=activation,
        partial_weight_grad_dtype=partial_dtype,
        dispatch_mode=dispatch_mode,
        expert_weight_layout=specification.get("expert_weight_layout", "EIO"),
        capacity_growth_factor=specification.get("capacity_growth_factor", _DEFAULT_CAPACITY_FACTOR),
        dispatch_split=specification.get("dispatch_split", _COMMUNICATION_SPLIT),
        combine_split=specification.get("combine_split", _COMMUNICATION_SPLIT),
        max_local_num_tokens=specification.get("max_local_num_tokens"),
        max_receive_rows=max_receive_rows,
        device_replica_planner=specification.get("device_replica_planner", False),
        auto_tokens=specification.get("auto_tokens", False),
        route_mode=specification.get("route_mode", "exact"),
        device_route_token_bound=specification.get("device_route_token_bound"),
        device_route_receive_factor=specification.get(
            "device_route_receive_factor", MegaMoeSpec.device_route_receive_factor),
        batch_experts=specification.get("batch_experts", False),
        nominal_schedule=specification.get("nominal_schedule", False),
        apply_probs_before_fc2=specification.get("apply_probs_before_fc2", False),
        architecture=architecture,
        graph_kind=specification.get("graph_kind"),
        precision=specification.get("precision", "bf16"),
        transport_engine=transport_engine,
        udma_dual_qp=specification.get("udma_dual_qp") or False,
        pair_peer_puts=specification.get("pair_peer_puts") or False,
        ready_depth=specification.get("ready_depth"),
        schedule_policy=specification.get("schedule_policy", "auto"),
        lowering=specification.get("lowering", "auto"),
        compact_pull=specification.get("compact_pull", False),
        shared_intermediate_size=specification.get("shared_intermediate_size"),
        shared_stage_endpoints=specification.get("shared_stage_endpoints", (None, None)),
        shared_single_axis=specification.get("shared_single_axis", False),
        recompute=specification.get("recompute", MegaMoeRecomputeOptions()),
        compute_split=specification.get("compute_split"),
        shared_compute_split=specification.get("shared_compute_split"),
        fuse_backward_epilogue=specification.get("fuse_backward_epilogue", False),
        fuse_route_metadata=specification.get("fuse_route_metadata", False),
        fuse_token_permute=specification.get("fuse_token_permute", False),
        forward_dispatch_dtype=specification.get("forward_dispatch_dtype", "bf16"),
        backward_dispatch_dtype=specification.get("backward_dispatch_dtype", "bf16"),
        input_replay_dtype=specification.get("input_replay_dtype", "bf16"),
        fuse_token_unpermute=specification.get("fuse_token_unpermute", False),
        prioritize_routed=specification.get("prioritize_routed", False),
        early_replay_quant_experts=specification.get("early_replay_quant_experts", 0),
        forward_schedule=specification.get("forward_schedule"),
        backward_schedule=specification.get("backward_schedule"),
    )
