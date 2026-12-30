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
"""Prepare trusted Router output for managed Torch MegaMoe execution."""

from __future__ import annotations

from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from hyper_multicore._device import device_ub_bytes
from hyper_multicore._loader import load_torch_npu
from hyper_multicore.torch import ops as multicore_ops

from .spec import MegaMoeSpec, _align_capacity, _device_route_capacity, _route_plan_tokens
from .workspace import indexed_route_words

if TYPE_CHECKING:
    from .workspace import MegaMoeWorkspace


# Avoid large Host transfers and Python boxing when the gathered count table grows.
_HOST_ROUTE_MAX_COUNTS = 2048
_PLACEMENT_WIRE_MAX_BYTES = 32 * 1024
# Preserve the smaller descriptor budget when counts change on every call.
_HOST_DESCRIPTOR_MAX_COUNTS = 1024
_ROUTE_CACHE_REPROBE_STEPS = 8
_HOST_ROUTE_CACHE_ENTRIES = 8
_METADATA_ALIGNMENT = 512
_PULL_STAGING_MAX_BYTES = 64 * 1024 * 1024
_HISTC_FP32_LIMIT = 2**24


@dataclass(frozen=True)
class RouteMetadata:
    """Exact offsets and counts consumed by the low-level native ABI."""

    dispatch_src_off: torch.Tensor
    dispatch_target_off: torch.Tensor
    dispatch_size: torch.Tensor
    combine_src_off: torch.Tensor
    combine_target_off: torch.Tensor
    combine_size: torch.Tensor
    group_list: torch.Tensor
    expert_capacity: int
    local_num_tokens: int | None = None
    plan_tokens: int | None = None
    all_experts_active: bool = False
    _elements: tuple[int, RouteMetadata] | None = field(default=None, repr=False, compare=False)
    _dispatch_wire: torch.Tensor | None = field(default=None, repr=False, compare=False)

    def dispatch_payload(self) -> torch.Tensor:
        """Include optional device-only split records without changing public sizes."""
        return self.dispatch_size if self._dispatch_wire is None else self._dispatch_wire

    def for_kernel(self, hidden_size: int) -> RouteMetadata:
        """Convert row descriptors once; keep the public row-unit contract unchanged."""
        if hidden_size == 1:
            return self
        if self._elements is not None and self._elements[0] == hidden_size:
            return self._elements[1]
        size = self.dispatch_size * hidden_size
        wire = self._dispatch_wire
        return replace(
            self,
            dispatch_src_off=self.dispatch_src_off * hidden_size,
            dispatch_target_off=self.dispatch_target_off * hidden_size,
            dispatch_size=size,
            _dispatch_wire=None if wire is None else torch.cat((size, wire[size.numel():])),
            combine_src_off=self.combine_src_off * hidden_size,
            combine_target_off=self.combine_target_off * hidden_size,
            combine_size=self.combine_size * hidden_size,
            _elements=None,
        )

    def record_stream(self, stream: Any) -> None:
        """Retain row descriptors and cached element descriptors on their consumer stream."""
        views = (self,) if self._elements is None else (self, self._elements[1])
        for view in views:
            for value in vars(view).values():
                if isinstance(value, torch.Tensor):
                    value.record_stream(stream)

    def with_active_experts(self, active: bool, tokens: int, plan_tokens: int,
                            *, capacity: int | None = None) -> RouteMetadata:
        """Bind current geometry to both views without changing device descriptors."""
        values = {"all_experts_active": active, "local_num_tokens": tokens, "plan_tokens": plan_tokens}
        if capacity is not None:
            values["expert_capacity"] = capacity
        native = self._elements
        return replace(self, **values,
                       _elements=(native[0], replace(native[1], **values)) if native else None)


@dataclass(frozen=True)
class PreparedTopKRoute:
    """Routing metadata and optional permuted payload for one Router decision."""

    routed_tokens: torch.Tensor | None
    unpermute_mapping: torch.Tensor
    tokens_per_expert: torch.Tensor
    metadata: RouteMetadata
    maximum_received_slots: int = 0
    weight_binding: Any = field(default=None, repr=False, compare=False)
    forward_preparation: Any = field(default=None, repr=False, compare=False)
    shared_tilings: Any = field(default=None, repr=False, compare=False)
    shared_weights: Any = field(default=None, repr=False, compare=False)
    local_preparation: Any = field(default=None, repr=False, compare=False)
    launch_scratch: torch.Tensor | None = field(default=None, repr=False, compare=False)
    indexed_dispatch: bool = False
    dispatch_records: torch.Tensor | None = None
    route_operands: tuple[torch.Tensor, ...] = field(default=(), repr=False, compare=False)
    reduction_mapping: torch.Tensor | None = field(default=None, repr=False, compare=False)
    route_mask: int = 0
    indexed_layout_mapping: torch.Tensor | None = field(default=None, repr=False, compare=False)
    caller_stream: Any = field(default=None, repr=False, compare=False)
    _band_counts: torch.Tensor | None = field(default=None, repr=False, compare=False)
    checkpoint_record: Any = field(default=None, repr=False, compare=False)
    push_claimed: bool = False

    @property
    def received_counts(self) -> torch.Tensor:
        """View row counts by source rank and local expert only when requested."""
        if self._band_counts is not None:
            return self._band_counts
        return self.metadata.combine_size.reshape(-1, self.metadata.group_list.numel())


_record_metadata_stream = RouteMetadata.record_stream


class _RouteSummary(NamedTuple):
    """Validated sizes and expert activity for the current receive route."""

    capacity: int
    plan_tokens: int
    maximum: int
    all_experts_active: bool = False


@dataclass(frozen=True)
class _HostRouteCache:
    """One validated wire table and immutable route descriptors for a workspace."""

    signature: tuple[Any, ...]
    raw: list[list[int]]
    summary: _RouteSummary
    metadata: RouteMetadata | None
    source_totals: tuple[int, ...] = ()
    stream: Any = None
    ready: Any = None

    def wait(self, device: Any, stream: Any = None) -> None:
        """Order a different consumer stream after the descriptor upload.

        Args:
            device: Device whose current stream consumes the cached descriptors.
        """
        if self.ready is not None and self.metadata is not None:
            current = stream if stream is not None else torch.npu.current_stream(device)
            if current != self.stream:
                current.wait_event(self.ready)
                _record_metadata_stream(self.metadata, current)


@dataclass(frozen=True)
class _RouteHeaderCache:
    """One immutable control header, retained across identical local invocations."""

    key: tuple[Any, ...]
    tensor: torch.Tensor | None
    stream: Any = None
    ready: Any = None

    def wait(self, device: Any, stream: Any = None) -> None:
        """Preserve upload ordering and allocation lifetime on another stream.

        Args:
            device: Device whose current stream consumes the cached header.
        """
        if self.ready is not None and self.tensor is not None:
            current = stream if stream is not None else torch.npu.current_stream(device)
            if current != self.stream:
                current.wait_event(self.ready)
                self.tensor.record_stream(current)


def _validate_topk_shapes(tokens: int, top_k: int, ids: torch.Tensor, weights: torch.Tensor) -> None:
    """Check the two route matrices against the flattened input."""
    expected = (tokens, top_k)
    for name, tensor in (("topk_ids", ids), ("topk_weights", weights)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a Tensor.")
        if tensor.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {tuple(tensor.shape)}.")


def _validate_topk_inputs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> None:
    """Validate route tensor metadata without synchronizing tensor contents."""
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"topk_ids must be int32 or int64, got {topk_ids.dtype}.")
    if not topk_weights.is_floating_point():
        raise TypeError(
            f"topk_weights must be floating point, got {topk_weights.dtype}."
        )
    if (
        topk_ids.device != hidden_states.device
        or topk_weights.device != hidden_states.device
    ):
        raise ValueError(
            "hidden_states, topk_ids and topk_weights must be on one device."
        )


def _validate_supplied_counts(
    supplied_counts: torch.Tensor, num_experts: int, device: torch.device,
) -> None:
    """Check the logical count tensor without reading its contents."""
    if not isinstance(supplied_counts, torch.Tensor):
        raise TypeError("tokens_per_expert must be a Tensor.")
    if tuple(supplied_counts.shape) != (num_experts,):
        raise ValueError(
            f"tokens_per_expert must have shape ({num_experts},), "
            f"got {tuple(supplied_counts.shape)}."
        )
    if supplied_counts.device != device:
        raise ValueError("tokens_per_expert must be on the route tensor device.")
    if supplied_counts.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"tokens_per_expert must be int32 or int64, got {supplied_counts.dtype}."
        )


def _histc_counts(flat_ids: torch.Tensor, bins: int) -> torch.Tensor:
    """Count one chunk, dropping the bin for out-of-range IDs."""
    # Drop ID num_experts so the existing total-count check rejects it across EP.
    return torch.histc(flat_ids, bins=bins, min=0, max=bins)[:-1].to(torch.int32).contiguous()


def _resolve_counts(
    flat_ids: torch.Tensor,
    supplied_counts: torch.Tensor | None,
    spec: MegaMoeSpec,
) -> torch.Tensor:
    """Use validated Router counts or compute them only when omitted."""
    if supplied_counts is not None:
        if supplied_counts.dtype == torch.int32 and supplied_counts.is_contiguous():
            return supplied_counts
        return supplied_counts.to(torch.int32).contiguous()

    num_experts = spec.num_experts
    bins = num_experts + 1
    if spec.dynamic_tokens and flat_ids.device.type == "npu" and bins <= _HISTC_FP32_LIMIT:
        if flat_ids.numel() <= _HISTC_FP32_LIMIT:
            return _histc_counts(flat_ids, bins)
        # FP32 represents each partial exactly. Accumulate the partials in INT32.
        first, *remaining = flat_ids.split(_HISTC_FP32_LIMIT)
        counts = _histc_counts(first, bins)
        for chunk in remaining:
            counts.add_(_histc_counts(chunk, bins))
        return counts
    return torch.bincount(flat_ids.to(torch.int64), minlength=num_experts).to(torch.int32).contiguous()


def _start_count_gather(
    counts: torch.Tensor,
    spec: MegaMoeSpec,
) -> tuple[torch.Tensor, Any | None]:
    """Start the rank-major INT32 count gather used by route construction."""
    if spec.ep_size == 1:
        return counts.reshape(1, spec.num_experts), None
    gathered_counts = torch.empty(
        spec.ep_size * spec.num_experts,
        dtype=torch.int32,
        device=counts.device,
    )
    work = dist.all_gather_into_tensor(
        gathered_counts,
        counts,
        group=spec.ep_group,
        async_op=True,
    )
    return gathered_counts.reshape(spec.ep_size, spec.num_experts), work


def _finish_count_gather(
    counts_by_source: torch.Tensor,
    work: Any | None,
    spec: MegaMoeSpec,
) -> torch.Tensor:
    """Wait for gathered counts before reading route metadata."""
    if work is not None:
        work.wait()
    local_start = spec.rank_id * spec.local_experts
    local_end = local_start + spec.local_experts
    return counts_by_source[:, local_start:local_end].contiguous()


def _expert_capacity(
    counts_by_source: torch.Tensor,
    spec: MegaMoeSpec,
) -> tuple[int, int]:
    """Validate the global bound and size rank-local computation tensors."""
    destination_loads = counts_by_source.reshape(
        spec.ep_size,
        spec.ep_size,
        spec.local_experts,
    ).sum(dim=(0, 2), dtype=torch.int32)
    # One host transfer serves both the coordinated overflow check and local
    # allocation; the existing gathered counts require no extra collective.
    loads = destination_loads.tolist()
    # Keep a non-null ABI argument on ranks whose experts receive no tokens.
    # Source outputs and symmetric communication buffers retain their own sizes.
    return max(1, loads[spec.rank_id]), max(loads)


def _permute_and_count(hidden: torch.Tensor, ids: torch.Tensor, spec: MegaMoeSpec):
    """Produce the ordinary push buffer, inverse map and histogram in one NPU launch."""
    rows, inverse, counts, _ = load_torch_npu().npu_moe_init_routing_v2(
        hidden, ids.int(), active_num=ids.numel(), expert_num=spec.num_experts,
        expert_tokens_num_type=1, expert_tokens_num_flag=True,
        active_expert_range=[0, spec.num_experts], row_idx_type=0,
    )
    return (rows, inverse.reshape(-1).int().contiguous()), counts.int().contiguous()


def _can_fuse_count(hidden: torch.Tensor, spec: MegaMoeSpec, supplied_counts) -> bool:
    return (hidden.device.type == "npu" and spec.dispatch_mode == "push" and
            supplied_counts is None and hidden.shape[0] > 0)


def _permute_topk_input(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand hidden rows with the native NPU MoE permutation operator."""
    if hidden_states.shape[0] == 0:
        return hidden_states, torch.empty(0, dtype=torch.int32, device=hidden_states.device)
    routed_tokens, unpermute_mapping = load_torch_npu().npu_moe_token_permute(
        hidden_states,
        topk_ids,
    )
    return (
        routed_tokens,
        unpermute_mapping.reshape(-1).to(torch.int32).contiguous(),
    )


def _permute_topk_input_out(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the inverse mapping owned while writing rows into leased SHMEM."""
    mapping = torch.empty(topk_ids.numel(), dtype=torch.int32, device=topk_ids.device)
    multicore_ops.moe_token_permute_out(hidden_states.contiguous(), topk_ids.contiguous(), output, mapping)
    return output, mapping


def _packed_route_ub(wire: torch.Tensor, spec: MegaMoeSpec, *, header: int = 0) -> int | None:
    """Return the available UB when this count table fits the native descriptor kernel."""
    if wire.device.type != "npu" or wire.dtype != torch.int32 or wire.stride(1) != 1:
        return None
    ub = device_ub_bytes(wire.device.index)
    if ub is None:
        return None
    experts, peers, local = spec.num_experts, spec.ep_size, spec.local_experts
    stride = (experts + 31) // 32 * 32
    span = (peers - 1) * wire.stride(0) + experts + header
    scratch = ((span + 7) // 8 * 8 + 3 * stride + 2 * ((local + 7) // 8 * 8)) * 4
    return ub if wire.stride(0) >= experts + header and scratch <= ub // 4 * 3 else None


def _unpack_route_offsets(
    off: torch.Tensor, sz: torch.Tensor, spec: MegaMoeSpec, expert_capacity: int,
    *, guest_bands: bool = False, home_prefix: bool = False,
) -> RouteMetadata:
    """Describe row and element offsets as views of this invocation's native output."""
    experts, local = spec.num_experts + (spec.ep_size if guest_bands else 0), spec.local_experts
    stride = (experts + 31) // 32 * 32
    units = 1 if off.numel() == 4 * stride + local else 2
    offsets = off.split(((experts, stride - experts) * 4 + (local,)) * units)
    if home_prefix:
        if not guest_bands or spec.dispatch_mode != "push":
            raise ValueError("Home prefixes require Push guest bands")
        records = 2 * spec.ep_size * ((local + 7) // 8 * 8)
        sizes = sz.split((stride + records, 0, experts, stride - experts) * units)
    else:
        sizes = sz.split((experts, stride - experts) * (2 * units))
    pull = spec.dispatch_mode == "pull"

    def describe(unit: int) -> RouteMetadata:
        """Read one offset plane and its shared size fields."""
        offset_index, size_index = 9 * unit, 4 * unit
        src, target, length = offsets[offset_index + 4], offsets[offset_index + 6], sizes[size_index + 2]
        wire = sizes[size_index] if home_prefix else None
        dispatch = wire[:experts] if home_prefix else sizes[size_index]
        return RouteMetadata(
            target if pull else offsets[offset_index], src if pull else offsets[offset_index + 2],
            length if pull else dispatch, src, target, length,
            offsets[offset_index + 8], expert_capacity,
            _dispatch_wire=wire,
        )

    rows = describe(0)
    return rows if spec.hidden_size == 1 else replace(rows, _elements=(spec.hidden_size, describe(1)))


def _compute_route_metadata(
    counts: torch.Tensor,
    counts_by_source: torch.Tensor,
    received_counts: torch.Tensor | None,
    spec: MegaMoeSpec,
    expert_capacity: int,
) -> RouteMetadata:
    """Build exact element offsets without padding or route truncation."""
    ub = _packed_route_ub(counts_by_source, spec)
    if ub is not None:
        offsets, sizes = multicore_ops.route_offsets(counts_by_source, spec.rank_id, ub, spec.hidden_size)
        return _unpack_route_offsets(offsets, sizes, spec, expert_capacity)

    if received_counts is None:
        start = spec.rank_id * spec.local_experts
        received_counts = counts_by_source[:, start:start + spec.local_experts].contiguous()
    counts_i32 = counts.to(dtype=torch.int32).contiguous()
    source_prefix = counts_by_source.cumsum(dim=1, dtype=torch.int64) - counts_by_source
    destination_layout = (
        counts_by_source.reshape(
            spec.ep_size,
            spec.ep_size,
            spec.local_experts,
        )
        .permute(1, 2, 0)
        .contiguous()
    )
    destination_flat = destination_layout.reshape(spec.ep_size, -1)
    destination_prefix = (
        destination_flat.cumsum(dim=1, dtype=torch.int64) - destination_flat
    ).reshape(spec.ep_size, spec.local_experts, spec.ep_size)
    local_destination_prefix = destination_prefix[spec.rank_id]
    local_destination_counts = destination_layout[spec.rank_id]
    local_start = spec.rank_id * spec.local_experts
    local_end = local_start + spec.local_experts
    return RouteMetadata(
        dispatch_src_off=(source_prefix[:, local_start:local_end].reshape(-1).to(torch.int64)
                          if spec.dispatch_mode == "pull" else source_prefix[spec.rank_id].to(torch.int64)),
        dispatch_target_off=(
            local_destination_prefix.T.reshape(-1).to(torch.int64) if spec.dispatch_mode == "pull"
            else destination_prefix[:, :, spec.rank_id].reshape(-1).to(torch.int64)
        ),
        dispatch_size=(received_counts.reshape(-1).to(torch.int32) if spec.dispatch_mode == "pull" else counts_i32),
        combine_src_off=local_destination_prefix.T.reshape(-1).to(torch.int64),
        combine_target_off=(
            source_prefix[:, local_start:local_end].reshape(-1).to(torch.int64)
        ),
        combine_size=received_counts.reshape(-1).to(torch.int32),
        group_list=(
            local_destination_prefix[:, -1] + local_destination_counts[:, -1]
        ).to(torch.int64),
        expert_capacity=expert_capacity,
    )


@torch.inference_mode(False)
def _upload_route_tensor(tensor: torch.Tensor, device: Any) -> torch.Tensor:
    """Keep Host metadata alive through the pinned allocator during asynchronous upload."""
    if torch.device(device).type == "npu":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device).clone() if tensor.is_inference() else tensor.to(device)


def _host_route_metadata(
    raw: list[list[int]],
    spec: MegaMoeSpec,
    capacity: int,
    device: Any,
) -> RouteMetadata:
    """Pack the native INT64 offsets and INT32 route sizes in one retained allocation."""
    return _host_count_metadata(np.asarray([row[3:] for row in raw]), spec, capacity, device)


def _host_count_metadata(counts: np.ndarray, spec: MegaMoeSpec, capacity: int, device: Any) -> RouteMetadata:
    """Build offsets and row counts in the selected dispatch direction's order."""
    rank = spec.rank_id
    ranks, experts = counts.shape
    local = experts // ranks
    columns = slice(rank * local, (rank + 1) * local)
    source = counts.cumsum(axis=1, dtype=np.int64) - counts
    destinations = counts.reshape(ranks, ranks, local).transpose(1, 2, 0).reshape(ranks, -1)
    ends = destinations.cumsum(axis=1, dtype=np.int64)
    targets = (ends - destinations).reshape(ranks, local, ranks)
    receive_source = source[:, columns].reshape(-1)
    receive_target = targets[rank].T.reshape(-1)
    receive_sizes = counts[:, columns].reshape(-1)
    if spec.dispatch_mode == "pull":
        dispatch_source, dispatch_target, dispatch_sizes = receive_source, receive_target, receive_sizes
    else:
        dispatch_source, dispatch_target, dispatch_sizes = source[rank], targets[:, :, rank].reshape(-1), counts[rank]
    wide = (dispatch_source, dispatch_target, receive_target, receive_source, ends[rank, ranks - 1::ranks])
    sizes = (dispatch_sizes, receive_sizes)
    return _pack_host_route(tuple(a.tolist() for a in wide), tuple(a.tolist() for a in sizes),
                            capacity, device, spec.hidden_size)


def _pack_host_route(
    wide: tuple[list[int], ...],
    size_fields: tuple[list[int], ...],
    capacity: int,
    device: Any,
    hidden_size: int = 1,
) -> RouteMetadata:
    """Upload row and native element descriptors in one retained allocation."""
    fields = [*wide, *size_fields]
    dtypes = [torch.int64] * len(wide) + [torch.int32] * 2
    element_fields = [[value * hidden_size for value in values] for values in (*wide[:4], *size_fields)]
    fields += element_fields
    dtypes += [torch.int64] * 4 + [torch.int32] * 2
    storage = bytearray()
    slices = []
    for values, dtype in zip(fields, dtypes):
        encoded = array("q" if dtype == torch.int64 else "i", values).tobytes()
        start = len(storage)
        storage.extend(encoded)
        slices.append((start, len(storage), dtype))
        storage.extend(bytes((-len(storage)) % _METADATA_ALIGNMENT))
    buffer = _upload_route_tensor(torch.frombuffer(storage, dtype=torch.uint8), device)
    tensors = [buffer[start:end].view(dtype) for start, end, dtype in slices]
    offsets, sizes = tensors[:5], tensors[5:7]
    all_experts_active = all(end > start for start, end in zip([0, *wide[4]], wide[4]))
    native = RouteMetadata(
        dispatch_src_off=tensors[7], dispatch_target_off=tensors[8], dispatch_size=tensors[11],
        combine_src_off=tensors[9], combine_target_off=tensors[10], combine_size=tensors[12],
        group_list=offsets[4], expert_capacity=capacity, all_experts_active=all_experts_active,
    )
    return RouteMetadata(
        dispatch_src_off=offsets[0],
        dispatch_target_off=offsets[1],
        dispatch_size=sizes[0],
        combine_src_off=offsets[2],
        combine_target_off=offsets[3],
        combine_size=sizes[1],
        group_list=offsets[4],
        expert_capacity=capacity,
        all_experts_active=all_experts_active,
        _elements=(hidden_size, native),
    )


@dataclass
class PlacementWire:
    """Validated count exchange and lazily packed ordinary metadata."""

    wire: np.ndarray
    summary: _RouteSummary
    source_rows: list[int]
    stream: Any
    metadata: RouteMetadata | None = None
    inference: bool = field(init=False, default_factory=torch.is_inference_mode_enabled)
    counts_by_source: tuple[tuple[int, ...], ...] = field(init=False)

    def __post_init__(self) -> None:
        """Freeze ordered counts before the pinned readback area is reused."""
        self.counts_by_source = tuple(map(tuple, self.wire[:, 3:].tolist()))

    def ordinary_metadata(self, spec: MegaMoeSpec, hidden: torch.Tensor) -> RouteMetadata:
        """Build the home descriptors when placement selects the original route."""
        if self.metadata is None:
            metadata = _host_count_metadata(self.wire[:, 3:], spec, self.summary.capacity, hidden.device)
            self.metadata = replace(metadata, local_num_tokens=hidden.shape[0], plan_tokens=self.summary.plan_tokens)
        return self.metadata


class PlacementWireCache:
    """Own the replica route readback and metadata for one placement resource."""

    @classmethod
    def for_spec(cls, spec: MegaMoeSpec) -> PlacementWireCache | None:
        """Use the cached host path for bounded, unbatched count exchanges."""
        if spec.batch_experts or spec.ep_size * spec.num_experts > 16384:
            return None
        return cls()

    def __init__(self) -> None:
        """Allocate staging lazily when the first bounded route arrives."""
        self.snapshot: PlacementWire | None = None
        self.readback: tuple[torch.Tensor, Any] | None = None
        self.lock = Lock()

    def read(self, payload: torch.Tensor, spec: MegaMoeSpec, stream: Any) -> PlacementWire:
        """Reuse the snapshot for an identical count exchange on the same stream."""
        with self.lock:
            wire = self._read_host(payload, stream)
            previous = self.snapshot
            if (previous is not None and previous.stream == stream
                    and previous.inference == torch.is_inference_mode_enabled()
                    and np.array_equal(previous.wire, wire)):
                return previous
            counts = wire[:, 3:]
            loads = counts.reshape(spec.ep_size, spec.ep_size, spec.local_experts).sum(axis=(0, 2), dtype=np.int64)
            start = spec.rank_id * spec.local_experts
            active = bool(counts[:, start:start + spec.local_experts].sum(axis=0, dtype=np.int64).min() > 0)
            rows = np.column_stack((wire[:, :3], counts.sum(1, dtype=np.int64), counts.min(1),
                                    counts.max(1), loads)).tolist()
            summary = _summarize_dynamic_rows(rows, spec, all_experts_active=active)
            self.snapshot = PlacementWire(wire.copy(), summary, [row[3] for row in rows], stream)
            return self.snapshot

    def _read_host(self, payload: torch.Tensor, stream: Any) -> np.ndarray:
        """Wait for the count exchange on its metadata stream before reading the host."""
        if (stream is None or payload.device.type != "npu"
                or payload.numel() * payload.element_size() > _PLACEMENT_WIRE_MAX_BYTES):
            return payload.cpu().numpy()
        staged = self.readback
        if staged is None or staged[0].shape != payload.shape or staged[0].dtype != payload.dtype:
            with torch.inference_mode(False):
                staged = (torch.empty(payload.shape, dtype=payload.dtype, device="cpu", pin_memory=True),
                          torch.npu.Event())
            self.readback = staged
        host, ready = staged
        with torch.npu.stream(stream):
            host.copy_(payload, non_blocking=True)
        ready.record(stream)
        ready.synchronize()
        return host.numpy()

    def clear(self) -> None:
        """Release the route metadata and pinned staging with the placement owner."""
        with self.lock:
            self.snapshot = None
            self.readback = None


def _route_inputs(hidden_states, topk_ids, topk_weights, spec, tokens_per_expert, autograd_mask):
    """Make invalid logical counts visible to every dynamic EP participant."""
    _validate_topk_inputs(hidden_states, topk_ids, topk_weights)
    flat_ids = topk_ids.reshape(-1)
    return flat_ids, _route_counts_mask(tokens_per_expert, spec, flat_ids.device, autograd_mask)


def _route_counts_mask(tokens_per_expert, spec, device, autograd_mask):
    """Carry malformed histograms through the same EP vote as the token counts."""
    if tokens_per_expert is not None:
        try:
            _validate_supplied_counts(tokens_per_expert, spec.num_experts, device)
        except (TypeError, ValueError):
            if not spec.dynamic_tokens or spec.ep_size == 1:
                raise
            autograd_mask |= _INVALID_COUNTS_MASK
    return autograd_mask


def prepare_topk_route(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    spec: MegaMoeSpec,
    tokens_per_expert: torch.Tensor | None,
    workspace: MegaMoeWorkspace | None = None,
    *,
    autograd_mask: int = 0,
    prepare_workspace: Callable[..., None] | None = None,
    prepare_execution: Callable | None = None,
    prepare_local: Callable[[], Any] | None = None,
    size_launch_scratch: Callable[[int], int] | None = None,
) -> PreparedTopKRoute:
    """Overlap Top-K permutation with count exchange and build route metadata.

    Args:
        hidden_states: Flattened token states to route.
        topk_ids: Global experts selected for every token.
        topk_weights: Router weights paired with ``topk_ids``.
        spec: Bound shape and expert-parallel specification.
        tokens_per_expert: Optional trusted Router histogram.
        workspace: Optional workspace ordered before the count exchange. Pull
            requires a lease acquired by the caller or the automatic-capacity callback.
        autograd_mask: Gradient participation and tensor dump flags in dynamic mode.
        prepare_workspace: Capacity and lease callback.

    Returns:
        Permuted tokens and exact native route metadata.
    """
    flat_ids, autograd_mask = _route_inputs(
        hidden_states, topk_ids, topk_weights, spec, tokens_per_expert, autograd_mask)
    if spec.route_mode == "bounded_device" or spec.fuse_token_permute:
        if not spec.auto_tokens or workspace is None or hidden_states.device.type != "npu":
            raise ValueError("MegaMoE device routing requires automatic NPU workspace management")
        return _prepare_device_metadata_route(hidden_states, topk_ids, flat_ids, spec, tokens_per_expert,
                                      workspace, autograd_mask, prepare_workspace, prepare_execution,
                                      prepare_local, size_launch_scratch, probabilities=topk_weights)
    if spec.dynamic_tokens:
        return _prepare_dynamic_route(hidden_states, topk_ids, flat_ids, spec, tokens_per_expert,
                                      workspace, autograd_mask, prepare_workspace)
    permuted = None
    if _can_fuse_count(hidden_states, spec, tokens_per_expert):
        permuted, counts = _permute_and_count(hidden_states, topk_ids, spec)
    else:
        counts = _resolve_counts(flat_ids, tokens_per_expert, spec)
    permutation_output = None
    if workspace is not None:
        if spec.dispatch_mode == "pull":
            if not workspace.in_use or workspace.source_buffer is None:
                raise RuntimeError("Pull permutation requires an initialized, claimed workspace.")
            permutation_output = workspace.source_buffer
        else:
            workspace.wait_for_reuse()
    counts_by_source, count_work = _start_count_gather(counts, spec)
    if permuted is not None:
        routed_tokens, unpermute_mapping = permuted
    elif permutation_output is None:
        routed_tokens, unpermute_mapping = _permute_topk_input(hidden_states, topk_ids)
    else:
        routed_tokens, unpermute_mapping = _permute_topk_input_out(hidden_states, topk_ids, permutation_output)
    received_counts = _finish_count_gather(counts_by_source, count_work, spec)
    expert_capacity, maximum_received_slots = _expert_capacity(counts_by_source, spec)
    metadata = _compute_route_metadata(counts, counts_by_source, received_counts, spec, expert_capacity)
    return PreparedTopKRoute(
        routed_tokens=routed_tokens,
        unpermute_mapping=unpermute_mapping,
        tokens_per_expert=counts,
        maximum_received_slots=maximum_received_slots,
        metadata=metadata,
    )


def _valid_route_counts(row: list[int], top_k: int) -> bool:
    """Validate one source histogram against its actual distinct Top-K rows."""
    return row[3] == row[1] * top_k and row[4] >= 0 and row[5] <= row[1]


def _validate_dynamic_sizes(rows: list[list[int]], spec: MegaMoeSpec) -> None:
    """Validate native sizes and explicit token bounds before route publication."""
    flexible = spec.auto_tokens
    if flexible and any(row[0] or row[1] < 0 for row in rows):
        raise RuntimeError("MegaMoe dynamic route exceeds native INT32 size limits")
    if not flexible and any(
            row[0] or not 0 <= row[1] <= spec.max_local_num_tokens for row in rows):
        raise RuntimeError(f"MegaMoe token capacity overflow: limit={spec.max_local_num_tokens}, "
                           f"actual={[row[1] for row in rows]}")


_INVALID_WEIGHT_MASK = 1 << 5
_TENSOR_DUMP_MASK = 1 << 6
_INVALID_COUNTS_MASK = 1 << 9
_INVALID_TOPK_MASK = 1 << 11


_SHARED_TILING_ERROR_MASK = 1 << 16
# Bits 19 and 20 carry shared gradient participation in the replica planner.
# The valid frozen-bank vote has a fixed meaning in ReplicaRouteValidation.
_FROZEN_BANK_MASK = 1 << 21
_INVALID_CALLBACK_MASK = 1 << 22
_INVALID_ROUTE_INPUT_MASK = (
    _INVALID_WEIGHT_MASK | _INVALID_COUNTS_MASK | _INVALID_TOPK_MASK | _SHARED_TILING_ERROR_MASK
    | _INVALID_CALLBACK_MASK
)
_INDEXED_SOURCE_MASK = 1 << 14
_MXFP8_SOURCE_MASK = 1 << 15
_FRAMEWORK_CALLBACKS_MASK = 3 << 17


class _SharedTilingError(ValueError):
    """A shared tiling failed on an EP rank before route publication."""


def _reject_invalid_route_inputs(flags: list[int]) -> None:
    """Reject input errors reported by any participant in the route exchange."""
    failed = [rank for rank, flag in enumerate(flags) if flag & _SHARED_TILING_ERROR_MASK]
    if failed:
        raise _SharedTilingError(f"Shared expert tiling failed on EP ranks {failed}")
    if any(flag & _INVALID_CALLBACK_MASK for flag in flags):
        raise ValueError("Invalid MegaMoE framework callback on an EP rank")
    if any(flag & _INVALID_WEIGHT_MASK for flag in flags):
        raise ValueError("expert weights do not match the bound layout on all EP ranks")
    if any(flag & _INVALID_TOPK_MASK for flag in flags):
        raise ValueError("hidden_states, topk_ids and topk_weights must have valid dtypes on one device "
                         "on all EP ranks")
    if any(flag & _INVALID_COUNTS_MASK for flag in flags):
        raise ValueError("tokens_per_expert must be an int32 or int64 histogram of shape (num_experts,) "
                         "on the route tensor device on all EP ranks")


def _validate_route_flags(rows: list[list[int]]) -> None:
    """Check route participation before reusing geometry or selecting a protocol."""
    flags = rows[0][2]
    if flags & _INVALID_ROUTE_INPUT_MASK or any(row[2] != flags for row in rows):
        _reject_invalid_route_inputs([row[2] for row in rows])
        if any((row[2] ^ flags) & _TENSOR_DUMP_MASK for row in rows):
            raise RuntimeError("MegaMoe Tensor Dump mode differs across EP ranks")
        if any((row[2] ^ flags) & _FRAMEWORK_CALLBACKS_MASK for row in rows):
            raise RuntimeError("MegaMoE framework callbacks differ across EP ranks")
        raise RuntimeError("MegaMoe autograd participation differs across EP ranks")


def _validate_dynamic_rows(rows: list[list[int]], spec: MegaMoeSpec) -> None:
    """Validate every rank before any automatic allocation or SHMEM write."""
    _validate_dynamic_sizes(rows, spec)
    _validate_route_flags(rows)
    if any(not _valid_route_counts(row, spec.top_k) for row in rows):
        raise RuntimeError("MegaMoe counts must describe the actual distinct Top-K routes")


def _dynamic_summary(payload: torch.Tensor, spec: MegaMoeSpec, source_rows: list | None = None) -> _RouteSummary:
    """Use one Host summary for shape, participation, receive limits, and schedule."""
    counts = payload[:, 3:]
    # Each column belongs to one expert. Reduce over every source before checking for empty experts.
    expert_loads = counts.sum(0).reshape(spec.ep_size, spec.local_experts)
    summary = torch.cat((payload[:, :3], counts.sum(1, keepdim=True),
                         counts.amin(1, keepdim=True), counts.amax(1, keepdim=True),
                         expert_loads.sum(1, keepdim=True), expert_loads.amin(1, keepdim=True)), dim=1)
    rows = summary.tolist()
    result = _summarize_dynamic_rows(rows, spec, all_experts_active=rows[spec.rank_id][7] > 0)
    if source_rows is not None:
        source_rows.extend(row[3] for row in rows)
    return result


def _summarize_dynamic_rows(
    rows: list[list[int]], spec: MegaMoeSpec, *, all_experts_active: bool = False,
) -> _RouteSummary:
    """Keep overflow and participation checks common to both metadata policies."""
    _validate_dynamic_rows(rows, spec)
    maximum = max(row[6] for row in rows)
    maximum_tokens = max(row[1] for row in rows) if spec.auto_tokens else spec.local_num_tokens
    maximum_capacity = _align_capacity(spec.ep_size * maximum_tokens * spec.top_k)
    if maximum > maximum_capacity:
        raise RuntimeError(
            f"MegaMoe receive capacity overflow: configured_capacity={maximum_capacity}, actual_maximum={maximum}"
        )
    plan_tokens = _route_plan_tokens(max(row[1] for row in rows))
    if plan_tokens * max(spec.hidden_size, spec.top_k) > 2**31 - 1 or maximum > 2**31 - 1:
        raise RuntimeError("MegaMoe dynamic route exceeds native INT32 size limits")
    return _RouteSummary(max(1, rows[spec.rank_id][6]), plan_tokens, maximum, all_experts_active)


def _read_dynamic_route(
    payload: torch.Tensor,
    spec: MegaMoeSpec,
    source_rows: list | None = None,
) -> tuple[_RouteSummary, list[list[int]] | None]:
    """Reuse the required readback for small descriptors; reduce large tables on device."""
    if spec.ep_size * spec.num_experts > _HOST_ROUTE_MAX_COUNTS:
        return _dynamic_summary(payload, spec, source_rows), None
    raw = payload.tolist()
    summary = _summarize_host_route(raw, spec)
    if source_rows is not None:
        source_rows.extend(sum(row[3:]) for row in raw)
    return summary, raw


def _summarize_host_route(raw: list[list[int]], spec: MegaMoeSpec) -> _RouteSummary:
    """Validate a bounded Host table before allocating or publishing source rows."""
    counts = [row[3:] for row in raw]
    local = spec.local_experts
    loads = [
        sum(sum(values[start : start + local]) for values in counts) for start in range(0, spec.num_experts, local)
    ]
    rows = [row[:3] + [sum(values), min(values), max(values), load] for row, values, load in zip(raw, counts, loads)]
    start = spec.rank_id * local
    # Each count must be nonnegative (checked below). Activity needs only one
    # contributing source per local expert, without summing remote expert columns.
    if spec.ep_size == 1:
        active = rows[0][4] > 0
    else:
        columns = zip(*(values[start:start + local] for values in counts))
        active = all(map(any, columns))
    return _summarize_dynamic_rows(rows, spec, all_experts_active=active)


def _route_cache_signature(spec: MegaMoeSpec, device: Any) -> tuple[Any, ...]:
    """Keep descriptor reuse specific to the route topology and size contract."""
    return (spec.ep_size, id(spec.ep_group), spec.rank_id, spec.num_experts, spec.top_k, spec.hidden_size,
            spec.dispatch_mode, spec.auto_tokens, spec.max_local_num_tokens, torch.device(device))


def _route_descriptor_key(raw: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    """Participation flags can change independently of immutable offset geometry."""
    return tuple(tuple(row[:2] + row[3:]) for row in raw)


def _reuse_previous_route(
    previous: Any, raw: list[list[int]], source_rows: list | None, device: Any, stream: Any,
) -> tuple[_RouteSummary, list[list[int]], RouteMetadata | None]:
    """Reuse the last immutable descriptor when only the route snapshot repeated."""
    if source_rows is not None:
        source_rows.extend(previous.source_totals)
    previous.wait(device, stream)
    return previous.summary, raw, previous.metadata


def _reuse_cached_route(
    cached: Any, raw: list[list[int]], spec: MegaMoeSpec, source_rows: list | None,
    device: Any, stream: Any,
) -> tuple[_RouteSummary, list[list[int]], RouteMetadata | None]:
    """Validate and reuse one exact cached descriptor."""
    _validate_dynamic_sizes(raw, spec)
    _validate_route_flags(raw)
    if source_rows is not None:
        source_rows.extend(cached.source_totals)
    cached.wait(device, stream)
    return cached.summary, raw, cached.metadata


def _host_route_cache_available(spec: MegaMoeSpec, workspace: MegaMoeWorkspace | None) -> bool:
    """Return whether the host descriptor cache is applicable to this route."""
    return (workspace is not None and spec.auto_tokens
            and spec.ep_size * spec.num_experts <= _HOST_ROUTE_MAX_COUNTS)


def _same_route_topology(previous: Any, signature: tuple) -> bool:
    """Return whether the newest cached descriptor belongs to this topology."""
    return previous is not None and previous.signature == signature


@dataclass(frozen=True)
class _PendingDeviceRoute:
    """One invocation's device descriptors and explicitly synchronized Host copy."""

    metadata: RouteMetadata
    host: Any
    ready: Any
    buffers: tuple[torch.Tensor, torch.Tensor]

    def record_stream(self, stream: Any) -> None:
        """Retain two packed allocations rather than registering every alias."""
        for buffer in self.buffers:
            buffer.record_stream(stream)

    def finish(self, spec: MegaMoeSpec, source_rows: list | None = None) -> tuple:
        """Validate current counts before any capacity commitment or publication."""
        self.ready.synchronize()
        rows = self.host.tolist()
        active = bool(rows[spec.rank_id][7])
        summary = _summarize_dynamic_rows(rows, spec, all_experts_active=active)
        if source_rows is not None:
            source_rows.extend(row[3] for row in rows)
        metadata = self.metadata.with_active_experts(
            active, rows[spec.rank_id][1], summary.plan_tokens, capacity=summary.capacity)
        return summary, None, metadata


def _start_prepared_device_route(payload: torch.Tensor, spec: MegaMoeSpec,
                                 stream: Any = None) -> _PendingDeviceRoute | None:
    """Enqueue fused metadata and D2H without waiting for Host consumption."""
    ub = _packed_route_ub(payload, spec, header=3)
    if ub is None:
        return None
    offsets, sizes, summary_device = multicore_ops.prepare_route(payload, spec.rank_id, ub, spec.hidden_size)
    host = torch.empty_like(summary_device, device="cpu", pin_memory=True)
    host.copy_(summary_device, non_blocking=True)
    ready = torch.npu.Event()
    ready.record(stream if stream is not None else torch.npu.current_stream(payload.device))
    # These are views into this invocation's output, not cached route contents.
    metadata = _unpack_route_offsets(offsets, sizes, spec, 1)
    return _PendingDeviceRoute(metadata, host, ready, (offsets, sizes))


def _read_prepared_device_route(payload: torch.Tensor, spec: MegaMoeSpec,
                                source_rows: list | None) -> tuple | None:
    """Read current counts through the same begin/finish contract as the pipeline."""
    pending = _start_prepared_device_route(payload, spec)
    return pending.finish(spec, source_rows) if pending is not None else None


def _read_cached_route(
    payload: torch.Tensor, spec: MegaMoeSpec, workspace: MegaMoeWorkspace | None, device: Any,
    source_rows: list | None = None, *, stream: Any = None,
) -> tuple[_RouteSummary, list[list[int]] | None, RouteMetadata | None]:
    """Reuse exact validated geometry without repeating stable Host preparation."""
    prepared = _read_prepared_device_route(payload, spec, source_rows)
    if prepared is not None:
        return prepared
    if not _host_route_cache_available(spec, workspace):
        summary, raw = _read_dynamic_route(payload, spec, source_rows)
        return summary, raw, None
    cache = getattr(workspace, "route_cache", None)
    signature = _route_cache_signature(spec, device)
    previous = next(reversed(cache.values())) if isinstance(cache, OrderedDict) and cache else None
    same_topology = _same_route_topology(previous, signature)
    if same_topology:
        remaining = getattr(workspace, "route_cache_probe_after", 0)
        if remaining > 0:
            workspace.route_cache_probe_after = remaining - 1
            return _dynamic_summary(payload, spec, source_rows), None, None
    workspace.route_cache_probe_after = 0
    raw = payload.tolist()
    if same_topology and previous.raw == raw:
        return _reuse_previous_route(previous, raw, source_rows, device, stream)
    key = (signature, _route_descriptor_key(raw))
    cached = cache.get(key) if isinstance(cache, OrderedDict) else None
    if cached is not None:
        cache.move_to_end(key)
        return _reuse_cached_route(cached, raw, spec, source_rows, device, stream)
    summary = _summarize_host_route(raw, spec)
    if source_rows is not None:
        source_rows.extend(sum(row[3:]) for row in raw)
    if same_topology and spec.ep_size * spec.num_experts > _HOST_DESCRIPTOR_MAX_COUNTS:
        workspace.route_cache_probe_after = _ROUTE_CACHE_REPROBE_STEPS
    return summary, raw, None


def _cache_host_route(
    workspace: MegaMoeWorkspace | None, spec: MegaMoeSpec, raw: list[list[int]],
    summary: _RouteSummary, metadata: RouteMetadata | None, device: Any,
) -> None:
    """Retain a bounded set of owned descriptors; live graphs own their saved views."""
    if workspace is None or not spec.auto_tokens:
        return
    signature = _route_cache_signature(spec, device)
    cache = getattr(workspace, "route_cache", None)
    if not isinstance(cache, OrderedDict):
        cache = OrderedDict()
        workspace.route_cache = cache
    stream, ready = None, None
    if metadata is not None and torch.device(device).type == "npu":
        stream = torch.npu.current_stream(device)
        ready = torch.npu.Event()
        ready.record(stream)
    key = (signature, _route_descriptor_key(raw))
    cache[key] = _HostRouteCache(signature, raw, summary, metadata,
                                 tuple(sum(row[3:]) for row in raw), stream, ready)
    cache.move_to_end(key)
    while len(cache) > _HOST_ROUTE_CACHE_ENTRIES:
        cache.popitem(last=False)


@torch.inference_mode(False)
@torch.no_grad()
def _dynamic_route_metadata(
    counts: torch.Tensor, gathered: torch.Tensor, host_rows: list[list[int]] | None,
    spec: MegaMoeSpec, capacity: int,
) -> RouteMetadata:
    """Keep wider cache misses on device instead of rebuilding large Host descriptors."""
    if (counts.device.type != "npu" and host_rows is not None
            and spec.ep_size * spec.num_experts <= _HOST_DESCRIPTOR_MAX_COUNTS):
        return _host_route_metadata(host_rows, spec, capacity, counts.device)
    counts_by_source = gathered[:, 3:]
    # The native offsets kernel reads only the source matrix. Materialize the
    # received slice only in the CANN fallback that actually consumes it.
    received_counts = None
    # Retained dispatch sizes must not alias a caller-owned Router count buffer.
    local_counts = counts_by_source[spec.rank_id] if spec.auto_tokens else counts
    return _compute_route_metadata(local_counts, counts_by_source, received_counts, spec, capacity)


def _permute_dynamic_pull(
    hidden_states: torch.Tensor, topk_ids: torch.Tensor, spec: MegaMoeSpec, workspace: MegaMoeWorkspace | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Take the source view only after automatic growth and lease acquisition."""
    if workspace is None or not workspace.in_use or workspace.source_buffer is None:
        raise RuntimeError("Pull permutation requires an initialized, claimed workspace.")
    tokens = hidden_states.shape[0]
    output = workspace.source_buffer[:tokens * spec.top_k]
    return (_permute_topk_input_out(hidden_states, topk_ids, output) if tokens
            else (output, topk_ids.reshape(-1)))


def _can_stage_pull(hidden_states: torch.Tensor, spec: MegaMoeSpec) -> bool:
    """Bound ordinary-memory permutation staging while capacity agreement is pending."""
    return (spec.auto_tokens and spec.dispatch_mode == "pull" and hidden_states.device.type == "npu"
            and hidden_states.numel() * spec.top_k * hidden_states.element_size() <= _PULL_STAGING_MAX_BYTES)


def _stage_dynamic_permutation(
    hidden_states: torch.Tensor, topk_ids: torch.Tensor, spec: MegaMoeSpec, invalid: bool,
    workspace: MegaMoeWorkspace | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Stage only valid automatic routes whose ordinary storage survives heap growth."""
    if invalid or not spec.auto_tokens:
        return None
    if (spec.dispatch_mode == "push"
            or _can_stage_pull(hidden_states, spec) and not getattr(workspace, "route_cache_probe_after", 0)):
        return _permute_topk_input(hidden_states, topk_ids)
    return None


def _publish_staged_pull(
    permuted: tuple[torch.Tensor, torch.Tensor], hidden_states: torch.Tensor,
    spec: MegaMoeSpec, workspace: MegaMoeWorkspace | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish staged rows only after every rank validated and committed its workspace."""
    if workspace is None or not workspace.in_use or workspace.source_buffer is None:
        raise RuntimeError("Pull publication requires an initialized, claimed workspace.")
    output = workspace.source_buffer[:hidden_states.shape[0] * spec.top_k]
    output.copy_(permuted[0])
    return output, permuted[1]


def _materialize_route_permutation(hidden, ids, spec, workspace, permuted=None):
    """Prepare the selected route in the storage its dispatch will consume."""
    if spec.dispatch_mode == "pull":
        return (_permute_dynamic_pull(hidden, ids, spec, workspace) if permuted is None else
                _publish_staged_pull(permuted, hidden, spec, workspace))
    return _permute_topk_input(hidden, ids) if permuted is None else permuted


def _dynamic_header(
    values: tuple[int, int, int], dtype: torch.dtype, device: Any, workspace: MegaMoeWorkspace | None,
    *, stream: Any = None,
) -> torch.Tensor:
    """Encode route validation flags and the local source size."""
    key = (values, dtype, torch.device(device))
    cache = getattr(workspace, "route_header_cache", None)
    cached = cache.get(key) if isinstance(cache, OrderedDict) else None
    if cached is not None:
        cache.move_to_end(key)
        cached.wait(device, stream)
        return cached.tensor
    tensor = _upload_route_tensor(torch.tensor(values, dtype=dtype), device)
    if workspace is not None:
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
            workspace.route_header_cache = cache
        ready = None
        if torch.device(device).type == "npu":
            if stream is None:
                stream = torch.npu.current_stream(device)
            ready = torch.npu.Event()
            ready.record(stream)
        cache[key] = _RouteHeaderCache(key, tensor, stream, ready)
        while len(cache) > _HOST_ROUTE_CACHE_ENTRIES:
            cache.popitem(last=False)
    return tensor


def _dynamic_route_payload(
    hidden_states: torch.Tensor, flat_ids: torch.Tensor, spec: MegaMoeSpec,
    supplied_counts: torch.Tensor | None, autograd_mask: int, workspace: MegaMoeWorkspace | None = None,
    *, stream: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Pack one group-consistent wire format, including coordinated overflow flags."""
    tokens = hidden_states.shape[0]
    flexible = spec.auto_tokens
    bounded = spec.max_receive_rows is not None
    overflow = (tokens * max(spec.hidden_size, spec.top_k) > 2**31 - 1 if flexible and not bounded
                else tokens > spec.max_local_num_tokens)
    invalid_mask = _INVALID_ROUTE_INPUT_MASK if bounded else _INVALID_COUNTS_MASK
    invalid = overflow or bool(autograd_mask & invalid_mask)
    counts = (torch.zeros(spec.num_experts, dtype=torch.int32, device=hidden_states.device) if invalid
              else _resolve_counts(flat_ids, supplied_counts, spec))
    payload_dtype = torch.int32 if flexible else torch.int64
    # An invalid source must still join the same collective before all ranks reject it.
    header_tokens = min(tokens, 2**31 - 1) if flexible else tokens
    header = _dynamic_header((int(overflow), header_tokens, autograd_mask), payload_dtype,
                             hidden_states.device, workspace if flexible else None, stream=stream)
    payload = torch.cat((header, counts.to(payload_dtype)))
    return counts, payload, invalid


def _start_dynamic_gather(payload: torch.Tensor, spec: MegaMoeSpec) -> tuple[torch.Tensor, Any | None]:
    """Match receive storage to the dynamic count wire dtype."""
    if spec.ep_size == 1:
        gathered, work = payload.unsqueeze(0), None
    else:
        gathered = torch.empty((spec.ep_size, payload.numel()), dtype=payload.dtype, device=payload.device)
        work = dist.all_gather_into_tensor(gathered.reshape(-1), payload, group=spec.ep_group, async_op=True)
    return gathered, work


def _reject_route_input(spec: MegaMoeSpec, device, error: Exception, *, invalid_callback: bool = False) -> None:
    """Match the bound peers' count exchange without acquiring a workspace or publishing weights."""
    with torch.inference_mode(False), torch.no_grad():
        try:
            dtype = torch.int32 if spec.auto_tokens else torch.int64
            payload = torch.zeros(spec.num_experts + 3, dtype=dtype, device=device)
            if invalid_callback:
                payload[2] = _INVALID_CALLBACK_MASK
            else:
                payload[0] = 1
            gathered, work = _start_dynamic_gather(payload, spec)
            if work is not None:
                work.wait()
            torch.npu.current_stream(gathered.device).synchronize()
        except RuntimeError as device_error:
            raise error from device_error


def _resolve_dynamic_permutation(
    hidden_states: torch.Tensor, topk_ids: torch.Tensor, spec: MegaMoeSpec,
    workspace: MegaMoeWorkspace | None, permuted: tuple | None, invalid: bool,
    route_stream: Any, prepare_workspace: Callable[..., None] | None,
    gathered: torch.Tensor, work: Any,
) -> tuple[tuple | None, _RouteSummary | None, list | None, RouteMetadata | None, Any]:
    """Resolve the automatic/pull/ordinary permutation branch after the exchange."""
    summary, host_rows, metadata = None, None, None
    if spec.auto_tokens:
        if work is not None:
            work.wait()
            work = None
        summary, host_rows, metadata = _read_cached_route(
            gathered, spec, workspace, hidden_states.device, stream=route_stream)
        if prepare_workspace is None:
            raise RuntimeError("Automatic MegaMoe routes require workspace capacity preparation")
        prepare_workspace(summary.plan_tokens, summary.maximum)
    permuted = (None if invalid else
                _materialize_route_permutation(hidden_states, topk_ids, spec, workspace, permuted))
    return permuted, summary, host_rows, metadata, work


def _finalize_dynamic_route(
    permuted: tuple, counts: torch.Tensor, summary: _RouteSummary | None, host_rows: list | None,
    metadata: RouteMetadata | None, work: Any, gathered: torch.Tensor, spec: MegaMoeSpec,
    workspace: MegaMoeWorkspace | None, device: Any, tokens: int,
) -> PreparedTopKRoute:
    """Complete metadata, optional descriptor caching and the public prepared route."""
    if work is not None:
        work.wait()
    if summary is None:
        prepared = _read_prepared_device_route(gathered, spec, None)
        if prepared is None:
            summary, host_rows = _read_dynamic_route(gathered, spec)
        else:
            summary, host_rows, metadata = prepared
    if metadata is None:
        metadata = _dynamic_route_metadata(counts, gathered, host_rows, spec, summary.capacity)
        metadata = metadata.with_active_experts(summary.all_experts_active, tokens, summary.plan_tokens)
        if host_rows is not None:
            _cache_host_route(workspace, spec, host_rows, summary, metadata, device)
    return PreparedTopKRoute(
        routed_tokens=permuted[0], unpermute_mapping=permuted[1], tokens_per_expert=counts,
        maximum_received_slots=summary.maximum,
        metadata=metadata,
    )


def _prepare_dynamic_route(
    hidden_states: torch.Tensor, topk_ids: torch.Tensor, flat_ids: torch.Tensor, spec: MegaMoeSpec,
    supplied_counts: torch.Tensor | None, workspace: MegaMoeWorkspace | None, autograd_mask: int,
    prepare_workspace: Callable[..., None] | None = None,
) -> PreparedTopKRoute:
    """Exchange variable-length metadata without adding a token-count collective."""
    if (spec.auto_tokens and hidden_states.device.type == "npu"
            and workspace is not None):
        return _prepare_parallel_route(hidden_states, topk_ids, flat_ids, spec, supplied_counts,
                                       workspace, autograd_mask, prepare_workspace)
    # Invalid dynamic ranks must still enter the original collective before failing.
    tokens = hidden_states.shape[0]
    within_limit = (tokens * max(spec.hidden_size, spec.top_k) <= 2**31 - 1 if spec.auto_tokens
                    else tokens <= spec.max_local_num_tokens)
    route_stream = (torch.npu.current_stream(hidden_states.device)
                    if workspace is not None and hidden_states.device.type == "npu" else None)
    permuted = None
    if within_limit and _can_fuse_count(hidden_states, spec, supplied_counts):
        permuted, supplied_counts = _permute_and_count(hidden_states, topk_ids, spec)
    counts, payload, invalid = _dynamic_route_payload(
        hidden_states, flat_ids, spec, supplied_counts, autograd_mask, workspace, stream=route_stream)
    if workspace is not None and spec.dispatch_mode != "pull":
        workspace.wait_for_reuse(stream=route_stream)
    gathered, work = _start_dynamic_gather(payload, spec)
    # Ordinary storage remains valid if count agreement triggers a SHMEM restart.
    if permuted is None:
        permuted = _stage_dynamic_permutation(hidden_states, topk_ids, spec, invalid, workspace)
    permuted, summary, host_rows, metadata, work = _resolve_dynamic_permutation(
        hidden_states, topk_ids, spec, workspace, permuted, invalid, route_stream,
        prepare_workspace, gathered, work)
    return _finalize_dynamic_route(
        permuted, counts, summary, host_rows, metadata, work, gathered, spec, workspace, hidden_states.device, tokens)


@contextmanager
def _bounded_route_side_stream(workspace: MegaMoeWorkspace, caller: Any, device: Any,
                               inputs: tuple[torch.Tensor | None, ...]) -> Iterator[Any]:
    """Retain inputs on the preparation stream and join it even on failure."""
    stream = workspace.route_preparation_stream
    if stream is None:
        stream = torch.npu.Stream(device=device)
        workspace.route_preparation_stream = stream
    stream.wait_stream(caller)
    for tensor in inputs:
        if tensor is not None:
            tensor.record_stream(stream)
    try:
        yield stream
    finally:
        caller.wait_stream(stream)


def _prepare_indexed_route_records(
    workspace: MegaMoeWorkspace, spec: MegaMoeSpec, *, logical_rows: int,
    pull: bool, needs_growth: bool, caller_stream: bool, stream: Any, device: Any,
) -> tuple[torch.Tensor, tuple[int, int] | None]:
    """Select the destination of packed indices without interpreting route geometry."""
    if not pull or needs_growth:
        # Temporary records survive collective heap growth and are published after validation.
        bounds = indexed_route_words(
            logical_rows, spec.ep_size, wave_experts=spec.num_experts if not pull and spec.compute_split else 0,
        )
        return torch.empty(bounds[1], dtype=torch.int32, device=device), bounds
    if not caller_stream:
        workspace.wait_for_reuse(stream=stream)
    return workspace.dispatch_indices, None


def _build_indexed_records(spec, args, ids, probabilities, mapping, storage, pull, wave, bound, ordered,
                           scratch_bytes=0):
    """Emit logical records without changing the planner's physical offsets."""
    return multicore_ops.bounded_indexed_route(
        *args, ids.contiguous(), probabilities.float().contiguous(), mapping, storage,
        2 * spec.num_cube_cores, scratch_bytes=scratch_bytes, pull=pull,
        wave_compute_rows=wave, source_token_bound=bound, expert_order=ordered)


def _push_records(storage, bounds, wave, rows):
    """Keep the Wave directory after the records only for tiled Push."""
    start, end = bounds
    return storage[start:end if wave else start + 2 * rows]


def _indexed_records(ids, probabilities, spec, ub_bytes, wire, workspace, tokens, cap):
    """Sort logical IDs into the same record layout as ordinary indexed Dispatch."""
    pull = spec.dispatch_mode == "pull"
    wave = 0 if pull else spec.compute_split or 0
    source_bound = spec.device_route_token_bound or tokens
    mapping, layout = _indexed_mapping(spec, ids, source_bound)
    storage, bounds = _prepare_indexed_route_records(
        workspace, spec, logical_rows=ids.numel(), pull=pull, needs_growth=False,
        caller_stream=True, stream=None, device=ids.device)
    # The planner already checked participation. The sort needs only the physical counts.
    payload = wire.clone(memory_format=torch.contiguous_format)
    payload[:, 2].zero_()
    ordered = bool(spec.reduction_cores) and not spec.indexed_moonep
    # Empty routes need a positive address bound, without inserting a token.
    args = (payload, spec.rank_id, ub_bytes, spec.hidden_size,
            max(1, cap), ids.numel() // spec.top_k, spec.top_k)
    views = _build_indexed_records(
        spec, args, ids, probabilities, mapping, storage, pull, wave, source_bound, ordered)
    records = None if pull else _push_records(storage, bounds, wave, ids.numel())
    order = mapping if spec.indexed_moonep else views[-1] if ordered else None
    return mapping, records, order, layout


def _allocate_route_indices(spec, flat_ids, token_bound, workspace, *, pull, needs_growth, early_source, stream):
    """Push uses private local indices. Pull also needs the agreed source bound and workspace owner."""
    mapping, layout = _indexed_mapping(spec, flat_ids, token_bound)
    if mapping is None:
        return None, None, None, None
    storage, bounds = _prepare_indexed_route_records(
        workspace, spec, logical_rows=token_bound * spec.top_k if pull and token_bound else flat_ids.numel(),
        pull=pull, needs_growth=needs_growth, caller_stream=early_source, stream=stream, device=flat_ids.device,
    )
    return mapping, layout, storage, bounds


def _build_device_metadata(spec, gathered, hidden, tokens, maximum, flat_ids, probabilities,
                           mapping, index_storage, pull, scratch_bytes, push_wave_rows, token_bound):
    """Submit metadata only after validating exact counts and allocating the required indices."""
    # The device validates every destination against the same bound.
    # All-empty exact routes have zero live rows, but the native address
    # bound must be positive. Preserve zero tokens and the original counts.
    args = (gathered, spec.rank_id, device_ub_bytes(hidden.device.index), spec.hidden_size,
            max(1, maximum), tokens, spec.top_k)
    if mapping is not None:
        views = _build_indexed_records(
            spec, args, flat_ids, probabilities, mapping, index_storage, pull, push_wave_rows,
            token_bound or 0, bool(spec.reduction_cores), scratch_bytes)
        launch_scratch = views.pop() if scratch_bytes else None
    elif scratch_bytes:
        views = multicore_ops.bounded_route(*args, scratch_bytes=scratch_bytes)
        launch_scratch = views.pop()
    else:
        views, launch_scratch = multicore_ops.bounded_route(*args), None
    return views, launch_scratch


def _publish_indexed_records(workspace, pull, index_storage, index_bounds, push_wave_rows, rows, caller):
    """Publish the Pull record prefix to SHMEM or return the live Push records."""
    records = None
    if index_bounds is not None:
        record_start, index_words = index_bounds
        if pull:
            workspace.dispatch_indices[record_start:index_words].copy_(index_storage[record_start:])
            index_storage.record_stream(caller)
        else:
            records = _push_records(index_storage, index_bounds, push_wave_rows, rows)
            records.record_stream(caller)
    return records


def _bind_metadata_views(views, capacity, tokens, plan_tokens, hidden_size, summary, spatial_buffers, caller):
    """Register shared allocation owners and interpret the per-route metadata."""
    # All metadata views share two allocations. Register each owner once.
    for buffer in (views[0], views[2], *spatial_buffers):
        if buffer is not None:
            buffer.record_stream(caller)
    active = summary is not None and summary.all_experts_active
    return _metadata_from_views(views, capacity, tokens, plan_tokens, hidden_size, active=active)


def _metadata_from_views(views, capacity, tokens, plan_tokens, hidden_size, *, active=False):
    """Bind the same current geometry to the row and optional element planes."""
    geometry = (capacity, tokens, plan_tokens, active)
    elements = (None if hidden_size == 1 else
                (hidden_size, RouteMetadata(*views[7:], *geometry)))
    return RouteMetadata(*views[:7], *geometry, _elements=elements)


def _read_exact_capacity(gathered, spec):
    """Read exact receive and source capacities before allocating local workspace."""
    summary, _ = _read_dynamic_route(gathered, spec)
    if summary.maximum > (2**31 - 1) // spec.hidden_size:
        raise RuntimeError("MegaMoE receive capacity exceeds native INT32 size limits")
    return summary


def _gather_device_route(hidden, flat_ids, spec, supplied_counts, autograd_mask, workspace, stream,
                         indexed_dispatch, quantize_source, size_scratch, prepare_source):
    """Join counter exchange after optionally sizing scratch and publishing the local source."""
    # The existing device validation also checks that every source uses the same row layout.
    scratch_bytes, permuted = 0, None
    layout_bit = _INDEXED_SOURCE_MASK if indexed_dispatch else 0
    if quantize_source:
        layout_bit |= _MXFP8_SOURCE_MASK
    counts, payload, _ = _dynamic_route_payload(
        hidden, flat_ids, spec, supplied_counts, autograd_mask | layout_bit, workspace, stream=stream)
    gathered, work = _start_dynamic_gather(payload, spec)
    try:
        # Join the count exchange before rejecting an oversized source. Peers see
        # the actual length in the header, and no local write can exceed the bound.
        if spec.device_route_token_bound is not None and hidden.shape[0] > spec.device_route_token_bound:
            raise ValueError("MegaMoE input exceeds device_route_token_bound")
        if size_scratch is not None:
            scratch_bytes = size_scratch()
        if prepare_source is not None:
            # Let the count exchange run while the caller stream permutes into the source buffer.
            permuted = prepare_source()
    finally:
        if work is not None:
            work.wait()  # Metadata must see the completed count exchange.
    return counts, gathered, scratch_bytes, permuted


def _bounded_scratch_sizer(size_launch_scratch, plan_tokens, *, pull, exact):
    """Defer the bounded Pull scratch-size query until after issuing AllGather."""
    if size_launch_scratch is not None and pull and not exact:
        return lambda: size_launch_scratch(plan_tokens)
    return None


def _prepare_metadata_consumers(stream, invalid_preparation, needs_growth, prepare_local):
    """Wait for validation before local expert preparation when required."""
    if invalid_preparation:
        # Converge invalid participation on the device before preparing local expert operands.
        stream.synchronize()
        raise RuntimeError("MegaMoE device route rejected local expert preparation")
    if needs_growth:
        # Check the gathered route before entering collective heap growth.
        stream.synchronize()
    return prepare_local() if prepare_local is not None else None


def _select_metadata_stream(hidden, ids, flat_ids, supplied_counts, probabilities, spec, workspace,
                             exact, needs_growth, invalid_preparation):
    """Return the caller, early source permission, known launch stream and preparation scope."""
    caller = torch.npu.current_stream(hidden.device)
    # Exact indexed routing must read the gathered capacity before preparing the
    # source. No independent permutation runs alongside that exchange.
    if (exact and spec.fuse_token_permute and spec.precision == "bf16" and not invalid_preparation
            and hidden.device.type == "npu" and hidden.device.index == torch.npu.current_device()):
        return caller, False, caller, nullcontext(caller)
    early_source = not exact and spec.ep_size > 1 and not needs_growth and not invalid_preparation
    stream_scope = (nullcontext(caller) if early_source else _bounded_route_side_stream(
        workspace, caller, hidden.device, (hidden, ids, flat_ids, supplied_counts, probabilities),
    ))
    reuse_caller = (early_source and spec.fuse_token_permute and spec.dispatch_mode != "pull"
                    and hidden.device.index == torch.npu.current_device())
    return caller, early_source, caller if reuse_caller else None, stream_scope


def _route_needs_growth(workspace, slots, maximum, pull):
    """Pull reserves source rows, while Push additionally covers the largest destination."""
    if workspace.routed_slots < slots:
        return True
    return workspace.source_buffer is None if pull else workspace.expert_capacity < maximum


def _indexed_mapping(spec, flat_ids, token_bound):
    """Return live token indices and, for Pull, their common physical layout across peers."""
    if not spec.fuse_token_permute:
        return None, None
    if spec.dispatch_mode == "push":
        return torch.empty_like(flat_ids, dtype=torch.int32), None
    slots = token_bound * spec.top_k if token_bound is not None else flat_ids.numel()
    layout = torch.empty(slots, dtype=torch.int32, device=flat_ids.device)
    return layout[:flat_ids.numel()], layout


def _prepare_exact_indices(spec, gathered, flat_ids, workspace, pull, stream, lease_stream):
    """Overlap private Push allocation with the exchange, keeping publication behind validation."""
    indices = None
    if not pull and lease_stream is not None:
        # Only the local Top-K shape determines these buffers. No workspace
        # storage or peer-visible state is touched before the count readback.
        indices = _allocate_route_indices(
            spec, flat_ids, None, workspace, pull=False, needs_growth=False, early_source=False, stream=stream)
    summary = _read_exact_capacity(gathered, spec)
    growth = _route_needs_growth(workspace, summary.plan_tokens * spec.top_k, summary.maximum, pull)
    if indices is None:
        indices = _allocate_route_indices(
            spec, flat_ids, summary.plan_tokens, workspace, pull=pull, needs_growth=growth,
            early_source=False, stream=stream)
    return summary, growth, indices


def _prepare_device_metadata_route(hidden: torch.Tensor, ids: torch.Tensor, flat_ids: torch.Tensor,
                           spec: MegaMoeSpec, supplied_counts: torch.Tensor | None,
                           workspace: MegaMoeWorkspace, autograd_mask: int,
                           prepare_workspace: Callable[[int, int], None] | None,
                           prepare_execution: Callable | None = None,
                           prepare_local: Callable[[], Any] | None = None,
                           size_launch_scratch: Callable[[int], int] | None = None, *,
                           probabilities: torch.Tensor | None = None) -> PreparedTopKRoute:
    """Prepare indexed or bounded route operands from the current count exchange.

    Exact routing reads its summary before committing workspace capacity. Bounded routing
    validates its configured envelope on Device. Indexed Pull uses equal physical
    record strides across the EP group even when actual input lengths differ.
    """
    pull = spec.dispatch_mode == "pull"
    if prepare_workspace is None:
        raise RuntimeError("MegaMoE device routing requires automatic workspace management")
    tokens = hidden.shape[0]
    exact = spec.route_mode == "exact"
    token_bound = spec.device_route_token_bound
    reserved_tokens = tokens if token_bound is None else token_bound
    plan_tokens = _route_plan_tokens(reserved_tokens)
    capacity = 0 if exact else _device_route_capacity(spec, reserved_tokens)
    maximum = capacity
    indexed_dispatch = spec.fuse_token_permute
    quantize_source = spec.forward_dispatch_dtype == "mxfp8"
    push_wave_rows = 0 if pull else spec.compute_split or 0

    def _prepare_source():
        prepare_workspace(plan_tokens, maximum)
        if indexed_dispatch:
            if not pull:
                return None
            source = workspace.source_buffer
            if not quantize_source:
                source[:tokens].copy_(hidden)
            return source[:tokens]
        return _permute_dynamic_pull(hidden, ids, spec, workspace)
    needs_growth = not exact and _route_needs_growth(workspace, plan_tokens * spec.top_k, maximum, pull)
    invalid_preparation = autograd_mask & (_INVALID_WEIGHT_MASK | _SHARED_TILING_ERROR_MASK)
    caller, early_source, lease_stream, stream_scope = _select_metadata_stream(
        hidden, ids, flat_ids, supplied_counts, probabilities, spec, workspace,
        exact, needs_growth, invalid_preparation,
    )
    scratch_sizer = _bounded_scratch_sizer(size_launch_scratch, plan_tokens, pull=pull, exact=exact)
    summary = None
    with stream_scope as stream:
        with (nullcontext() if lease_stream is not None else torch.npu.stream(stream)):
            counts, gathered, scratch_bytes, permuted = _gather_device_route(
                hidden, flat_ids, spec, supplied_counts, autograd_mask, workspace, stream,
                indexed_dispatch, quantize_source, scratch_sizer, _prepare_source if early_source else None,
            )
            if exact:
                summary, needs_growth, indices = _prepare_exact_indices(
                    spec, gathered, flat_ids, workspace, pull, stream, lease_stream)
                capacity, plan_tokens, maximum = summary[:3]
                token_bound = plan_tokens
                if pull and size_launch_scratch is not None:
                    scratch_bytes = size_launch_scratch(plan_tokens)
            else:
                indices = _allocate_route_indices(
                    spec, flat_ids, token_bound, workspace, pull=pull, needs_growth=needs_growth,
                    early_source=early_source, stream=stream)
            mapping, index_layout_mapping, index_storage, index_bounds = indices
            views, launch_scratch = _build_device_metadata(
                spec, gathered, hidden, tokens, maximum, flat_ids, probabilities, mapping,
                index_storage, pull, scratch_bytes, push_wave_rows, token_bound,
            )
        order = views.pop() if spec.reduction_cores else None
        local = _prepare_metadata_consumers(stream, invalid_preparation, needs_growth, prepare_local)
        if not early_source:
            permuted = _prepare_source()
            if indexed_dispatch and stream is not caller:
                mapping.record_stream(caller)
                if order is not None:
                    order.record_stream(caller)
        if indexed_dispatch:
            permuted = permuted, mapping
        records = _publish_indexed_records(
            workspace, pull, index_storage, index_bounds, push_wave_rows, flat_ids.numel(), caller,
        )
        prepared = (None if prepare_execution is None or not pull else
                    prepare_execution(plan_tokens, capacity, permuted[0]))
    metadata = _bind_metadata_views(
        views, capacity, tokens, plan_tokens, spec.hidden_size, summary,
        (counts, launch_scratch), caller,
    )
    return PreparedTopKRoute(
        routed_tokens=permuted[0], unpermute_mapping=permuted[1], tokens_per_expert=counts,
        maximum_received_slots=maximum, metadata=metadata, forward_preparation=prepared,
        local_preparation=local, launch_scratch=launch_scratch,
        indexed_dispatch=indexed_dispatch, dispatch_records=records,
        indexed_layout_mapping=index_layout_mapping, reduction_mapping=order, caller_stream=lease_stream)


@contextmanager
def _route_stream(stream: Any, caller: Any) -> Iterator[None]:
    """Restore the known caller on this device, including on collective failures."""
    device = getattr(caller, "device_index", None)
    if device is None or device != getattr(stream, "device_index", None) or device != torch.npu.current_device():
        with torch.npu.stream(stream):
            yield
        return
    torch.npu.set_stream(stream)
    try:
        yield
    finally:
        torch.npu.set_stream(caller)


def _prepare_parallel_route(hidden: torch.Tensor, ids: torch.Tensor, flat_ids: torch.Tensor,
                            spec: MegaMoeSpec, supplied_counts: torch.Tensor | None,
                            workspace: MegaMoeWorkspace, autograd_mask: int,
                            prepare_workspace: Callable[[int, int], None] | None) -> PreparedTopKRoute:
    """Run count exchange/readback independently of source-token permutation.

    Pull can fill an existing source allocation while counts are pending. A
    short lease orders previous users and prevents replacement during the write
    submission. Capacity agreement may subsequently replace that allocation;
    a restart quiesces writes, and only that case repeats the permutation.
    No receive bound, route count or activation is cached here.
    """
    if prepare_workspace is None:
        raise RuntimeError("Automatic MegaMoe routes require workspace capacity preparation")
    caller = torch.npu.current_stream(hidden.device)
    stream = workspace.route_preparation_stream
    if stream is None:
        stream = torch.npu.Stream(device=hidden.device)
        workspace.route_preparation_stream = stream
    stream.wait_stream(caller)
    # Inputs may have been allocated on any caller stream. Keep their storage
    # alive on the side stream, including exceptional exits before D2H waits.
    for tensor in (hidden, ids, flat_ids, supplied_counts):
        if tensor is not None:
            tensor.record_stream(stream)
    joined = False
    try:
        with _route_stream(stream, caller):
            if spec.dispatch_mode == "push":
                workspace.wait_for_reuse(stream=stream)
            counts, payload, invalid = _dynamic_route_payload(
                hidden, flat_ids, spec, supplied_counts, autograd_mask, workspace, stream=stream)
            gathered, work = _start_dynamic_gather(payload, spec)
        permuted, source_owner = _stage_parallel_permutation(hidden, ids, spec, workspace, caller, invalid)
        summary, host_rows, metadata, pending = _collect_parallel_metadata(
            hidden, counts, gathered, work, spec, workspace, stream, caller)
        # D2H completion already proves the normal path's descriptors ready.
        # Only fallback metadata needs another device-stream dependency.
        if pending is None:
            caller.wait_stream(stream)
            metadata.record_stream(caller)
        else:
            pending.record_stream(caller)
        joined = True
        counts.record_stream(caller)
        prepare_workspace(summary[1], summary[2])
        if spec.dispatch_mode == "pull":
            if permuted is None or source_owner is not workspace.source_buffer:
                # First materialization or any rank's source growth needs the
                # new owner. Never read an old view invalidated by restart.
                permuted = _permute_dynamic_pull(hidden, ids, spec, workspace)
        return _finalize_dynamic_route(
            permuted, counts, summary, host_rows, metadata, None, gathered, spec,
            workspace, hidden.device, hidden.shape[0])
    finally:
        # A launch failure or invalid route must not let the caller reuse input
        # storage while already-enqueued count work still consumes it.
        if not joined:
            caller.wait_stream(stream)


def _stage_parallel_permutation(hidden, ids, spec, workspace, caller, invalid):
    """Prepare input rows early when the current source storage fits."""
    if invalid:
        return None, None
    if spec.dispatch_mode == "push":
        return _permute_topk_input(hidden, ids), None
    if (workspace.source_buffer is not None
          and hidden.shape[0] * spec.top_k <= workspace.source_buffer.shape[0]):
        # Local output shape is known without routing counts. Do not
        # publish a peer-ready signal or assume other ranks fit yet.
        workspace.claim(stream=caller)
        try:
            source_owner = workspace.source_buffer
            permuted = _permute_dynamic_pull(hidden, ids, spec, workspace)
        finally:
            workspace.release(stream=caller)
        return permuted, source_owner
    return None, None


def _collect_parallel_metadata(hidden, counts, gathered, work, spec, workspace, stream, caller):
    """Consume the count exchange on the side stream and return ready or queued metadata."""
    with _route_stream(stream, caller):
        if work is not None:
            work.wait()
        pending = _start_prepared_device_route(gathered, spec, stream)
        if pending is None:
            summary, host_rows, metadata = _read_cached_route(
                gathered, spec, workspace, hidden.device, stream=stream)
        else:
            summary, host_rows, metadata = pending.finish(spec)
        if metadata is None:
            metadata = _dynamic_route_metadata(counts, gathered, host_rows, spec, summary[0])
            active = False if host_rows is None else all(
                sum(row[3 + expert] for row in host_rows) > 0
                for expert in range(spec.rank_id * spec.local_experts, (spec.rank_id + 1) * spec.local_experts))
            metadata = metadata.with_active_experts(active, hidden.shape[0], summary[1], capacity=summary[0])
    return summary, host_rows, metadata, pending


class _EmptyTopKOutput(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Preserve distributed expert backward and the empty probability gradient."""

    @staticmethod
    # pylint: disable-next=arguments-differ
    def forward(ctx: Any, expert_output: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
        """Return empty token output while retaining Router gradient metadata."""
        ctx.probability_shape = probabilities.shape
        ctx.probability_dtype = probabilities.dtype
        ctx.probability_device = probabilities.device
        return expert_output.new_empty(expert_output.shape)

    @staticmethod
    # pylint: disable-next=arguments-differ
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Preserve requested expert and empty probability gradients."""
        grad_experts = grad_output if ctx.needs_input_grad[0] else None
        grad_probabilities = (grad_output.new_empty(ctx.probability_shape, dtype=ctx.probability_dtype,
                                                  device=ctx.probability_device)
                              if ctx.needs_input_grad[1] else None)
        return grad_experts, grad_probabilities


def restore_topk_output(
    expert_output: torch.Tensor,
    unpermute_mapping: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Restore token order and apply Router weights with the native NPU op.

    Args:
        expert_output: Expert outputs in the expanded routing order.
        unpermute_mapping: Inverse mapping retained by the source permutation.
        topk_weights: Router weights for the original token rows.

    Returns:
        Weighted expert outputs in the original token order.
    """
    if topk_weights.shape[0] == 0:
        # Keep both the expert backward and the empty routing-weight gradient connected.
        return _EmptyTopKOutput.apply(expert_output, topk_weights)
    return load_torch_npu().npu_moe_token_unpermute(
        expert_output,
        unpermute_mapping,
        probs=topk_weights.float().contiguous(),
    )
