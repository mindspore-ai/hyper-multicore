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
"""Owned directional workspace for managed Torch MegaMoe execution."""

from __future__ import annotations

import math
import threading
import weakref
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch

from hyper_multicore import _automatic, _collective, shmem
from hyper_multicore.scheduler.config import (
    MIN_EVENT_CAPACITY,
    align_event_capacity,
    event_workspace_bytes,
)
from hyper_multicore.shmem import _lifecycle
from hyper_multicore.shmem._lifecycle import _AllocationSpec
from hyper_multicore.shmem._runtime import _synchronize_or_report

from .probability import PROBABILITY_PLANES, ProbabilityPlane
from .backends.mxfp8.forward_waves import forward_wave_extra_events, resolve_forward_wave_config
from .spec import (
    BASE_INDEXED, IndexedPushDefaults, MegaMoeSpec, _initial_receive_capacity, expert_event_layout,
    token_wave_tile_capacity,
)


def agree_symmetric_teardown(group: Any, remaining: tuple[bool, ...], *, owner: str) -> None:
    """Ensure peers will free the same ordered allocations, including on retry."""
    peers = _collective.exchange(remaining, group=group, failure_prefix=f"{owner} symmetric teardown")
    if any(peer != remaining for peer in peers):
        raise RuntimeError(f"{owner} partial symmetric teardown differs across ranks; restart the process")

# The composed Cube-only GMM and SwiGLU-grad kernels do not use these
# tensor arguments. Keep non-empty ABI placeholders; native tiling reserves
# the separate CANN library workspace needed by the enclosing operator.
_GMM_WORKSPACE_BYTES = 512
_SWIGLU_GRAD_WORKSPACE_BYTES = 512
_WORKSPACE_ALIGNMENT = 512


def _workspace_event_experts(specification: Mapping[str, Any]) -> int:
    """Reserve counter space for the widest route that can use this workspace."""
    experts = specification["num_experts"]
    if not specification.get("hot_replica"):
        return experts
    slots = specification.get("replica_slots_per_rank")
    if specification.get("precision") == "mxfp8" and slots is not None:
        return experts + specification["ep_size"] * slots
    return 2 * experts


def indexed_route_words(routes: int, ep_size: int, *, wave_experts: int = 0) -> tuple[int, int]:
    """Return the start of the published records and the full scratch size in int32 words."""
    aligned = (routes + 7) // 8 * 8
    metadata_words = 2 * wave_experts if wave_experts else 3 * ep_size
    return 6 * aligned, 8 * aligned + metadata_words


def _pull_source_rows(routed_slots: int, top_k: int, dtype: torch.dtype, *, indexed: bool, packed_scales: bool) -> int:
    """Allow dY and replay X to coexist before the optional packed scale plane."""
    if not indexed:
        return routed_slots
    tokens = routed_slots // top_k
    if not packed_scales:
        return 2 * tokens
    # Count bytes per hidden column. Ordinary Dispatch packs one scale per route
    # after two BF16 planes. MX replay packs two after dY, X and its natural scale.
    planes = 2 * tokens * dtype.itemsize
    replay = tokens * (dtype.itemsize + 1)
    groups = max(planes * 32 + routed_slots, replay * 32 + tokens + 2 * routed_slots)
    per_row = 32 * dtype.itemsize
    return (groups + per_row - 1) // per_row


def _push_receive_spec(rows: int, hidden_size: int, dtype: torch.dtype, *, mxfp8: bool) -> _AllocationSpec:
    """Keep the MX data plane followed by one scale byte per 32 elements."""
    if mxfp8:
        elements = rows * hidden_size
        return _AllocationSpec((elements + elements // 32,), torch.uint8, _WORKSPACE_ALIGNMENT)
    return _AllocationSpec((rows, hidden_size), dtype, _WORKSPACE_ALIGNMENT)


def _workspace_event_capacity(
    num_experts: int,
    ep_size: int,
    precision: str,
    shared_intermediate_size: int | None,
    *,
    dispatch_mode: str = "push",
    fuse_token_permute: bool = False,
    compute_split: int | None = None,
    indexed_defaults: IndexedPushDefaults = BASE_INDEXED,
) -> int:
    """Return event capacity including optional forward slot-wave counters."""
    event_capacity, _ = expert_event_layout(num_experts, ep_size, precision, shared_intermediate_size)
    if dispatch_mode == "push" and precision == "mxfp8" and fuse_token_permute and compute_split is None:
        waves, _ = resolve_forward_wave_config(indexed_defaults)
        extra = forward_wave_extra_events(num_experts // ep_size, waves=waves)
        if extra:
            event_capacity = align_event_capacity(event_capacity + extra)
    return event_capacity


def _workspace_allocation_specs(
    *,
    dispatch_mode: str,
    routed_slots: int,
    receive_capacity: int,
    hidden_size: int,
    ep_size: int,
    num_experts: int,
    dtype: torch.dtype,
    apply_probs_before_fc2: bool = False,
    precision: str = 'bf16',
    shared_intermediate_size: int | None = None,
    fuse_token_permute: bool = False,
    replica_replay: bool = False,
    fuse_route_metadata: bool = False,
    top_k: int = 1,
    dispatch_dtypes: tuple[str, str] = ("bf16", "bf16"),
    replay_dtype: str | None = None,
    compute_split: int | None = None,
    indexed_defaults: IndexedPushDefaults = BASE_INDEXED,
) -> tuple[tuple[str, _AllocationSpec], ...]:
    """Return the single ordered physical Allocation description for a workspace."""
    if dispatch_mode == "pull":
        rows = _pull_source_rows(routed_slots, top_k, dtype, indexed=fuse_token_permute,
                                 packed_scales=ep_size > 1 and "mxfp8" in dispatch_dtypes)
        data = ("source_buffer", _AllocationSpec((rows, hidden_size), dtype, _WORKSPACE_ALIGNMENT))
    else:
        # X and dY share one Push destination. Either BF16 transfer needs the full plane.
        compact = dispatch_dtypes == ("mxfp8", "mxfp8")
        data = ("expert_buffer", _push_receive_spec(receive_capacity, hidden_size, dtype, mxfp8=compact))
    event_capacity = _workspace_event_capacity(
        num_experts, ep_size, precision, shared_intermediate_size,
        dispatch_mode=dispatch_mode, fuse_token_permute=fuse_token_permute, compute_split=compute_split,
        indexed_defaults=indexed_defaults,
    )
    event_bytes = event_workspace_bytes(ep_size, event_capacity)
    if dispatch_mode == "push" and compute_split is not None:
        event_bytes += 4 * token_wave_tile_capacity(receive_capacity, num_experts // ep_size, compute_split)
    # Persistent generation lines and padded [status, tokens, mask, counts...] rows.
    # Only the graph counter prefix is reset between invocations.
    route_bytes = 0
    if fuse_route_metadata:
        lines_per_peer = (num_experts + 3 + 15) // 16 + int(ep_size > 1)
        route_bytes = ep_size * lines_per_peer * 64
    allocations = (
        data,
        ("routed_buffer", _AllocationSpec((routed_slots, hidden_size), dtype, _WORKSPACE_ALIGNMENT)),
        ("forward_event_counters", _AllocationSpec((event_bytes + route_bytes,), torch.uint8, _WORKSPACE_ALIGNMENT)),
        ("backward_event_counters", _AllocationSpec((event_bytes,), torch.uint8, _WORKSPACE_ALIGNMENT)),
    )
    if fuse_token_permute or (replica_replay and dispatch_mode == "push"):
        if dispatch_mode == "pull":
            _, index_words = indexed_route_words(routed_slots, ep_size)
            allocations += (("dispatch_indices", _AllocationSpec((index_words,), torch.int32, _WORKSPACE_ALIGNMENT)),)
        elif replay_dtype is not None:
            replay = _push_receive_spec(receive_capacity, hidden_size, dtype, mxfp8=replay_dtype == "mxfp8")
            allocations += (("input_replay_buffer", replay),)
    if apply_probs_before_fc2:
        # Cover every lossless destination before expert placement changes rows.
        allocations += (("probability_workspace", _AllocationSpec(
            (PROBABILITY_PLANES, ep_size * routed_slots), torch.float32, _WORKSPACE_ALIGNMENT)),)
    if precision == "mxfp8" and dispatch_mode == "push" and not apply_probs_before_fc2:
        # Initial allocation and heap restart must bind the growing receive area last.
        return (*allocations[1:], allocations[0])
    return allocations


def _spec_workspace_bytes(
    specification: Mapping[str, Any], dtype: torch.dtype, *, receive_capacity: int | None = None,
) -> int:
    """Return planned symmetric bytes for one execution-resource group."""
    local_tokens = specification["local_num_tokens"]
    routed_slots = local_tokens * specification["top_k"]
    capacity = _initial_receive_capacity(specification) if receive_capacity is None else receive_capacity
    if specification.get("dispatch_mode", "push") == "pull":
        capacity = routed_slots
    recompute = specification.get("recompute")
    allocations = _workspace_allocation_specs(
        dispatch_mode=specification.get("dispatch_mode", "push"),
        routed_slots=routed_slots,
        receive_capacity=capacity,
        hidden_size=specification["hidden_size"],
        ep_size=specification["ep_size"],
        num_experts=_workspace_event_experts(specification),
        dtype=dtype,
        apply_probs_before_fc2=specification.get("apply_probs_before_fc2", False),
        precision=specification.get("precision", "bf16"),
        shared_intermediate_size=specification.get("shared_intermediate_size"),
        fuse_token_permute=specification.get("fuse_token_permute", False),
        replica_replay=specification.get("device_replica_planner", False) and specification["recompute"].permute,
        fuse_route_metadata=specification.get("fuse_route_metadata", False),
        top_k=specification["top_k"],
        dispatch_dtypes=(specification.get("forward_dispatch_dtype", "bf16"),
                         specification.get("backward_dispatch_dtype", "bf16")),
        replay_dtype=specification.get("input_replay_dtype", "bf16") if recompute and recompute.permute else None,
        compute_split=specification.get("compute_split"),
        indexed_defaults=specification.get("indexed_defaults", BASE_INDEXED),
    )
    return sum(
        spec.dtype.itemsize * math.prod(spec.shape)
        + spec.alignment_bytes - 1
        for _, spec in allocations
    )


def _bound_workspace_allocations(
    spec: MegaMoeSpec, dtype: torch.dtype, receive_capacity: int, *, event_experts: int | None = None,
):
    return _workspace_allocation_specs(
        dispatch_mode=spec.dispatch_mode,
        routed_slots=spec.routed_slots,
        receive_capacity=receive_capacity,
        hidden_size=spec.hidden_size,
        ep_size=spec.ep_size,
        num_experts=event_experts or spec.num_experts,
        dtype=dtype,
        apply_probs_before_fc2=spec.apply_probs_before_fc2,
        precision=spec.precision,
        shared_intermediate_size=spec.shared_intermediate_size,
        fuse_token_permute=spec.fuse_token_permute,
        replica_replay=spec.device_replica_planner and spec.recompute.permute,
        fuse_route_metadata=spec.fuse_route_metadata,
        top_k=spec.top_k,
        dispatch_dtypes=(spec.forward_dispatch_dtype, spec.backward_dispatch_dtype),
        replay_dtype=spec.input_replay_dtype if spec.recompute.permute else None,
        compute_split=spec.compute_split, indexed_defaults=spec.indexed_defaults,
    )


def _event_counter_bytes(spec: MegaMoeSpec) -> int:
    event_capacity = _workspace_event_capacity(
        spec.num_experts, spec.ep_size, spec.precision, spec.shared_intermediate_size,
        dispatch_mode=spec.dispatch_mode, fuse_token_permute=spec.fuse_token_permute,
        compute_split=spec.compute_split, indexed_defaults=spec.indexed_defaults,
    )
    return 4 * event_capacity


class ProbabilityWorkspace:
    """Cache scalar-plane aliases for one allocation and one immutable plan stride."""

    def __init__(self, buffer: torch.Tensor, stride: int) -> None:
        """Create probability-plane views using the committed allocation stride."""
        self.buffer = buffer
        self.stride = stride
        self.planes = (buffer if buffer.shape[1] == stride else
                       buffer.reshape(-1)[:PROBABILITY_PLANES * stride].view(PROBABILITY_PLANES, stride))
        self.raw = buffer.view(torch.uint8).reshape(-1)
        self.source = self.planes[ProbabilityPlane.SOURCE]
        self.returned_gradient = self.planes[ProbabilityPlane.RETURNED_GRADIENT]

    def slice(self, rows: int, *, gradient: bool = False) -> torch.Tensor:
        """Reuse a prefix while keeping each direction's actual row extent local."""
        if not 0 <= rows <= self.stride:
            raise ValueError("Probability rows exceed the current plan stride")
        view = self.returned_gradient if gradient else self.source
        if view.numel() != rows:
            view = self.planes[ProbabilityPlane.RETURNED_GRADIENT if gradient else ProbabilityPlane.SOURCE, :rows]
            if gradient:
                self.returned_gradient = view
            else:
                self.source = view
        return view


@dataclass
class MegaMoeWorkspace:
    """Buffers owned by one standalone or explicitly shared resource group."""

    shared: bool
    dtype: Any | None = None
    device: Any | None = None
    expert_capacity: int = 0
    routed_slots: int = 0
    dispatch_mode: str = "push"
    transport_engine: str = "mte"
    source_buffer: Any | None = None
    expert_buffer: Any | None = None
    mx_receive_views: tuple[torch.Tensor, torch.Tensor] | None = field(default=None, init=False, repr=False)
    shared_forward_scratch: tuple[tuple[int, int, Any], dict[str, torch.Tensor]] | None = field(
        default=None, init=False, repr=False)
    input_replay_buffer: Any | None = None
    routed_buffer: Any | None = None
    dispatch_indices: Any | None = None
    forward_event_counters: Any | None = None
    backward_event_counters: Any | None = None
    gmm_workspace: Any | None = None
    probability_workspace: Any | None = None
    probability_views: ProbabilityWorkspace | None = field(default=None, init=False, repr=False)
    swiglu_grad_workspace: Any | None = None
    completion_event: Any | None = None
    completion_stream: Any | None = field(default=None, repr=False)
    lease_stream: Any | None = field(default=None, repr=False)
    in_use: bool = False
    closing: bool = False
    used: bool = False
    event_experts: int | None = None
    event_counter_bytes: int = MIN_EVENT_CAPACITY * 4
    push_credit_offset: int = 0
    forward_ready_initialized: bool = False
    backward_ready_initialized: bool = False
    capacity_floor: int = 0
    heap_manager: Any | None = field(default=None, repr=False)
    route_cache: Any | None = field(default=None, repr=False)
    route_header_cache: Any | None = field(default=None, repr=False)
    route_preparation_stream: Any | None = field(default=None, repr=False)
    route_cache_probe_after: int = field(default=0, repr=False)
    lock: Any = field(default_factory=threading.Lock, repr=False)
    graphs: Any = field(default_factory=weakref.WeakSet, repr=False)
    _empty_placeholders: dict[tuple[torch.dtype, Any], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False)

    def empty_placeholder(self, dtype: torch.dtype, device: Any) -> torch.Tensor:
        """Reuse an immutable zero-element placeholder per (dtype, device)."""
        key = (dtype, device)
        cached = self._empty_placeholders.get(key)
        if cached is None:
            with torch.inference_mode(False):
                cached = torch.empty(0, dtype=dtype, device=device)
            self._empty_placeholders[key] = cached
        return cached

    def packed_dispatch_scales(self, spec: MegaMoeSpec) -> torch.Tensor:
        """Return the symmetric packed scale plane after the token-major source regions."""
        base = self.source_buffer
        byte_offset = 2 * spec.local_num_tokens * spec.hidden_size * base.element_size()
        scale_bytes = spec.routed_slots * (spec.hidden_size // 32)
        return base.view(torch.uint8).view(-1).narrow(0, byte_offset, scale_bytes)

    def _allocation_specs(self, spec, dtype, capacity):
        """Reserve event storage for all placements sharing this workspace."""
        return _bound_workspace_allocations(spec, dtype, capacity, event_experts=self.event_experts)

    def replay_scales(self, spec: MegaMoeSpec) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack both scales behind token-major dY and MX X within the same symmetric allocation."""
        # One BF16 plane for dY, then X rows and natural scales.
        elements = spec.local_num_tokens * spec.hidden_size
        offset = 3 * elements + elements // 32
        size = spec.routed_slots * (spec.hidden_size // 32) if spec.ep_size > 1 else 0
        packed = self.source_buffer.view(torch.uint8).view(-1)
        return packed.narrow(0, offset, size), packed.narrow(0, offset + size, size)

    def probabilities(self, spec: MegaMoeSpec) -> ProbabilityWorkspace:
        """Rebind aliases when heap storage or a retained plan's stride changes."""
        buffer = self.probability_workspace
        if buffer is None:
            raise RuntimeError("MegaMoe probability_workspace is not initialized")
        stride = spec.ep_size * spec.plan_tokens * spec.top_k
        cached = self.probability_views
        if cached is None or cached.buffer is not buffer or cached.stride != stride:
            cached = ProbabilityWorkspace(buffer, stride)
            self.probability_views = cached
        return cached

    def describe_restart_allocations(
        self,
        spec: MegaMoeSpec,
        dtype: torch.dtype,
        receive_capacity: int,
    ) -> tuple[_lifecycle._AllocationReplacement, ...]:  # pylint: disable=protected-access
        """Project materialized symmetric fields into ordered restart replacements."""
        if self.completion_event is None:
            return ()
        targets = self._allocation_specs(spec, dtype, receive_capacity)
        replacement = _lifecycle._AllocationReplacement  # pylint: disable=protected-access
        return tuple(replacement(getattr(self, field_name), target) for field_name, target in targets)

    def validate_restart_allocations(
        self,
        spec: MegaMoeSpec,
        dtype: torch.dtype,
        current_capacity: int,
        replacements: tuple[_lifecycle._AllocationReplacement, ...],  # pylint: disable=protected-access
    ) -> bool:
        """Validate the read-only workspace state captured for restart preflight."""
        if self.in_use:
            raise RuntimeError("active workspace lease prevents heap growth")
        if self.closing:
            raise RuntimeError("closing workspace prevents heap growth")
        materialized = self.completion_event is not None
        if not materialized:
            if replacements:
                raise RuntimeError("lazy workspace must not describe restart Allocations")
            return False
        expected = self._allocation_specs(spec, dtype, current_capacity)
        if len(replacements) != len(expected):
            raise RuntimeError("materialized workspace has an incomplete restart Allocation mapping")
        for (field_name, current_spec), replacement in zip(expected, replacements):
            tensor = getattr(self, field_name)
            if replacement.current is not tensor or tensor is None:
                raise RuntimeError("workspace restart Allocation mapping changed during preflight")
            if tuple(tensor.shape) != current_spec.shape or tensor.dtype != current_spec.dtype:
                raise RuntimeError("workspace symmetric Allocation does not match its committed layout")
        return True

    def bind_restarted_allocations(
        self,
        spec: MegaMoeSpec,
        dtype: torch.dtype,
        device: Any,
        receive_capacity: int,
        tensors: tuple[torch.Tensor, ...],
    ) -> None:
        """Bind validated replacement Tensors without allocating or running collectives."""
        targets = self._allocation_specs(spec, dtype, receive_capacity)
        self.probability_views = None
        self.mx_receive_views = None
        self.source_buffer = None
        self.expert_buffer = None
        for tensor, (field_name, _) in zip(tensors, targets):
            setattr(self, field_name, tensor)
        self.shared_forward_scratch = None
        self.completion_stream = None
        self.dispatch_mode = spec.dispatch_mode
        self.dtype = dtype
        self.device = device
        self.expert_capacity = receive_capacity
        self.routed_slots = spec.routed_slots
        event_capacity = _workspace_event_capacity(
            self.event_experts or spec.num_experts, spec.ep_size,
            getattr(spec, "precision", "bf16"), getattr(spec, "shared_intermediate_size", None),
            dispatch_mode=spec.dispatch_mode, fuse_token_permute=getattr(spec, "fuse_token_permute", False),
            compute_split=getattr(spec, "compute_split", None),
            indexed_defaults=getattr(spec, "indexed_defaults", BASE_INDEXED),
        )
        self.event_counter_bytes = event_capacity * 4
        self.push_credit_offset = (
            event_workspace_bytes(spec.ep_size, self.event_counter_bytes // 4)
            if spec.dispatch_mode == "push" and getattr(spec, "compute_split", None) is not None else 0
        )
        self.forward_ready_initialized = spec.ep_size == 1
        self.backward_ready_initialized = spec.ep_size == 1

    def validate_restarted_allocations(
        self,
        spec: MegaMoeSpec,
        dtype: torch.dtype,
        receive_capacity: int,
        tensors: tuple[torch.Tensor, ...],
    ) -> None:
        """Validate a complete replacement slice without modifying workspace state."""
        targets = self._allocation_specs(spec, dtype, receive_capacity)
        if len(tensors) != len(targets):
            raise RuntimeError("SHMEM restart returned an unexpected Allocation count")
        for tensor, (_, target) in zip(tensors, targets):
            if tuple(tensor.shape) != target.shape or tensor.dtype != target.dtype:
                raise RuntimeError("SHMEM restart returned an unexpected Allocation specification")

    def reset_protocol(self) -> None:
        """Retire events and clear both directions before any peer can signal a new epoch."""
        self.route_cache = self.route_header_cache = self.route_preparation_stream = None
        self.planned_route_cache = None
        self.route_cache_probe_after = 0
        self.probability_views = self.mx_receive_views = self.shared_forward_scratch = None
        self.completion_stream = self.lease_stream = None
        self.used = False
        if self.completion_event is not None:
            self.completion_event = torch.npu.Event()
            self.forward_event_counters.zero_()
            self.backward_event_counters.zero_()
            self.forward_ready_initialized = self.backward_ready_initialized = True

    def track_graph(self, context: Any) -> None:
        """Retain a weak lease while this context can still run backward.

        Args:
            context: Autograd context that may still access workspace buffers.
        """
        self.graphs.add(context)

    def can_close(self) -> bool:
        """Check active calls and weak graph leases without unpacking saved tensors."""
        return not self.in_use and not self.graphs

    def release_graph(self, context: Any) -> None:
        """Retire this context's lease after successful non-retained backward.

        Args:
            context: Autograd context whose final backward completed.
        """
        self.graphs.discard(context)

    def ensure(self, spec: MegaMoeSpec, dtype: Any, device: Any) -> None:
        """Allocate the fixed configured route capacity once.

        Args:
            spec: First-forward-bound shape and capacity specification.
            dtype: Element dtype for symmetric data buffers.
            device: Device that owns local and symmetric buffers.
        """
        with self._access():
            self._ensure_buffers(spec, dtype, device)

    def _access(self) -> Any:
        """Exclude submissions during a root Runtime restart."""
        return self.heap_manager.access() if self.heap_manager is not None else nullcontext()

    def _ensure_buffers(self, spec: MegaMoeSpec, dtype: Any, device: Any) -> None:
        """Allocate this workspace at its current monotonic capacity."""
        if self.closing:
            raise RuntimeError("cannot allocate a closing MegaMoe workspace.")
        requested_capacity = max(spec.receive_capacity, self.capacity_floor)
        if self.completion_event is not None:
            compatible = (
                self.dispatch_mode == spec.dispatch_mode
                and self.dtype == dtype
                and self.device == device
                and self.routed_slots == spec.routed_slots
                and self.expert_capacity == requested_capacity
            )
            if not compatible:
                raise ValueError("MegaMoe workspace cannot change device, dtype, routed shape, or capacity.")
            return

        self._allocate_buffers(spec, dtype, device, requested_capacity)
        # A local count row is overwritten each call. EP1 has no signal lines to initialize.
        self.forward_ready_initialized = spec.ep_size == 1
        self.backward_ready_initialized = spec.ep_size == 1

    @torch.inference_mode(False)
    def _allocate_buffers(self, spec, dtype, device, requested_capacity):
        """Create mutable persistent buffers even after an inference-only first call."""
        allocations = self._allocation_specs(spec, dtype, requested_capacity)
        self.dispatch_mode = spec.dispatch_mode
        self.dtype = dtype
        self.device = device
        self.expert_capacity = requested_capacity
        self.routed_slots = spec.routed_slots
        event_capacity = _workspace_event_capacity(
            self.event_experts or spec.num_experts, spec.ep_size,
            getattr(spec, "precision", "bf16"), getattr(spec, "shared_intermediate_size", None),
            dispatch_mode=spec.dispatch_mode, fuse_token_permute=getattr(spec, "fuse_token_permute", False),
            compute_split=getattr(spec, "compute_split", None),
            indexed_defaults=getattr(spec, "indexed_defaults", BASE_INDEXED),
        )
        self.event_counter_bytes = event_capacity * 4
        self.push_credit_offset = (
            event_workspace_bytes(spec.ep_size, self.event_counter_bytes // 4)
            if spec.dispatch_mode == "push" and getattr(spec, "compute_split", None) is not None else 0
        )
        created = []
        try:
            for field_name, allocation in allocations:
                setattr(self, field_name, shmem.empty(
                    allocation.shape,
                    dtype=allocation.dtype,
                    alignment=allocation.alignment_bytes,
                ))
                created.append(field_name)
            self.completion_event = torch.npu.Event()
            self.gmm_workspace = torch.empty(
                (_GMM_WORKSPACE_BYTES,),
                dtype=torch.uint8,
                device=device,
            )
            # Only BF16 consumes global scratch for the pre-FC2 probability gradient.
            needs_scratch = spec.apply_probs_before_fc2 and spec.precision == "bf16"
            self.swiglu_grad_workspace = torch.empty(
                ((2 * spec.num_cube_cores * spec.swiglu_split * spec.intermediate_size * dtype.itemsize)
                 if needs_scratch else _SWIGLU_GRAD_WORKSPACE_BYTES,),
                dtype=torch.uint8,
                device=device,
            )
        except Exception:
            for field_name in created:
                shmem.free(getattr(self, field_name))
                setattr(self, field_name, None)
            self._free_local_tensors()
            self.completion_event = None
            raise

    def prepare_event_counters(self, *, forward: bool, counter_bytes: int | None = None) -> Any:
        """Give each graph its counter prefix ending at the same ready state."""
        if forward:
            field_name = "forward_event_counters"
            events = self.forward_event_counters
            ready_initialized = self.forward_ready_initialized
        else:
            field_name = "backward_event_counters"
            events = self.backward_event_counters
            ready_initialized = self.backward_ready_initialized
        if events is None:
            raise RuntimeError(f"MegaMoe workspace {field_name} is not initialized.")
        offset = 0 if counter_bytes is None else self.event_counter_bytes - counter_bytes
        if not 0 <= offset < self.event_counter_bytes:
            raise ValueError("MegaMoe event counters are outside the reserved workspace")
        events[offset:self.event_counter_bytes].zero_()
        view = events[offset:] if offset else events
        protocol_end = self.push_credit_offset or events.numel()
        if self.push_credit_offset:
            events[protocol_end:].zero_()
        if protocol_end == self.event_counter_bytes or ready_initialized:
            return view

        # Initialize the persistent generation before any peer can signal it.
        events[self.event_counter_bytes:protocol_end].zero_()
        shmem.host_barrier()
        if forward:
            self.forward_ready_initialized = True
        else:
            self.backward_ready_initialized = True
        return view

    def _wait_for_completion(self, stream: Any = None) -> None:
        """FIFO orders the producer stream; another stream still needs its event."""
        if self.used:
            if stream is None:
                stream = torch.npu.current_stream(self.device)
            if self.completion_stream is None or stream != self.completion_stream:
                stream.wait_event(self.completion_event)

    def wait_for_reuse(self, *, stream: Any = None) -> None:
        """Order count exchange after the previous workspace lease."""
        with self._access(), self.lock:
            self._wait_for_completion(stream)

    def claim(self, *, stream: Any = None) -> None:
        """Claim serial storage without re-waiting on its own stream."""
        _automatic.require_running()
        with self._access(), self.lock:
            if self.closing:
                raise RuntimeError("cannot claim a closing MegaMoe workspace.")
            if self.in_use:
                raise RuntimeError("MegaMoe execution resources do not support concurrent calls.")
            if stream is None and getattr(self.device, "type", None) == "npu":
                stream = torch.npu.current_stream(self.device)
            self._wait_for_completion(stream)
            self.lease_stream = stream
            self.in_use = True

    def release(self, *, stream: Any = None) -> None:
        """Always record completion, including for a future cross-stream consumer."""
        with self._access(), self.lock:
            if not self.in_use:
                raise RuntimeError("MegaMoe workspace was released without an active lease.")
            if stream is None:
                stream = torch.npu.current_stream(self.device)
            self.completion_event.record(stream)
            self.completion_stream = stream
            self.in_use = False
            self.lease_stream = None
            self.used = True

    def _free_symmetric_tensors(self) -> None:
        """Free each unique SHMEM allocation and invalidate its tensor view."""
        self.probability_views = None
        self.mx_receive_views = None
        fields = ("source_buffer", "expert_buffer", "input_replay_buffer", "routed_buffer", "forward_event_counters",
                  "backward_event_counters", "probability_workspace", "dispatch_indices")
        if self.closing:
            remaining = tuple(getattr(self, field) is not None for field in fields)
            agree_symmetric_teardown(self._root_group(), remaining, owner="MegaMoe workspace")
        for field_name in fields:
            tensor = getattr(self, field_name)
            if tensor is None:
                continue
            shmem.free(tensor)
            setattr(self, field_name, None)
        self.expert_capacity = 0
        self.routed_slots = 0
        self.forward_ready_initialized = False
        self.backward_ready_initialized = False

    def _free_local_tensors(self) -> None:
        """Release local-only workspaces after all queued kernels complete."""
        self.shared_forward_scratch = None
        self._empty_placeholders.clear()
        for field_name in ("gmm_workspace", "swiglu_grad_workspace"):
            tensor = getattr(self, field_name)
            if tensor is None:
                continue
            tensor.untyped_storage().resize_(0)
            setattr(self, field_name, None)

    def _root_group(self) -> Any:
        """Require an owning manager for collective teardown without a default-group fallback."""
        if self.heap_manager is None:
            raise RuntimeError("MegaMoe workspace collective teardown requires an owning HeapManager")
        return self.heap_manager.root_group

    def close(self) -> None:
        """Synchronize and release physical buffers on the owning HeapManager's Root."""
        with self._access(), self.lock:
            if self.in_use:
                raise RuntimeError("cannot close MegaMoe workspace during an active call.")
            if not self.can_close():
                raise RuntimeError("cannot close MegaMoe workspace while backward graphs still need its buffers.")
            empty = all(tensor is None for tensor in (
                self.source_buffer,
                self.expert_buffer,
                self.input_replay_buffer,
                self.routed_buffer,
                self.dispatch_indices,
                self.forward_event_counters,
                self.backward_event_counters,
                self.gmm_workspace,
                self.probability_workspace,
                self.swiglu_grad_workspace,
                self.completion_event,
            ))
            root_group = self._root_group()
            self.closing = True
            self.route_cache = None
            self.route_header_cache = None
            self.route_preparation_stream = None
            self.planned_route_cache = None
            self.route_cache_probe_after = 0
        # An empty rank must still participate when peers retain buffers after a failure.
        peers = _collective.exchange(
            empty, group=root_group, failure_prefix="MegaMoe workspace close failed while converging rank results",
        )
        if all(peers):
            self.closing = True
            return
        _collective.collective_call(
            lambda: None if empty else _synchronize_or_report(torch.npu, self.device),
            stage="MegaMoe workspace synchronization",
            group=root_group,
        )
        # Workspace teardown requires each collective barrier to complete before
        # the following free or local Tensor release.
        shmem.host_barrier()
        _collective.collective_call(
            self._free_symmetric_tensors,
            stage="MegaMoe symmetric workspace release",
            group=root_group,
        )
        shmem.host_barrier()
        _collective.collective_call(
            self._free_local_tensors,
            stage="MegaMoe local workspace release",
            group=root_group,
        )
        self.dtype = None
        self.device = None
        self.completion_event = None
        self.completion_stream = None
        self.used = False
        self.closing = True
