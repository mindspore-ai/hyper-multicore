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
"""Bind aligned Ascend950 routes to the shared MegaMoe MXFP8 executor."""

from dataclasses import dataclass, replace
import os

import torch

from hyper_multicore._loader import load_torch_npu
from hyper_multicore.torch import ops as multicore_ops
from ..backends.mxfp8.launch import _require_mxfp8_capability
from ..workspace import indexed_route_words
from ..route import (
    PreparedTopKRoute, RouteMetadata, _INVALID_ROUTE_INPUT_MASK, _can_fuse_count, _upload_route_tensor,
    _dynamic_route_payload, _dynamic_summary, _permute_and_count, _permute_dynamic_pull,
    _permute_topk_input, _start_dynamic_gather, _unpack_route_offsets, _route_inputs,
)
from ..spec import MegaMoeSpec
from .bf16.resources import _get_mega_bank, _release_mega_bank
from .mx_fixed_route import HOME_PREFIX, MXDeviceReplicaRoute, use_home_prefix
from .mx_gradient import MXGradientPool
from .mx_prefetch import MXDeviceWeightPrefetch
from .placement import _LoweredPlacement
from .planner.hot_replica import HotReplicaPlanner, replica_slot_budget
from .planner.moonep import MoonEPPlanner


_SOURCE_FP8_PACKET_MASK = 1 << 8
_SHARED_GRAD_MASK = 3 << 12
_MOONEP_POLICY = 2  # hyper_multicore::moe_route::kMoonEP


def _exact_geometry(planner, gathered, outputs, spec, bands):
    """Use actual source and destination peaks. Rerender split transfers without a home prefix."""
    summary = _dynamic_summary(outputs[0], spec)
    if bands and summary.plan_tokens > spec.dispatch_split:
        # All ranks have the same summary. Removing the prefix can change the physical cuts.
        bands = False
        gathered[:, 2].bitwise_and_(~HOME_PREFIX)
        outputs = planner.prepare(gathered, spec.rank_id, spec.hidden_size, bands)
        summary = _dynamic_summary(outputs[0], spec)
    return outputs, bands, summary


def _planning_limits(spec: MegaMoeSpec) -> MegaMoeSpec:
    """For exact routes only the wire has a ceiling. Do not reserve a workspace of this size."""
    if spec.route_mode != "exact":
        return spec
    maximum = 2**31 - 1
    width = max(_source_packet_width(spec.hidden_size), spec.top_k * spec.ep_size)
    return replace(spec, max_local_num_tokens=maximum // width,
                   max_receive_rows=maximum // spec.hidden_size)


def _source_packet_mask(spec: MegaMoeSpec, mask: int) -> int:
    """Agree on the physical dispatch format through the count wire."""
    if spec.dispatch_mode == "push" and not mask & 1:
        width = _source_packet_width(spec.hidden_size)
        if width <= 128 * 1024 and width * spec.max_local_num_tokens <= 2**31 - 1:
            return mask | _SOURCE_FP8_PACKET_MASK
    return mask


def _source_packet_width(hidden_size: int) -> int:
    """Return the byte stride of an FP8 row, its E8M0 scales and padding."""
    return (hidden_size + hidden_size // 32 + 31) // 32 * 32


def _bounded_permutation_input(hidden: torch.Tensor, mask: int) -> torch.Tensor:
    """Quantize each original token once and append its aligned E8M0 bytes."""
    if not mask & _SOURCE_FP8_PACKET_MASK:
        return hidden
    _require_mxfp8_capability("source_packet")
    tokens, width = hidden.shape
    scales_width = width // 32
    packet_width = _source_packet_width(width)
    padding = packet_width - width - scales_width
    if tokens == 0:
        return hidden.new_empty((0, packet_width), dtype=torch.int8)
    data, scales = load_torch_npu().npu_dynamic_mx_quant(
        hidden.contiguous(), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, scale_alg=1,
    )
    parts = (data.view(torch.int8), scales.view(torch.int8).reshape(tokens, scales_width))
    if padding:
        parts += (hidden.new_zeros((tokens, padding), dtype=torch.int8),)
    return torch.cat(parts, dim=1)


def _permute_bounded_input(hidden, ids, spec, mask):
    """Use the native 16-bit copy path for eligible aligned data-and-scale packets."""
    source = _bounded_permutation_input(hidden, mask)
    if (mask & _SOURCE_FP8_PACKET_MASK and spec.top_k == 8 and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous() and 0 < hidden.shape[1] <= 5120 and not hidden.shape[1] % 64
            and ids.numel() * hidden.shape[1] < 1 << 32):
        rows, inverse = _permute_topk_input(source.view(torch.bfloat16), ids)
        return rows.view(torch.int8), inverse
    return _permute_topk_input(source, ids)


@dataclass(frozen=True)
class MXBindings:
    """Bind the invocation's exact quotas to serial weight and FP32 return storage."""

    placement: _LoweredPlacement
    prefetch: MXDeviceWeightPrefetch
    gradients: MXGradientPool
    banded: bool = False
    strict_top8: bool = False
    planner_inputs: tuple = ()
    pack_mask: int = 0


def _fused_stores(hidden, experts, peers, slots):
    """Match IndexedReplicaRoute. Prefixes turn into physical counts before Dispatch."""
    def _line(n):
        return (n + 15) // 16 * 16

    columns = experts + peers * slots
    pitch = _line(columns + 3)
    prefix = 3 * _line(peers * slots) + 2 * _line(peers) + _line(experts)
    words = prefix + peers * (pitch + _line(columns))
    storage = hidden.new_empty(words, dtype=torch.int32)
    copies = storage.as_strided((peers, slots), (slots, 1))
    counts = storage.as_strided((peers, columns), (pitch, 1), prefix + 3)
    return storage, counts, copies


def _indexed_records(ids, probabilities, spec, planner, wire):
    """Sort only logical IDs. Wave destinations come from the verified physical counts."""
    columns = wire.shape[1] - 3 if spec.compute_split else 0
    start, words = indexed_route_words(ids.numel(), spec.ep_size, wave_experts=columns)
    storage = ids.new_empty(words, dtype=torch.int32)
    mapping = torch.empty_like(ids, dtype=torch.int32)
    # The planner has already validated the full participation mask, including
    # its separate shared-gradient bits. B0 only needs the physical counts here.
    payload = wire.clone(memory_format=torch.contiguous_format)
    payload[:, 2].zero_()
    views = multicore_ops.bounded_indexed_route(
        payload, spec.rank_id, planner.native_inputs[2], spec.hidden_size,
        spec.max_receive_rows, ids.numel() // spec.top_k, spec.top_k, ids.contiguous(),
        probabilities.float().contiguous(), mapping, storage, 2 * spec.num_cube_cores, pull=False,
        scratch_bytes=0, wave_compute_rows=spec.compute_split or 0, source_token_bound=spec.max_local_num_tokens,
        expert_order=bool(spec.reduction_cores) and not spec.indexed_moonep)
    end = words if columns else start + ids.numel() * 2
    if spec.indexed_moonep:
        return mapping, storage[start:end], mapping
    return mapping, storage[start:end], views[-1] if spec.reduction_cores else None


class MXPlacementResources:
    """Select MXFP8 routes and own their lazy prefetch and FP32 return banks."""

    @staticmethod
    def initial_bank_bytes(parent, tensor, requested):
        """Size the mandatory first bank without allocating or binding it."""
        spec = parent.spec
        manager = parent.heap_manager
        pool = MXGradientPool(
            tensor, spec.ep_group, spec.local_experts, spec.intermediate_size,
            spec.num_cube_cores, spec.expert_weight_layout, root=manager, access=manager.access,
            guest_slots=replica_slot_budget(spec.local_experts, requested),
        )
        return pool.allocation_bytes

    def __init__(self, parent, *, replica_slots_per_rank, dedicated_bank, receive_percent,
                 rank_nodes, mte_edges):
        self.parent = parent
        self.route_spec = _planning_limits(parent.spec)
        self.pool = None
        self.dedicated_bank = dedicated_bank
        self.replica_slots_per_rank = replica_slots_per_rank
        self.receive_percent = receive_percent
        self.nodes = rank_nodes
        self.mte_edges = mte_edges
        # Env-gatable EP32 K64 source quota (2=single-borrower K64, 0=interval cuts)
        # and local 6-row UB batched push (3=fwd+bwd, 2=bwd, 1=fwd, 0=disabled).
        self.indexed_policy = int(os.environ.get("HYPER_MULTICORE_MX_INDEXED_POLICY", "2"))
        self.indexed_burst = int(os.environ.get("HYPER_MULTICORE_MX_LOCAL_BURST", "3"))
        self.indexed_tight_fill = int(os.environ.get("HYPER_MULTICORE_MX_PLANNER_TIGHT_FILL", "2"))
        raw_sort = os.environ.get("HYPER_MULTICORE_MX_SORT_FWD_DISPATCH", "1").strip().lower()
        if raw_sort in ("1", "true", "yes", "on"):
            self.sort_fwd_dispatch = True
        elif raw_sort in ("0", "false", "no", "off"):
            self.sort_fwd_dispatch = False
        else:
            raise ValueError(f"HYPER_MULTICORE_MX_SORT_FWD_DISPATCH must be 0/1; got {raw_sort!r}")
        raw_cmb = os.environ.get("HYPER_MULTICORE_MX_SORT_FWD_COMBINE", "1").strip().lower()
        if raw_cmb in ("1", "true", "yes", "on"):
            self.sort_fwd_combine = True
        elif raw_cmb in ("0", "false", "no", "off"):
            self.sort_fwd_combine = False
        else:
            raise ValueError(f"HYPER_MULTICORE_MX_SORT_FWD_COMBINE must be 0/1; got {raw_cmb!r}")
        raw_cube = os.environ.get("HYPER_MULTICORE_MX_SORT_FWD_CUBE", "1").strip().lower()
        if raw_cube in ("1", "true", "yes", "on"):
            self.sort_fwd_cube = True
        elif raw_cube in ("0", "false", "no", "off"):
            self.sort_fwd_cube = False
        else:
            raise ValueError(f"HYPER_MULTICORE_MX_SORT_FWD_CUBE must be 0/1; got {raw_cube!r}")
        if self.indexed_policy not in (0, 1, 2):
            raise ValueError(f"HYPER_MULTICORE_MX_INDEXED_POLICY must be 0, 1 or 2; got {self.indexed_policy}")
        if self.indexed_burst not in (0, 1, 2, 3):
            raise ValueError(f"HYPER_MULTICORE_MX_LOCAL_BURST must be 0, 1, 2 or 3; got {self.indexed_burst}")
        if self.indexed_tight_fill not in (0, 1, 2, 3):
            raise ValueError(
                f"HYPER_MULTICORE_MX_PLANNER_TIGHT_FILL must be 0, 1, 2 or 3; got {self.indexed_tight_fill}")
        self._device_route = None
        self.statistics = {"invocations": 0, "placements": 0}

    def _ensure_pool(self, hidden, plan_tokens, cap):
        """Reserve the symmetric guest bank once under the heap lock."""
        if self.pool is None:
            with self.parent.heap_manager.access():
                if self.pool is None:
                    self.pool = _get_mega_bank(hidden, self, tokens=plan_tokens, received=cap,
                                               mx_guest_slots=self.replica_slots_per_rank)

    def bind_fused_route(self, hidden: torch.Tensor, metadata: RouteMetadata, tokens: int, capacity: int) -> MXBindings:
        """Bind the logical topology and a private physical wire, retained through backward."""
        spec = self.route_spec
        peers, slots = spec.ep_size, self.replica_slots_per_rank
        self._ensure_pool(hidden, tokens, capacity)
        if self._device_route is None:
            edges = self.mte_edges or ((1,) * peers,) * peers
            nodes = (*self.nodes, self.receive_percent)
            if spec.indexed_moonep:
                nodes += (_MOONEP_POLICY,)
            self._device_route = tuple(_upload_route_tensor(torch.tensor(t, dtype=torch.int32), hidden.device)
                                       for t in (nodes, edges))
        inputs, counts, copies = _fused_stores(hidden, spec.num_experts, peers, slots)
        placement = _LoweredPlacement(None, counts, copies, slots, capacity, capacity, slots, None, None, metadata)
        self.statistics["invocations"] += 1
        self.statistics["placements"] += 1
        pack = 0
        if self.indexed_burst and not spec.indexed_moonep and peers == 32 and spec.num_experts == 256:
            parent = self.parent.spec
            if (parent.hidden_size == 3584 and parent.dispatch_mode == "push" and parent.top_k == 8
                    and parent.compute_split is None
                    and parent.forward_dispatch_dtype == "mxfp8" and tokens <= 8192):
                pack = self.indexed_burst << 23
        return MXBindings(placement, self.pool.prefetch, self.pool, planner_inputs=(*self._device_route, inputs),
                          pack_mask=pack)

    def _gather_route(self, hidden, ids, flat_ids, supplied_counts, mask, stream):
        """Overlap the logical count exchange with the non-indexed Push permutation."""
        spec, workspace = self.route_spec, self.parent.workspace
        indexed = spec.fuse_token_permute
        valid = hidden.shape[0] <= spec.max_local_num_tokens and not mask & _INVALID_ROUTE_INPUT_MASK
        permuted = None
        if (valid and not indexed and not mask & _SOURCE_FP8_PACKET_MASK
                and _can_fuse_count(hidden, spec, supplied_counts)):
            permuted, supplied_counts = _permute_and_count(hidden, ids, spec)
        counts, payload, invalid = _dynamic_route_payload(
            hidden, flat_ids, spec, supplied_counts, mask, workspace, stream=stream,
        )
        workspace.wait_for_reuse(stream=stream)
        gathered, work = _start_dynamic_gather(payload, spec)
        try:
            # A logical source needs only local IDs, so its permutation can overlap the gather.
            if not indexed and spec.dispatch_mode == "push" and not invalid and permuted is None:
                permuted = _permute_bounded_input(hidden, ids, spec, mask)
        finally:
            if work is not None:
                work.wait()
        return counts, gathered, invalid, permuted

    def prepare_route(self, hidden, ids, probs, supplied_counts, mask, prepare_workspace, policy=None):
        """Gather logical counts once and materialize only the route selected for this invocation."""
        parent = self.parent
        spec, workspace = self.route_spec, parent.workspace
        flat_ids, mask = _route_inputs(hidden, ids, probs, spec, supplied_counts, mask)
        stream = torch.npu.current_stream(hidden.device)
        moon = isinstance(policy, MoonEPPlanner)
        indexed = spec.fuse_token_permute
        bands = not indexed and not moon and use_home_prefix(spec)
        # The common wire uses bits 12/13 for the shared roots. Replica bit 12 already
        # selects the home prefix, so preserve the two independent votes in bits 19/20.
        mask = (mask & ~_SHARED_GRAD_MASK) | ((mask & _SHARED_GRAD_MASK) << 7)
        if not indexed:
            mask = _source_packet_mask(spec, mask) | (HOME_PREFIX if bands else 0)
        if self._device_route is None:
            self._device_route = MXDeviceReplicaRoute(
                spec, self.nodes, hidden.device, mte_edges=self.mte_edges,
                receive_percent=self.receive_percent, slots=self.replica_slots_per_rank, moon=moon,
                preserve_token_order=isinstance(policy, HotReplicaPlanner) and policy.preserve_token_order,
            )
        planner = self._device_route
        tokens = hidden.shape[0]
        counts, gathered, invalid, permuted = self._gather_route(
            hidden, ids, flat_ids, supplied_counts, mask, stream)
        active_spec = parent.route_spec(spec.ep_size * planner.width)
        outputs = planner.prepare(gathered, spec.rank_id, spec.hidden_size, bands)
        if invalid:
            stream.synchronize()
            raise RuntimeError("Input exceeds device route limits or has invalid MegaMoe route participation")
        plan_tokens, cap = spec.local_num_tokens, spec.max_receive_rows
        capacity = active_spec.receive_capacity
        if spec.route_mode == "exact":
            outputs, bands, summary = _exact_geometry(planner, gathered, outputs, active_spec, bands)
            plan_tokens, cap, capacity = summary.plan_tokens, summary.maximum, summary.capacity
        virtual_wire, copies, offsets, sizes = outputs
        self._ensure_pool(hidden, plan_tokens, cap)
        prepare_workspace(plan_tokens, cap)
        if spec.dispatch_mode == "pull":
            permuted = _permute_dynamic_pull(hidden, ids, spec, workspace)
        metadata = _unpack_route_offsets(
            offsets, sizes, active_spec, capacity, guest_bands=bands, home_prefix=bands)
        metadata = metadata.with_active_experts(False, tokens, plan_tokens)
        slots = copies.shape[1]
        placement = _LoweredPlacement(None, virtual_wire[:, 3:], copies, slots, cap, capacity, slots,
                                      copies_by_rank=None, owner_rows=None, route_metadata=metadata)
        records = order = None
        if indexed:
            routed = None
            mapping, records, order = _indexed_records(flat_ids, probs, spec, planner, virtual_wire)
        else:
            routed, mapping = permuted
        self.statistics["invocations"] += 1
        self.statistics["placements"] += 1
        start = 3 + spec.rank_id * planner.width
        # Prefix records add a transport band. Logical counts retain one column per expert.
        return PreparedTopKRoute(
            routed, mapping, counts, metadata,
            _band_counts=virtual_wire[:, start:start + planner.width] if bands else None,
            maximum_received_slots=cap, indexed_dispatch=indexed, dispatch_records=records,
            caller_stream=stream if indexed else None, reduction_mapping=order,
            weight_binding=MXBindings(placement, self.pool.prefetch, self.pool, bands, strict_top8=moon),
        )

    def can_close(self):
        """Check whether saved graphs still reference the FP32 return bank."""
        return self.pool is None or self.pool.can_close()

    def close(self):
        """Release the bank and cached route metadata."""
        _release_mega_bank(self)
