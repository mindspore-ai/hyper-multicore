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

from dataclasses import dataclass
from typing import Any

import torch

from hyper_multicore._loader import load_torch_npu
from ..formats import operands
from ..indexed.launch import _require_mxfp8_capability
from ..route import RouteMetadata, _permute_topk_input, _upload_route_tensor
from ..spec import MegaMoeSpec
from ..transport import uses_mte_indexing
from .pool import acquire_bank
from .device_route import DevicePlacement, _SOURCE_FP8_PACKET_MASK
from .mx_gradient import MXGradientPool
from .mx_prefetch import MXDeviceWeightPrefetch
from .placement import _LoweredPlacement
from .planner.hot_replica import replica_slot_budget


_MOONEP_POLICY = 2  # hyper_multicore::moe_route::kMoonEP


def _packed_rows(spec: MegaMoeSpec) -> bool:
    """Only the packed MXFP8 worker understands scale bytes and home bands."""
    return operands(spec).uses_scales and not spec.fuse_token_permute


def use_home_prefix(spec: MegaMoeSpec) -> bool:
    """Source-local exchange requires full Dispatch messages and a paired FIFO."""
    return (_packed_rows(spec) and spec.dispatch_mode == "push" and spec.transport_engine == "udma"
            and spec.dispatch_split >= spec.local_num_tokens
            and not spec.ready_depth and spec.local_experts > 1
            and spec.schedule_policy in ("auto", "two_expert_pipeline"))


def _source_packet_mask(spec: MegaMoeSpec, mask: int) -> int:
    """Agree on the physical dispatch format through the count wire."""
    if _packed_rows(spec) and spec.dispatch_mode == "push" and not mask & 1:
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
    ordered_reduction: bool = False
    planner_inputs: tuple = ()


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


class MXPlacementResources(DevicePlacement):
    """Select MXFP8 routes and own their lazy prefetch and FP32 return banks."""

    @staticmethod
    def _gradient_pool(parent, tensor, requested):
        spec = parent.spec
        manager = parent.heap_manager
        return MXGradientPool(
            tensor, spec.ep_group, spec.local_experts, spec.intermediate_size,
            spec.num_cube_cores, spec.expert_weight_layout, root=manager, access=manager.access,
            guest_slots=replica_slot_budget(spec.local_experts, requested), bf16=not operands(spec).uses_scales,
            mapped=uses_mte_indexing(spec),
        )

    @classmethod
    def initial_bank_bytes(cls, parent: Any, tensor: torch.Tensor, specification: dict[str, Any]) -> int:
        """Size the mandatory first bank without allocating or binding it."""
        return cls._gradient_pool(parent, tensor, specification["replica_slots_per_rank"]).allocation_bytes

    @staticmethod
    def _packet_width(spec):
        # Preserve the exact MX address ceiling, including indexed MXFP8.
        return _source_packet_width(spec.hidden_size) if operands(spec).uses_scales else spec.hidden_size

    _packet_mask = staticmethod(_source_packet_mask)
    _permute_input = staticmethod(_permute_bounded_input)
    _home_prefix = staticmethod(use_home_prefix)

    def bind_device(self, placement: _LoweredPlacement, bands: bool, moon: bool) -> MXBindings:
        """Retain the FP32 return bank and the planner's reduction order."""
        self.statistics["placements"] += 1
        return MXBindings(placement, self.pool.prefetch, self.pool, bands, ordered_reduction=moon)

    def _ensure_pool(self, hidden, plan_tokens, cap):
        """Keep the guest capacity and packet layout in the storage compatibility key."""
        if self.pool is None:
            spec, slots = self.parent.spec, self.replica_slots_per_rank
            self.pool = acquire_bank(
                hidden, self, tokens=plan_tokens, received=cap,
                create=lambda: self._gradient_pool(self.parent, hidden, slots),
                key_tail=(MXGradientPool, spec.expert_weight_layout, spec.transport_engine, slots, spec.precision),
                signature_tail=(slots, int(not operands(spec).uses_scales)),
            )

    _fused_topology: tuple[torch.Tensor, ...] | None = None

    def close(self) -> None:
        """Retire fused topology independently of the standalone planner's metadata."""
        super().close()
        self._fused_topology = None

    def bind_fused_route(self, hidden: torch.Tensor, metadata: RouteMetadata, tokens: int, capacity: int) -> MXBindings:
        """Bind the logical topology and a private physical wire, retained through backward."""
        spec = self.route_spec
        peers, slots = spec.ep_size, self.replica_slots_per_rank
        self._ensure_pool(hidden, tokens, capacity)
        if self._fused_topology is None:
            edges = self.mte_edges or ((1,) * peers,) * peers
            nodes = (*self.nodes, self.receive_percent)
            if spec.indexed_moonep:
                nodes += (_MOONEP_POLICY,)
            self._fused_topology = tuple(_upload_route_tensor(torch.tensor(t, dtype=torch.int32), hidden.device)
                                       for t in (nodes, edges))
        inputs, counts, copies = _fused_stores(hidden, spec.num_experts, peers, slots)
        placement = _LoweredPlacement(counts, copies, slots, capacity, metadata)
        self.statistics["invocations"] += 1
        self.statistics["placements"] += 1
        return MXBindings(placement, self.pool.prefetch, self.pool, planner_inputs=(*self._fused_topology, inputs))
