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
"""Byte-alias launch adapter for the native MXFP8 MegaMoE ABI."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING
from collections import OrderedDict
from collections.abc import Sequence
from functools import lru_cache

import torch

from hyper_multicore.runtime import device_ub_bytes, load_native as _load_native

from ...route import _upload_route_tensor
from ...spec import MegaMoeSpec
from .launch_contract import ROUTE_ABORT_VERSION, MxLaunchDescriptor, MxRowPlan, serialize_mx_launch_metadata

if TYPE_CHECKING:
    from ...workspace import MegaMoeWorkspace


_MXFP8_ABI_VERSION = 34


@lru_cache(maxsize=1)
def mxfp8_backend_version() -> int:
    """Read the ABI version exported by the installed MX backend."""
    _load_native()
    return torch.ops.hyper_multicore.mega_moe_mxfp8_abi_version()


def require_mxfp8_backend() -> None:
    """Reject a missing or incompatible MX backend before launch."""
    version = mxfp8_backend_version()
    if version == _MXFP8_ABI_VERSION:
        return
    raise RuntimeError(f'MXFP8 MegaMoE adapter ABI mismatch (expected {_MXFP8_ABI_VERSION}, found {version}). '
                       'Rebuild the local multicore component.')


_MX_CAPABILITIES = {
    "indexed_moonep": (
        "fused MoonEP indexed Push",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_indexed_moonep", None),
    ),
    "indexed_replica_dual_qp": (
        "dual-QP indexed HotReplica Push",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_indexed_replica_dual_qp", None),
    ),
    "replica_shared_qp": (
        "HotReplica with 2 or 4 UDMA QPs (rebuild the Ascend 950 wheel)",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_replica_shared_qp", None),
    ),
    "indexed_replica": (
        "indexed HotReplica Push",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_indexed_replica", None),
    ),
    "replica_shared": (
        "fused shared experts on the replica worker",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_replica_shared", None),
    ),
    "before_fc2": (
        "before-FC2 probability weighting",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_before_fc2", None),
    ),
    "replica_column_replay": (
        "column-only HotReplica replay",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_replica_column_replay", None),
    ),
    "row_quant_input": (
        "row-only input quantization",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_row_quant_input", None),
    ),
    "source_packet": (
        "packed source dispatch",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_source_packet", None),
    ),
    "packet_row_offsets": (
        "packed Dispatch row offsets",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_packet_row_offsets", None),
    ),
    "packet_empty_credits": (
        "packed Dispatch credit folding",
        lambda: getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_packet_empty_credits", None),
    ),
}


@lru_cache(maxsize=len(_MX_CAPABILITIES))
def _require_mxfp8_capability(name: str) -> None:
    """Probe only the selected wire extension and cache successful checks."""
    require_mxfp8_backend()
    description, probe = _MX_CAPABILITIES[name]
    capability = probe()
    if capability is None or not capability():
        raise RuntimeError(f"The loaded MXFP8 provider lacks {description}")
    if name == "indexed_replica" and not hasattr(torch.ops.hyper_multicore, "stage_mx_replica_"):
        raise RuntimeError("Indexed HotReplica requires the MX command staging operator")


def serialize_mxfp8_launch(buffers: Sequence[torch.Tensor], runtime: torch.Tensor,
                         events: torch.Tensor, spec: MegaMoeSpec, *, replica: bool = False) -> bytes:
    """Serialize exact current byte bounds without reading device tensor contents."""
    return serialize_mx_launch_metadata(
        [tensor.numel() * tensor.element_size() for tensor in buffers],
        rank=spec.rank_id, ep=spec.ep_size, experts=spec.num_experts, hidden=spec.hidden_size,
        local_tokens=spec.local_num_tokens, cube_count=spec.num_cube_cores,
        runtime_bytes=runtime.numel(), event_bytes=events.numel(),
        wave_buffer=len(buffers) - 2 if not replica and spec.compute_split is not None else 0, replica=replica,
    )


def _cache_launch_bounds(cache, key, tensor, stream):
    """Retain the producer event for consumers on other streams."""
    if cache is not None:
        ready = None
        if stream is not None:
            ready = torch.npu.Event()
            ready.record(stream)
        cache[key] = tensor, stream, ready
        while len(cache) > 8:
            cache.popitem(last=False)


def _reuse_launch_bounds(cache, key, cached, stream):
    """Wait for an upload on another stream before using the cached descriptor."""
    tensor, producer, ready = cached
    if stream is not None:
        if producer != stream:
            stream.wait_event(ready)
        tensor.record_stream(stream)
    cache.move_to_end(key)
    return tensor


def _dispatch_modes(spec, direction, indexed_dispatch):
    transport_dtype = spec.forward_dispatch_dtype if direction == 'forward' else spec.backward_dispatch_dtype
    quantize_source = indexed_dispatch and transport_dtype == "mxfp8"
    quantize_shared = direction == 'forward' and spec.shared_single_axis
    indexed_push = indexed_dispatch and spec.dispatch_mode == 'push'
    return quantize_source, quantize_shared, indexed_push


def _launch_geometry(buffers, spec, runtime, events, replica):
    sizes = tuple(tensor.numel() * tensor.element_size() for tensor in buffers)
    geometry = (spec.rank_id, spec.ep_size, spec.num_experts, spec.hidden_size,
                spec.local_num_tokens, spec.num_cube_cores, runtime.numel(), events.numel(),
                len(buffers) - 2 if not replica and spec.compute_split is not None else 0)
    return sizes, geometry


def prepare_mxfp8_launch(buffers: Sequence[torch.Tensor], runtime: torch.Tensor,
                         events: torch.Tensor, spec: MegaMoeSpec, *,
                         cache: OrderedDict | None = None, direction: str = 'forward',
                         indexed_dispatch: bool = False, unpermute_event: int = 0,
                         source_quant_event: int = 0, row_plan: MxRowPlan = MxRowPlan(),
                         route_mask: int = 0, route_receive_bound: int = 0, reduction_span: int = 0,
                         stream: Any = None,
                         replica: bool = False, replica_operands: int = 0) -> torch.Tensor:
    """Reuse exact immutable bounds while retaining cross-stream upload ordering."""
    # Bounds describe storage sizes, never a previous invocation's addresses.
    sizes, geometry = _launch_geometry(buffers, spec, runtime, events, replica)
    unpermute_top_k = spec.top_k if unpermute_event else 0
    quantize_source, quantize_shared, indexed_push = _dispatch_modes(spec, direction, indexed_dispatch)
    # Match the layout encoded in the descriptor, even when the physical expert count is unchanged.
    replica_operands = spec.indexed_home_experts or replica_operands
    key = (runtime.device, sizes, geometry, direction, route_mask, route_receive_bound, indexed_dispatch,
           unpermute_event, unpermute_top_k, quantize_source, quantize_shared, source_quant_event,
           indexed_push, row_plan, reduction_span, replica, replica_operands)
    cached = None if cache is None else cache.get(key)
    if stream is None and runtime.device.type == 'npu':
        stream = torch.npu.current_stream(runtime.device)
    if cached is not None:
        return _reuse_launch_bounds(cache, key, cached, stream)
    need_quant_ub = quantize_source or quantize_shared or row_plan.replay_slot
    quant_ub_bytes = device_ub_bytes(runtime.device.index) if need_quant_ub else 0
    metadata = serialize_mx_launch_metadata(
        sizes, rank=geometry[0], ep=geometry[1], experts=geometry[2], hidden=geometry[3],
        local_tokens=geometry[4], cube_count=geometry[5], runtime_bytes=geometry[6], event_bytes=geometry[7],
        wave_buffer=geometry[8], direction=direction, indexed_dispatch=indexed_dispatch,
        unpermute_event=unpermute_event, unpermute_top_k=unpermute_top_k,
        unpermute_ub_bytes=device_ub_bytes(runtime.device.index) if unpermute_event or reduction_span else 0,
        reduction_span=reduction_span,
        source_quant_ub_bytes=quant_ub_bytes if quantize_source else 0,
        shared_quant_ub_bytes=quant_ub_bytes, row_plan=row_plan, route_mask=route_mask,
        route_receive_bound=route_receive_bound,
        source_quant_event=source_quant_event, indexed_push=indexed_push, replica=replica,
        replica_operands=replica_operands)
    host = torch.frombuffer(bytearray(metadata), dtype=torch.uint8)
    tensor = _upload_route_tensor(host, runtime.device) if replica else host.to(device=runtime.device)
    _cache_launch_bounds(cache, key, tensor, stream)
    return tensor


def launch_mxfp8_experts(buffers: Sequence[torch.Tensor], runtime: torch.Tensor,
                           events: torch.Tensor, diagnostic: torch.Tensor, launch: torch.Tensor,
                           *, direction: str = 'forward') -> None:
    """Run the native fused MoE with alias-preserving physical arguments."""
    require_mxfp8_backend()
    if direction not in ('forward', 'backward'):
        raise ValueError('MX native direction must be forward or backward')
    primary = (torch.ops.hyper_multicore.mega_moe_mxfp8_grad if direction == 'backward'
               else torch.ops.hyper_multicore.mega_moe_mxfp8)
    primary(buffers, runtime, events, diagnostic, launch)


def abort_fused_route(spec: MegaMoeSpec, workspace: "MegaMoeWorkspace", device: torch.device) -> None:
    """Publish a failed header to this generation even when no expert graph can be built."""
    workspace.claim()
    try:
        events = workspace.prepare_event_counters(forward=True)
        rejected = torch.ones(4 * (spec.num_experts + 3), dtype=torch.uint8, device=device)
        # Without a graph the abort descriptor carries the counter prefix length in route_event.
        record = MxLaunchDescriptor(rank=spec.rank_id, ep=spec.ep_size, experts=spec.num_experts,
                                    version=ROUTE_ABORT_VERSION, event_bytes=events.numel(),
                                    runtime_bytes=rejected.numel(), route_event=workspace.event_counter_bytes // 4)
        descriptor = torch.frombuffer(bytearray(bytes(record)), dtype=torch.uint8).to(device=device)
        launch_mxfp8_experts([rejected], rejected, events, events, descriptor)
        torch.npu.current_stream(device).synchronize()
    finally:
        workspace.release(stream=workspace.lease_stream)
