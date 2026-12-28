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

from collections import OrderedDict
from collections.abc import Sequence
from functools import lru_cache
from operator import attrgetter
from typing import TYPE_CHECKING

import torch

from hyper_multicore._device import device_ub_bytes
from hyper_multicore.shmem._runtime import _report_exception, _synchronize_or_report
from hyper_multicore.torch.ops import _load_native

from ...route import _upload_route_tensor
from ...spec import MegaMoeSpec
from .launch_contract import ROUTE_ABORT_VERSION, MxLaunchDescriptor, MxRowPlan, serialize_mx_launch_metadata

if TYPE_CHECKING:
    from ...workspace import MegaMoeWorkspace

_MXFP8_ABI_VERSION = 36
_TENSOR_NBYTES = attrgetter("nbytes")


@lru_cache(maxsize=1)
def mxfp8_backend_version() -> int:
    """Return the launch descriptor ABI exposed by the loaded provider."""
    _load_native()
    return torch.ops.hyper_multicore.mega_moe_mxfp8_abi_version()


def require_mxfp8_backend() -> None:
    """Reject incompatible descriptors before submitting a kernel."""
    version = mxfp8_backend_version()
    if version == _MXFP8_ABI_VERSION:
        return
    raise RuntimeError(f'MXFP8 MegaMoE adapter ABI mismatch (expected {_MXFP8_ABI_VERSION}, found {version}). '
                       'Rebuild the local multicore component.')


_MX_CAPABILITIES = {
    "indexed_moonep": "fused MoonEP indexed Push",
    "indexed_split_push": "indexed Push on two independent UDMA queue pairs",
    "indexed_replica_dual_qp": "dual-QP indexed HotReplica Push",
    "replica_shared_qp": "HotReplica with 2 or 4 UDMA QPs (rebuild the Ascend 950 wheel)",
    "indexed_replica": "indexed HotReplica Push",
    "indexed_replica_bf16": "indexed HotReplica Push with BF16 forward Dispatch",
    "replica_shared": "fused shared experts on the replica worker",
    "before_fc2": "before-FC2 probability weighting",
    "replica_column_replay": "column-only HotReplica replay",
    "row_quant_input": "row-only input quantization",
    "source_packet": "packed source dispatch",
    "packet_row_offsets": "packed Dispatch row offsets",
    "packet_empty_credits": "packed Dispatch credit folding",
}


@lru_cache(maxsize=len(_MX_CAPABILITIES))
def _require_mxfp8_capability(name: str) -> None:
    """Probe only the selected wire extension and cache successful checks."""
    require_mxfp8_backend()
    capability = getattr(torch.ops.hyper_multicore, f"mega_moe_mxfp8_{name}", None)
    if capability is None or not capability():
        raise RuntimeError(f"The loaded MXFP8 provider lacks {_MX_CAPABILITIES[name]}")
    if name == "indexed_replica" and not hasattr(torch.ops.hyper_multicore, "stage_mx_replica_"):
        raise RuntimeError("Indexed HotReplica requires the MX command staging operator")


def _wave_buffer(buffers, spec, replica):
    """Split compute stores its wave buffer immediately before the last operand."""
    return len(buffers) - 2 if not replica and spec.compute_split is not None else 0


def serialize_mxfp8_launch(buffers: Sequence[torch.Tensor], runtime: torch.Tensor,
                         events: torch.Tensor, spec: MegaMoeSpec, *, replica: bool = False) -> bytes:
    """Serialize exact current byte bounds without reading device tensor contents."""
    return serialize_mx_launch_metadata(
        [tensor.numel() * tensor.element_size() for tensor in buffers],
        rank=spec.rank_id, ep=spec.ep_size, experts=spec.num_experts, hidden=spec.hidden_size,
        local_tokens=spec.local_num_tokens, cube_count=spec.num_cube_cores,
        runtime_bytes=runtime.numel(), event_bytes=events.numel(),
        wave_buffer=_wave_buffer(buffers, spec, replica), replica=replica,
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


def _launch_ub_bytes(device, quantize_source, quantize_shared, row_plan, unpermute_event, reduction_span):
    """Read device capacity once for the active quantization and unpermute stages."""
    quantize = quantize_source or quantize_shared or row_plan.replay_slot
    unpermute = unpermute_event or reduction_span
    capacity = device_ub_bytes(device.index) if quantize or unpermute else 0
    return capacity if quantize else 0, capacity if unpermute else 0


def prepare_mxfp8_launch(buffers: Sequence[torch.Tensor], runtime: torch.Tensor,
                         events: torch.Tensor, spec: MegaMoeSpec, *,
                         cache: OrderedDict | None = None, direction: str = 'forward',
                         indexed_dispatch: bool = False, unpermute_event: int = 0,
                         source_quant_event: int = 0, row_plan: MxRowPlan = MxRowPlan(),
                         route_mask: int = 0, route_receive_bound: int = 0, reduction_span: int = 0,
                         stream: torch.Stream | None = None,
                         replica: bool = False, replica_operands: int = 0,
                         shared_output_fuse: int = 0) -> torch.Tensor:
    """Reuse exact immutable bounds while retaining cross-stream upload ordering."""
    # Bounds describe storage sizes, never a previous invocation's addresses.
    sizes = tuple(map(_TENSOR_NBYTES, buffers))
    geometry = (spec.rank_id, spec.ep_size, spec.num_experts, spec.hidden_size,
                spec.local_num_tokens, spec.num_cube_cores, runtime.numel(), events.numel(),
                _wave_buffer(buffers, spec, replica))
    unpermute_top_k = spec.top_k if unpermute_event else 0
    transport_dtype = spec.forward_dispatch_dtype if direction == 'forward' else spec.backward_dispatch_dtype
    quantize_source = indexed_dispatch and transport_dtype == "mxfp8"
    quantize_shared = direction == 'forward' and spec.shared_single_axis
    indexed_push = indexed_dispatch and spec.dispatch_mode == 'push'
    # Match the layout encoded in the descriptor, even when the physical expert count is unchanged.
    replica_operands = spec.indexed_home_experts or replica_operands
    key = (runtime.device, sizes, geometry, direction, route_mask, route_receive_bound, indexed_dispatch,
           unpermute_event, unpermute_top_k, quantize_source, quantize_shared, source_quant_event,
           indexed_push, row_plan, reduction_span, replica, replica_operands, shared_output_fuse)
    cached = None if cache is None else cache.get(key)
    if stream is None and runtime.device.type == 'npu':
        stream = torch.npu.current_stream(runtime.device)
    if cached is not None:
        return _reuse_launch_bounds(cache, key, cached, stream)
    quant_ub_bytes, unpermute_ub_bytes = _launch_ub_bytes(
        runtime.device, quantize_source, quantize_shared, row_plan, unpermute_event, reduction_span,
    )
    metadata = serialize_mx_launch_metadata(
        sizes, rank=geometry[0], ep=geometry[1], experts=geometry[2], hidden=geometry[3],
        local_tokens=geometry[4], cube_count=geometry[5], runtime_bytes=geometry[6], event_bytes=geometry[7],
        wave_buffer=geometry[8], direction=direction, indexed_dispatch=indexed_dispatch,
        unpermute_event=unpermute_event, unpermute_top_k=unpermute_top_k,
        unpermute_ub_bytes=unpermute_ub_bytes,
        reduction_span=reduction_span,
        source_quant_ub_bytes=quant_ub_bytes if quantize_source else 0,
        shared_quant_ub_bytes=quant_ub_bytes, row_plan=row_plan, route_mask=route_mask,
        route_receive_bound=route_receive_bound,
        source_quant_event=source_quant_event, indexed_push=indexed_push, replica=replica,
        replica_operands=replica_operands, shared_output_fuse=shared_output_fuse)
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
    try:
        primary(buffers, runtime, events, diagnostic, launch)
    except RuntimeError:
        _report_exception()
        raise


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
        _synchronize_or_report(torch.npu.current_stream(device))
    finally:
        workspace.release(stream=workspace.lease_stream)
