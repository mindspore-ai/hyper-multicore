# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""MoE byte-list launch bounds; independent of the GMM task contract."""
import ctypes
from collections.abc import Sequence
from dataclasses import dataclass

MAX_GRAPH_BUFFERS = 84
RUNTIME_INPUT_COUNT = MAX_GRAPH_BUFFERS + 4
# The indexed forward tail now also carries received probabilities for backward.
REPLICA_VERSION = 19
INDEXED_DISPATCH_VERSION = 9
INDEXED_BACKWARD_VERSION = 20
INDEXED_MXFP8_DISPATCH_VERSION = 12
INDEXED_MXFP8_PUSH_VERSION = 13
INDEXED_BACKWARD_PUSH_VERSION = 14
INDEXED_MXFP8_BACKWARD_VERSION = 21
INDEXED_MXFP8_BACKWARD_PUSH_VERSION = 16
ROUTE_ABORT_VERSION = 17
INDEXED_PUSH_VERSION = 18
ROUTE_OPERANDS = 7
# TaskDesc.extra_value_0 on indexed replay transfers.
INDEXED_INPUT_REPLAY = 1


@dataclass(frozen=True)
class MxRowPlan:
    """Local BMM readiness, indexed replay operands and forward routing events."""
    shared_x_event: int = 0
    shared_tile_rows: int = 0
    replay_slot: int = 0
    replay_ready: int = 0
    route_event: int = 0
    route_bound: int = 0


def replay_operands(spec):
    """Receive, source, their scales, BF16 input, and Pull-only mapping/packed scales."""
    return 5 if spec.dispatch_mode == 'push' else 7


class MxLaunchDescriptor(ctypes.LittleEndianStructure):
    """Launch bounds and the rank/topology prefix consumed by SHMEM workers."""

    _fields_ = [(name, ctypes.c_int64) for name in (
        'rank', 'ep', 'experts', 'hidden', 'local_tokens', 'cube_count',
    )] + [('runtime_bytes', ctypes.c_uint64), ('event_bytes', ctypes.c_uint64)] + [
        ('magic', ctypes.c_uint32), ('version', ctypes.c_uint32),
        ('buffer_count', ctypes.c_uint32), ('wave_buffer', ctypes.c_uint32),
        ('buffer_bytes', ctypes.c_uint64 * MAX_GRAPH_BUFFERS),
        ('unpermute_event', ctypes.c_uint32), ('unpermute_top_k', ctypes.c_uint32),
        ('unpermute_ub_bytes', ctypes.c_uint32), ('source_quant_ub_bytes', ctypes.c_uint32),
        ('source_quant_event', ctypes.c_uint32),
        ('shared_x_event', ctypes.c_uint32), ('shared_tile_rows', ctypes.c_uint32),
        ('replay_slot', ctypes.c_uint32), ('replay_ready', ctypes.c_uint32),
        ('route_event', ctypes.c_uint32), ('route_mask', ctypes.c_uint32), ('route_bound', ctypes.c_uint32),
        ('route_receive_bound', ctypes.c_uint32), ('reduction_span', ctypes.c_uint32),
        ('replica_operands', ctypes.c_uint32), ('reserved', ctypes.c_uint32),
    ]


def _set_dispatch_version(record, *, direction, indexed_dispatch, indexed_push, source_quant_ub_bytes,
                          source_quant_event, wave_buffer):
    """Choose the native descriptor layout for the selected transfer."""
    if source_quant_ub_bytes:
        if not indexed_dispatch or direction not in ('forward', 'backward'):
            raise ValueError("MXFP8 Dispatch requires an indexed launch")
        if direction == 'forward':
            record.version = INDEXED_MXFP8_PUSH_VERSION if indexed_push else INDEXED_MXFP8_DISPATCH_VERSION
        else:
            record.version = INDEXED_MXFP8_BACKWARD_PUSH_VERSION if indexed_push else INDEXED_MXFP8_BACKWARD_VERSION
        record.source_quant_event = source_quant_event
    elif indexed_dispatch and direction == 'backward':
        record.version = INDEXED_BACKWARD_PUSH_VERSION if indexed_push else INDEXED_BACKWARD_VERSION
    elif indexed_dispatch:
        record.version = INDEXED_PUSH_VERSION if indexed_push else INDEXED_DISPATCH_VERSION
    else:
        record.version = 2 if wave_buffer else 1


def _set_token_reduction(record, direction, indexed_dispatch, unpermute_event, unpermute_top_k,
                         unpermute_ub_bytes, reduction_span):
    """Bind the forward restoration event and the optional ordered reduction in either direction."""
    if unpermute_event:
        if direction != 'forward' or not 1 <= unpermute_top_k <= 512:
            raise ValueError("MX fused token unpermute requires forward and top_k in [1, 512]")
        record.unpermute_event = unpermute_event
        record.unpermute_top_k = unpermute_top_k
    if reduction_span and not (indexed_dispatch and (unpermute_event or direction == 'backward')):
        raise ValueError("Ordered reduction requires indexed forward or backward token restoration")
    if unpermute_event or reduction_span:
        record.unpermute_ub_bytes = unpermute_ub_bytes
    record.reduction_span = reduction_span


def _validate_route_layout(record, direction, indexed_dispatch, bf16_math):
    """Check the forward-only mapping/output pair even for a zero participation mask."""
    if bf16_math and not indexed_dispatch:
        raise ValueError("The staged BF16 worker requires indexed Dispatch")
    if not (record.route_event or record.route_mask):
        return
    if direction != "forward" or not indexed_dispatch or not record.unpermute_event or record.wave_buffer:
        raise ValueError("Fused route metadata requires indexed forward restoration without Wave")
    if not record.route_event or not record.route_receive_bound or record.cube_count < 2:
        raise ValueError("Fused route metadata requires a route event, a receive bound and two Cube workers")


def _set_joint_stride(record, stride, bf16, indexed, home, wave, span):
    """Bind the A3 joint handshake in the reserved descriptor word."""
    if stride:
        if not bf16 or not indexed or not home or home % 2 or wave or span or not 0 < stride < 2**32:
            raise ValueError("Invalid indexed joint launch")
        record.reserved = stride


def serialize_mx_launch_metadata(
    buffer_sizes: Sequence[int], *, rank: int, ep: int, experts: int, hidden: int,
    local_tokens: int, cube_count: int, runtime_bytes: int, event_bytes: int, wave_buffer: int = 0,
    direction: str = 'forward', indexed_dispatch: bool = False, bf16_math: bool = False,
    unpermute_event: int = 0, unpermute_top_k: int = 0, unpermute_ub_bytes: int = 0,
    source_quant_ub_bytes: int = 0, source_quant_event: int = 0, indexed_push: bool = False,
    route_mask: int = 0, route_receive_bound: int = 0, reduction_span: int = 0,
    shared_quant_ub_bytes: int = 0, row_plan: MxRowPlan = MxRowPlan(),
    replica: bool = False, replica_operands: int = 0, joint_stride: int = 0,
) -> bytes:
    """Build the byte-list launch descriptor without reading any device data."""
    if not 0 < len(buffer_sizes) <= MAX_GRAPH_BUFFERS or any(size < 0 for size in buffer_sizes):
        raise ValueError(f'MXFP8 MoE launch requires 1..{MAX_GRAPH_BUFFERS} nonnegative byte-buffer sizes')
    if min(ep, experts, hidden, local_tokens, cube_count, runtime_bytes, event_bytes) <= 0:
        raise ValueError('MX launch topology and runtime bounds must be positive')
    if experts % ep or rank < 0:
        raise ValueError('MX launch requires nonnegative rank and experts divisible by EP')
    record = MxLaunchDescriptor()
    fields = {"rank": rank, "ep": ep, "experts": experts, "hidden": hidden, "local_tokens": local_tokens,
              "cube_count": cube_count, "runtime_bytes": runtime_bytes, "event_bytes": event_bytes}
    for name, value in fields.items():
        setattr(record, name, value)
    record.magic = 0x42464C47 if bf16_math else 0x4D584C47
    if wave_buffer and not 0 < wave_buffer == len(buffer_sizes) - 2:
        raise ValueError("MX Wave plan and scratch must follow all operator operands")
    _set_token_reduction(record, direction, indexed_dispatch, unpermute_event, unpermute_top_k,
                         unpermute_ub_bytes, reduction_span)
    _set_dispatch_version(
        record, direction=direction, indexed_dispatch=indexed_dispatch, indexed_push=indexed_push,
        source_quant_ub_bytes=source_quant_ub_bytes, source_quant_event=source_quant_event, wave_buffer=wave_buffer,
    )
    record.source_quant_ub_bytes = source_quant_ub_bytes or shared_quant_ub_bytes
    record.shared_x_event = row_plan.shared_x_event
    record.shared_tile_rows = row_plan.shared_tile_rows
    record.replay_slot = row_plan.replay_slot
    record.replay_ready = row_plan.replay_ready
    record.route_event = row_plan.route_event
    _set_joint_stride(record, joint_stride, bf16_math, indexed_dispatch, replica_operands,
                      wave_buffer, reduction_span)
    record.route_mask = route_mask
    record.route_bound = row_plan.route_bound
    record.route_receive_bound = route_receive_bound
    record.wave_buffer = wave_buffer
    _validate_route_layout(record, direction, indexed_dispatch, bf16_math)
    record.buffer_count = len(buffer_sizes)
    for index, size in enumerate(buffer_sizes):
        record.buffer_bytes[index] = size
    if replica or replica_operands:
        return _serialize_replica(
            record, replica, replica_operands, indexed_dispatch, indexed_push, shared_quant_ub_bytes)
    return bytes(record)


def _serialize_replica(record, replica, operands, indexed_dispatch, indexed_push, shared_quant_ub_bytes):
    """Store the indexed home width or append the dedicated worker's runtime port."""
    if operands and indexed_dispatch and not replica:
        if not 0 < operands < record.experts // record.ep:
            raise ValueError("Invalid indexed replica home width")
        record.replica_operands = operands
        return bytes(record)
    if not replica or (operands and not 0 < operands < record.buffer_count):
        raise ValueError("Invalid shared operand boundary for an MXFP8 replica launch")
    if record.wave_buffer or indexed_dispatch or indexed_push or (shared_quant_ub_bytes and not operands):
        raise ValueError("Replica launches require the explicit replica worker queues")
    record.replica_operands = operands
    record.version = REPLICA_VERSION
    return bytes(record) + RUNTIME_INPUT_COUNT.to_bytes(8, "little")
