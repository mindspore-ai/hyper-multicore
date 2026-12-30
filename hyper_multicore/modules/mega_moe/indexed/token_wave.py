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
"""Host contract for the MXFP8 token-wave worker."""

from ctypes import sizeof
import struct

from hyper_multicore.scheduler.config import RuntimeConfigC
from hyper_multicore.tasks.gmm_mxfp8 import MX_GMM_TILES, MxGmmDescriptor

from ..capabilities import wave_store_span
from ..execution import InputReplay, input_replay
from ..spec import MegaMoeSpec, token_wave_tile_capacity
from ..transport import require_wave_transport

_PLAN_MAGIC = 0x4D585756  # MXWV
_PLAN_VERSION = 8
TOKEN_WAVE_GMM_TILE = 't6'
_WAVE_PLAN = struct.Struct('<19I')
_DISPATCH_ROUTE = struct.Struct('<3I')
_WAVE_GROUPS = 3
_WAVE_PACKET = struct.Struct('<4I')
_PACKED_WAVE = 1 << 31
_FIX_SLOTS = 4
_TILE_EVENTS = 5
_CACHE_LINE_WORDS = 16


def validate_token_wave_device(spec: MegaMoeSpec) -> None:
    """Check the transport and GMM geometry required by the wave worker."""
    require_wave_transport(spec)
    if spec.hidden_size % 64 or spec.intermediate_size % 64:
        raise ValueError('token_wave requires hidden_size and intermediate_size to be multiples of 64')


def uses_wave_input_replay(spec: MegaMoeSpec) -> bool:
    """Keep indexed X replay in the backward graph and retain the routed-priority rule for ordinary Pull."""
    return spec.compute_split is not None and input_replay(spec) is InputReplay.WAVE


def serialize_token_wave_plan(
    *, receive_capacity: int, local_experts: int, compute_split: int,
    stage_tasks: tuple[int, ...], dispatch_task: int = 0, dispatch_split: int = 0,
    dispatch_size_slot: int = 0, dispatch_fragments: int = 0, dispatch_routes: int = 0,
    dispatch_table: bytes = b'', restore_activation_task: int = 0xFFFFFFFF,
    restore_input_dispatch: int = 0xFFFFFFFF, restore_input_quant: int = 0xFFFFFFFF,
) -> bytes:
    """Reserve enough tile IDs for all routes admitted by the receive capacity."""
    base_m = MX_GMM_TILES[TOKEN_WAVE_GMM_TILE][0]
    # Each nonempty expert can contribute one partial tile. Distribute one
    # row to each such expert first, then start a new tile every split rows.
    tile_capacity = token_wave_tile_capacity(receive_capacity, local_experts, compute_split)
    # The four Combine-path tasks occupy the first slots. Forward has no weight gradients.
    starts = stage_tasks + (0xFFFFFFFF,) * (6 - len(stage_tasks))
    return _WAVE_PLAN.pack(_PLAN_MAGIC, _PLAN_VERSION, compute_split, base_m, tile_capacity, dispatch_task,
                           *starts, dispatch_split, dispatch_size_slot, dispatch_fragments,
                           dispatch_routes, restore_activation_task, restore_input_dispatch,
                           restore_input_quant) + dispatch_table


def token_wave_dispatch_table(cfg, spec: MegaMoeSpec, dispatch_task: int, fragments: int) -> tuple[int, bytes]:
    """Separate Dispatch from Combine, compressing Pull routes by expert."""
    words, runs = [], []
    experts = spec.local_experts
    dispatch_limit = dispatch_task + fragments * spec.num_experts
    for queue in cfg.worker_queues[spec.num_cube_cores + 1::2]:
        groups = [{} for _ in range(experts)]
        indices = cfg.vector_task_indices[queue.begin:queue.end:queue.stride]
        count = 0
        for tid in indices:
            if not dispatch_task <= tid < dispatch_limit:
                break
            route, fragment = divmod(tid - dispatch_task, fragments)
            if spec.dispatch_mode == "pull":
                groups[route % experts].setdefault(route, []).append(fragment)
            count += 1
        if any(dispatch_task <= tid < dispatch_limit for tid in indices[count:]):
            raise ValueError('Token Wave Dispatch must precede Combine on each AIV')
        words.extend((queue.begin + count * queue.stride, len(runs)))
        for group in groups:
            for route in sorted(group, key=lambda r: (r // experts - spec.rank_id) % spec.ep_size):
                first, *remaining = group[route]
                step = remaining[0] - first if remaining else fragments
                if step <= 0 or group[route] != list(range(first, fragments, step)):
                    raise ValueError('Invalid Token Wave Dispatch fragment stride')
                runs.append(_DISPATCH_ROUTE.pack(route, first, step))
            words.append(len(runs))
    return len(runs), struct.pack(f'<{len(words)}I', *words) + b''.join(runs)


def token_wave_storage_bytes(descriptor: bytes, local_experts: int, cubes: int, ep: int, *,
                             architecture: int | None = None) -> int:
    """Size the invocation storage described by WaveStorage in mx_token_wave.h."""
    return _storage_bytes(_WAVE_PLAN.unpack_from(descriptor)[4], local_experts, cubes, ep, architecture)


def token_wave_route_scratch_bytes(spec: MegaMoeSpec, receive_capacity: int) -> int:
    """Size forward scratch before the bounded metadata kernel has run."""
    tiles = token_wave_tile_capacity(receive_capacity, spec.local_experts, spec.compute_split)
    return _storage_bytes(tiles, spec.local_experts, spec.num_cube_cores, spec.ep_size, spec.architecture)


def _storage_bytes(tile_capacity: int, local_experts: int, cubes: int, ep: int, architecture) -> int:
    groups = 2 * (tile_capacity + local_experts)
    words = (1 + local_experts + tile_capacity * _TILE_EVENTS
             + (groups + 1) * (_WAVE_GROUPS + 1) + 2 * cubes * _FIX_SLOTS
             + 2 * ((tile_capacity + 31) // 32))
    cursor_words = 3 * (((ep - 1 + cubes - 1) // cubes) + 1)
    line = _CACHE_LINE_WORDS
    control_lines = (words + line - 1) // line * wave_store_span(architecture)
    return 4 * line * (control_lines + cubes * ((cursor_words + line - 1) // line))


def read_token_wave_packets(scratch, descriptor: bytes, experts: int, *, architecture=None
                            ) -> list[tuple[int, tuple[int, ...]]]:
    """Read the published stage and member IDs following device completion."""
    tiles = _WAVE_PLAN.unpack_from(descriptor)[4]
    offset = 4 * (1 + experts + tiles * _TILE_EVENTS)
    size = (2 * (tiles + experts) + 1) * _WAVE_PACKET.size
    span = wave_store_span(architecture)
    if span > 1:
        offset = (offset + 15) // 16 * 16
        lines = (offset + size + 31) // 32
        scratch = scratch[:lines * 32 * span].reshape(lines, 32 * span)[:, :32].contiguous().flatten()
    packets = []
    for *members, header in _WAVE_PACKET.iter_unpack(scratch[offset:offset + size].cpu().numpy()):
        if header == 0xFFFFFFFF:
            return packets
        if header & _PACKED_WAVE:
            stage = (header >> 24) & 3
            ids = ((header >> (8 * i)) & 255 for i in range(_WAVE_GROUPS))
            groups = tuple(index - 1 for index in ids if index)
        else:
            stage, count = divmod(header, _WAVE_GROUPS + 1)
            groups = tuple(index - 1 for index in members[:count])
        packets.append((stage, groups))
    raise ValueError('Token Wave profiling packet array has no terminator')


def token_wave_profile_records(
    descriptor: bytes, local_experts: int, config: RuntimeConfigC, gmm_descriptors: bytes,
) -> dict[str, tuple[int, int]]:
    """Bound records before launching the runtime-dependent wave schedule."""
    (_, _, compute_rows, base_m, tiles, _, _, first_gmm, _, last_gmm, *_, restore,
     replay_dispatch, replay_quant) = _WAVE_PLAN.unpack_from(descriptor)
    row_blocks = compute_rows // base_m
    cube_records_per_tile = 0
    for task_id in (first_gmm, last_gmm):
        offset = config.all_tasks[task_id].extra_value_0 * sizeof(MxGmmDescriptor)
        gmm = MxGmmDescriptor.from_buffer_copy(gmm_descriptors, offset)
        columns = (gmm.n + gmm.base_n - 1) // gmm.base_n
        blocks_per_cube = (row_blocks * columns + gmm.cube_count - 1) // gmm.cube_count
        cube_records_per_tile += blocks_per_cube + 1
    # A Cube lane can record one wait per row Wave or expert task. Each AIV0
    # can record two sets of wait, compute and publication, plus the GMM1 credit.
    activation_records = local_experts if restore != 0xFFFFFFFF else 0
    input_records = local_experts if replay_quant != 0xFFFFFFFF else 0
    replay_records = 0
    if replay_dispatch != 0xFFFFFFFF:
        # Replay has at most as many transfers as the original Dispatch.
        replay_records = max((queue.end - queue.begin for queue in config.worker_queues[
            config.num_workers // 2 + 1::2]), default=0)
    return {
        'wave': (2 * (tiles + local_experts), 4 * tiles + max(activation_records + input_records, replay_records)),
        'task': (tiles * cube_records_per_tile + 4 * local_experts,
                 7 * tiles + max(2 * activation_records + 3 * input_records, replay_records)),
    }
