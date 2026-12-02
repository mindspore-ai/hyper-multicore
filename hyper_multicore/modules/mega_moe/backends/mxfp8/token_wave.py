# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Host contract for the MXFP8 token-wave worker."""

import struct

from hyper_multicore.tasks.gmm_mxfp8 import MX_GMM_TILES, resolve_mx_gmm_tile

from ...spec import MegaMoeSpec

_PLAN_MAGIC = 0x4D585756  # MXWV
_PLAN_VERSION = 2
TOKEN_WAVE_GMM_TILE = 't6'
_WAVE_PLAN = struct.Struct('<12I')
_WAVE_GROUPS = 3
_FIX_SLOTS = 4
_TILE_EVENTS = 5


def _tile_capacity(receive_capacity: int, local_experts: int, compute_split: int) -> int:
    active = min(receive_capacity, local_experts)
    return active + (receive_capacity - active) // compute_split


def validate_token_wave_device(spec: MegaMoeSpec) -> None:
    """Validate the first-use device and transport selected by the EP group."""
    if (spec.architecture, spec.num_cube_cores, spec.ep_size, spec.transport_engine) != (3510, 32, 8, 'udma'):
        raise ValueError('token_wave requires Ascend 950 with 32 Cube cores and EP8 UDMA Pull')
    if (spec.hidden_size, spec.intermediate_size) != (7168, 3072):
        raise ValueError('token_wave requires hidden_size=7168 and intermediate_size=3072')
    if resolve_mx_gmm_tile() != TOKEN_WAVE_GMM_TILE:
        raise ValueError('token_wave requires the t6 MXFP8 Cube tile')


def serialize_token_wave_plan(
    *, receive_capacity: int, local_experts: int, compute_split: int,
    stage_tasks: tuple[int, ...],
) -> bytes:
    """Reserve enough tile IDs for all routes admitted by the Pull capacity."""
    base_m = MX_GMM_TILES[TOKEN_WAVE_GMM_TILE][0]
    # Each nonempty expert can contribute one partial tile. Distribute one
    # row to each such expert first, then start a new tile every split rows.
    tile_capacity = _tile_capacity(receive_capacity, local_experts, compute_split)
    # The four Combine-path tasks occupy the first slots. Forward has no weight gradients.
    starts = stage_tasks + (0xFFFFFFFF,) * (6 - len(stage_tasks))
    return _WAVE_PLAN.pack(_PLAN_MAGIC, _PLAN_VERSION, compute_split, base_m, tile_capacity, 0, *starts)


def token_wave_storage_bytes(descriptor: bytes, local_experts: int, cubes: int) -> int:
    """Size the invocation storage described by WaveStorage in mx_token_wave.h."""
    return _storage_bytes(_WAVE_PLAN.unpack(descriptor)[4], local_experts, cubes)


def token_wave_route_scratch_bytes(spec: MegaMoeSpec, receive_capacity: int) -> int:
    """Size forward scratch before the bounded metadata kernel has run."""
    tiles = _tile_capacity(receive_capacity, spec.local_experts, spec.compute_split)
    return _storage_bytes(tiles, spec.local_experts, spec.num_cube_cores)


def _storage_bytes(tile_capacity: int, local_experts: int, cubes: int) -> int:
    groups = 2 * (tile_capacity + local_experts)
    words = (1 + local_experts + tile_capacity * _TILE_EVENTS
             + (groups + 1) * (_WAVE_GROUPS + 1) + 2 * cubes * _FIX_SLOTS
             + 2 * ((tile_capacity + 31) // 32))
    return 4 * words


def token_wave_profile_records(descriptor: bytes, local_experts: int) -> dict[str, tuple[int, int]]:
    """Bound records before launching the runtime-dependent wave schedule."""
    _, _, compute_rows, base_m, tiles, *_ = _WAVE_PLAN.unpack(descriptor)
    # Each physical M block has at most one N block per AIC. A detailed
    # trace can therefore record two Cube blocks per 512-row tile and stage.
    return {
        'wave': (2 * (tiles + local_experts), 4 * tiles),
        'task': (2 * (tiles * (compute_rows // base_m) + local_experts), 4 * tiles),
    }
