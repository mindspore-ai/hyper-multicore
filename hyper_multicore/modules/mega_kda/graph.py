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
"""Schedule specification and CP mode resolution for HyperMegaKda."""

from __future__ import annotations

from dataclasses import dataclass

CP_MODE_ULYSSES = 0
CP_MODE_ALLGATHER = 1
CP_MODE_PREFIX_SUM = 2

CP_MODE_NAME_TO_ID = {
    "ulysses": CP_MODE_ULYSSES,
    "allgather": CP_MODE_ALLGATHER,
    "prefix_sum": CP_MODE_PREFIX_SUM,
}

# Fast-path MegaKda kernels ignore runtime_config; keep a minimal 16-byte placeholder for ACLNN ABI.
DUMMY_RUNTIME_CONFIG_BYTES = b"\x00" * 16


def _ceil_log2(value: int) -> int:
    """Return ceil(log2(value)) for a positive integer."""
    rounds = 0
    power = 1
    while power < value:
        power <<= 1
        rounds += 1
    return rounds


def resolve_cp_mode(
    cp_mode: str,
    *,
    cp_size: int,
    num_heads: int,
    seq_local: int,
) -> int:
    """Resolve cp_mode ('auto', 'ulysses', 'allgather', or 'prefix_sum') identically across ranks.

    Args:
        cp_mode: Requested CP communication mode name.
        cp_size: Context-parallel world size.
        num_heads: Total number of attention heads.
        seq_local: Local sequence length per rank.

    Returns:
        Integer CP mode identifier matching the C++ kernel constants.
    """
    if seq_local <= 0:
        raise ValueError(f"seq_local must be positive, got {seq_local}")
    if not isinstance(cp_mode, str):
        raise ValueError(f"Unknown cp_mode={cp_mode!r}; expected auto|ulysses|allgather|prefix_sum")
    mode = cp_mode.lower()
    if mode != "auto" and mode not in CP_MODE_NAME_TO_ID:
        raise ValueError(f"Unknown cp_mode={cp_mode!r}; expected auto|ulysses|allgather|prefix_sum")
    if cp_size <= 1:
        return CP_MODE_ULYSSES
    if mode in CP_MODE_NAME_TO_ID:
        mode_id = CP_MODE_NAME_TO_ID[mode]
        if mode_id == CP_MODE_ULYSSES:
            if num_heads % cp_size != 0 or cp_size > num_heads:
                raise ValueError(f"ulysses requires num_heads ({num_heads}) divisible by cp_size ({cp_size})")
            local_heads = num_heads // cp_size
            if local_heads % 2 != 0:
                raise ValueError(
                    f"ulysses requires even local heads (num_heads // cp_size = {local_heads})"
                )
        return mode_id
    return CP_MODE_ALLGATHER if cp_size <= 4 else CP_MODE_PREFIX_SUM


@dataclass(frozen=True)
class MegaKdaScheduleSpec:
    """Immutable shape and tiling parameters defining a MegaKda kernel launch."""

    seq_local: int
    hidden_size: int
    num_heads: int
    head_dim: int
    cp_size: int
    cp_rank: int
    cp_mode: int
    head_groups: int
    num_segs: int
    chunk_size: int
    proj_m_tile: int
    o_proj_m_tile: int
    use_full_rank_gate: bool
    num_cube_cores: int

    @property
    def num_local_heads(self) -> int:
        """Return the number of heads processed locally by each rank."""
        return (self.num_heads // self.cp_size) if self.cp_mode == CP_MODE_ULYSSES else self.num_heads

    @property
    def heads_per_group(self) -> int:
        """Return the number of local heads per head group."""
        return self.num_local_heads // self.head_groups

    @property
    def seq_full(self) -> int:
        """Return the global sequence length across all CP ranks."""
        return self.seq_local * self.cp_size

    @property
    def seq_eff(self) -> int:
        """Return the effective sequence length seen by the local recurrence kernel."""
        return self.seq_full if self.cp_mode == CP_MODE_ULYSSES else self.seq_local

    @property
    def num_chunks(self) -> int:
        """Return the number of recurrence chunks per local kernel execution."""
        return self.seq_eff // self.chunk_size

    @property
    def scan_rounds(self) -> int:
        """Return the number of parallel prefix-sum rounds for CP>1 prefix_sum mode."""
        return _ceil_log2(self.cp_size) if (self.cp_size > 1 and self.cp_mode == CP_MODE_PREFIX_SUM) else 0


def _resolve_head_groups(mode_id: int, cp_size: int, num_local_heads: int, head_groups: int | None) -> int:
    """Resolve and validate the head-group count for local attention heads."""
    resolved = head_groups
    if resolved is None:
        if mode_id == CP_MODE_ULYSSES and cp_size > 1 and num_local_heads >= 4 and num_local_heads % 4 == 0:
            resolved = 4
        elif num_local_heads >= 4 and num_local_heads % 2 == 0:
            resolved = 2
        else:
            resolved = 1
    if resolved <= 0 or num_local_heads % resolved != 0:
        raise ValueError(f"head_groups ({resolved}) must divide num_local_heads ({num_local_heads})")
    return resolved


def _resolve_num_segs(mode_id: int, cp_size: int, num_chunks: int) -> int:
    """Resolve and validate sequence segment partitioning."""
    if mode_id == CP_MODE_ULYSSES and cp_size > 1:
        if num_chunks % cp_size != 0:
            raise ValueError(f"num_chunks ({num_chunks}) must be divisible by cp_size ({cp_size})")
        return cp_size
    if mode_id == CP_MODE_ULYSSES and num_chunks >= 16 and num_chunks % 2 == 0:
        return 2
    return 1


def resolve_schedule_spec(
    seq_local: int,
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    *,
    cp_size: int = 1,
    cp_rank: int = 0,
    cp_mode: str = "auto",
    num_cube_cores: int = 20,
    use_full_rank_gate: bool = False,
    head_groups: int | None = None,
    chunk_size: int = 64,
) -> MegaKdaScheduleSpec:
    """Resolve validated tiling, head grouping, and CP mode parameters for MegaKda.

    Args:
        seq_local: Local sequence length per rank.
        hidden_size: Model hidden dimension.
        num_heads: Total number of attention heads.
        head_dim: Head dimension (must be 128).
        cp_size: Context-parallel world size.
        cp_rank: Current rank within the CP group.
        cp_mode: CP mode selector ('auto', 'ulysses', 'allgather', or 'prefix_sum').
        num_cube_cores: Physical AIC core count on the target device.
        use_full_rank_gate: Whether full-rank output gate projection is enabled.
        head_groups: Optional override for local head groups.
        chunk_size: Recurrence chunk length (must be 64).

    Returns:
        Validated immutable MegaKdaScheduleSpec instance.
    """
    if min(hidden_size, num_heads, head_dim, chunk_size, num_cube_cores) <= 0:
        raise ValueError(
            f"Dimensions must be positive, got hidden_size={hidden_size}, num_heads={num_heads}, "
            f"head_dim={head_dim}, chunk_size={chunk_size}, num_cube_cores={num_cube_cores}"
        )
    if cp_size <= 0 or not 0 <= cp_rank < cp_size:
        raise ValueError(f"Invalid CP config: cp_size={cp_size}, cp_rank={cp_rank}")

    mode_id = resolve_cp_mode(cp_mode, cp_size=cp_size, num_heads=num_heads, seq_local=seq_local)
    num_local_heads = (num_heads // cp_size) if mode_id == CP_MODE_ULYSSES else num_heads
    if num_local_heads % 2 != 0:
        raise ValueError(f"num_local_heads ({num_local_heads}) must be even")
    seq_eff = (seq_local * cp_size) if mode_id == CP_MODE_ULYSSES else seq_local
    if seq_eff % chunk_size != 0:
        raise ValueError(f"seq_eff ({seq_eff}) must be a multiple of chunk_size ({chunk_size})")

    resolved_groups = _resolve_head_groups(mode_id, cp_size, num_local_heads, head_groups)
    num_segs = _resolve_num_segs(mode_id, cp_size, seq_eff // chunk_size)

    target_o_tiles = min(num_cube_cores, max(1, seq_local // 128))
    o_proj_m_tile = min(seq_local, max(64, ((seq_local + target_o_tiles - 1) // target_o_tiles + 15) // 16 * 16))

    return MegaKdaScheduleSpec(
        seq_local=seq_local,
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_dim=head_dim,
        cp_size=cp_size,
        cp_rank=cp_rank,
        cp_mode=mode_id,
        head_groups=resolved_groups,
        num_segs=num_segs,
        chunk_size=chunk_size,
        proj_m_tile=0,
        o_proj_m_tile=o_proj_m_tile,
        use_full_rank_gate=use_full_rank_gate,
        num_cube_cores=num_cube_cores,
    )
