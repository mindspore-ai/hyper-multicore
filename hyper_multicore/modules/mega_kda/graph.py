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
from functools import lru_cache

import torch

from hyper_multicore._device import device_core_limit
from hyper_multicore.scheduler.builder import build_runtime_config
from hyper_multicore.scheduler.config import RuntimeConfigC, TaskSplitValue, TaskType
from hyper_multicore.scheduler.graph import ComputeGraph, OperatorNode, OpType, SplitSpec
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import install_strided_worker_queues
from hyper_multicore.tasks.kda import KdaTaskSpec

CP_MODE_ULYSSES = 0
CP_MODE_ALLGATHER = 1
CP_MODE_PREFIX_SUM = 2

CP_MODE_NAME_TO_ID = {
    "ulysses": CP_MODE_ULYSSES,
    "allgather": CP_MODE_ALLGATHER,
    "prefix_sum": CP_MODE_PREFIX_SUM,
}

# Kept for adapters importing the old placeholder when materializing meta modules.
DUMMY_RUNTIME_CONFIG_BYTES = bytes(16)

_FORWARD = (TaskType.TASK_KDA_CONV, TaskType.TASK_KDA_PREPARE, TaskType.TASK_KDA_STATE)
_BACKWARD = (
    TaskType.TASK_KDA_GRAD_NORM, TaskType.TASK_KDA_GRAD_STATE,
    TaskType.TASK_KDA_GRAD_PREPARE, TaskType.TASK_KDA_GRAD_CONV,
)


def build_kda_config(direction: str, cores: int, *, distributed: bool = False, decode_jobs: int = 0) -> RuntimeConfigC:
    """Compile ordered stages. Each mixed-core group retains its scratch across stages."""
    if cores <= 0:
        raise ValueError("KDA requires a positive Cube core count")
    jobs = cores
    if direction == "forward":
        stages = _FORWARD
        if distributed:
            stages = (TaskType.TASK_KDA_HALO, *stages, TaskType.TASK_KDA_FINISH)
    elif direction == "backward":
        stages = _BACKWARD
        if distributed:
            stages = (TaskType.TASK_KDA_GRAD_BEGIN, *stages, TaskType.TASK_KDA_GRAD_END)
    elif direction == "decode" and decode_jobs > 0:
        stages = (TaskType.TASK_KDA_DECODE,)
        jobs = decode_jobs
    else:
        raise ValueError(f"Invalid KDA direction or job count: {direction}, {decode_jobs}")

    topology = TaskSplitValue(tp=1, ep=1, seq_size=jobs, all_expert_num=1, top_k=1)
    graph = ComputeGraph()
    previous = None
    for stage in stages:
        node = OperatorNode(
            name=stage.name, op_type=OpType.KDA_STAGE, inputs=[], outputs=[], param_positions=[],
            split_value=1, split_spec=SplitSpec(None, lambda tsv: 3 * tsv.seq_size, []),
            tiling_position=-1, fill_config=KdaTaskSpec(stage), diagnostic_host_ports=True,
        )
        graph.add_op(node)
        if previous is not None:
            graph.add_edge(previous, node)
        previous = node

    graph.propagate_splits(topology)
    cfg = build_runtime_config(graph, topology, num_cube_cores=cores)
    # Cross-core flags and collective barriers require FIFO on both lanes.
    return install_strided_worker_queues(cfg, vector_ready_depth=0)


@lru_cache(maxsize=32)
def _device_config(device: torch.device, stream_id: int, direction: str, cores: int,
                   distributed: bool, decode_jobs: int) -> torch.Tensor:
    """Include the stream ID in the cache key to keep queue uploads local to the owning stream."""
    del stream_id
    cfg = build_kda_config(direction, cores, distributed=distributed, decode_jobs=decode_jobs)
    data = bytearray(serialize_runtime_config(cfg))
    return torch.frombuffer(data, dtype=torch.uint8).to(device)


def runtime_config(device: torch.device, direction: str, *, cp_size: int = 1,
                   decode_jobs: int = 0, cores: int | None = None) -> torch.Tensor:
    """Only worker count, state passing and decode job count affect placement."""
    if cores is None:
        cores = device_core_limit(device, "cube_core_num")
    stream_id = torch.accelerator.current_stream(device.index).stream_id if device.type == "npu" else 0
    return _device_config(device, stream_id, direction, cores, cp_size > 1, decode_jobs)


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

    In ``'auto'`` mode for ``cp_size > 1``, selects zero-SHMEM ``ulysses`` whenever head divisibility
    allows (``num_heads % cp_size == 0`` and ``(num_heads // cp_size) % 2 == 0``), ensuring static
    cross-rank agreement and initialization-order-independent coexistence with external SHMEM owners
    such as ``MegaMoeExperts``. When ``ulysses`` is not divisible, falls back to ``allgather``
    (``cp_size <= 4``) or ``prefix_sum`` (``cp_size > 4``).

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
    if num_heads % cp_size == 0 and (num_heads // cp_size) % 2 == 0:
        return CP_MODE_ULYSSES
    return CP_MODE_ALLGATHER if cp_size <= 4 else CP_MODE_PREFIX_SUM


@dataclass(frozen=True)
class MegaKdaScheduleSpec:
    """Immutable shape and tiling parameters defining a MegaKda kernel launch."""

    seq_local: int
    num_heads: int
    head_dim: int
    cp_size: int
    cp_rank: int
    cp_mode: int
    head_groups: int
    num_segs: int
    chunk_size: int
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
    num_heads: int,
    head_dim: int,
    *,
    cp_size: int = 1,
    cp_rank: int = 0,
    cp_mode: str = "auto",
    num_cube_cores: int | None = None,
    head_groups: int | None = None,
    chunk_size: int = 64,
) -> MegaKdaScheduleSpec:
    """Resolve validated tiling, head grouping, and CP mode parameters for MegaKda.

    Args:
        seq_local: Local sequence length per rank.
        num_heads: Total number of attention heads.
        head_dim: Head dimension (must be 128).
        cp_size: Context-parallel world size.
        cp_rank: Current rank within the CP group.
        cp_mode: CP mode selector ('auto', 'ulysses', 'allgather', or 'prefix_sum').
        num_cube_cores: Available Cube cores. Defaults to the current NPU. Pass explicitly for offline planning.
        head_groups: Optional override for local head groups.
        chunk_size: Recurrence chunk length (must be 64).

    Returns:
        Validated immutable MegaKdaScheduleSpec instance.
    """
    if num_cube_cores is None:
        num_cube_cores = device_core_limit(torch.device("npu"), "cube_core_num")
    if min(num_heads, head_dim, chunk_size, num_cube_cores) <= 0:
        raise ValueError(
            f"Dimensions must be positive, got num_heads={num_heads}, "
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

    return MegaKdaScheduleSpec(
        seq_local=seq_local,
        num_heads=num_heads,
        head_dim=head_dim,
        cp_size=cp_size,
        cp_rank=cp_rank,
        cp_mode=mode_id,
        head_groups=resolved_groups,
        num_segs=num_segs,
        chunk_size=chunk_size,
        num_cube_cores=num_cube_cores,
    )
