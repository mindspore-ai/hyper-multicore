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
"""Expert topology and rank-local state used to fill MegaMoE task graphs."""
from dataclasses import dataclass
from typing import NamedTuple

from hyper_multicore.scheduler import ATOMIC_ADD_VALUE_LEN


class HandshakeSlots(NamedTuple):
    """Counter offsets and the first slot available to the next producer."""

    ready: int
    completion: int
    end: int


def routed_event_count(experts: int, local_experts: int, stages: int) -> int:
    """Reserve the initial event, one per dispatched expert and one per local compute stage."""
    return 1 + experts + stages * local_experts


def handshake_slots(last_event: int) -> HandshakeSlots:
    """Leave the terminal and auxiliary event slots before two non-overlapping atomic writes."""
    ready = last_event + 3
    completion = ready + ATOMIC_ADD_VALUE_LEN
    return HandshakeSlots(ready, completion, completion + ATOMIC_ADD_VALUE_LEN)


@dataclass
class TaskSplitValue:
    """
    Hardware topology parameters + per-rank runtime counters.

    Topology fields are user-supplied; derived properties compute
    sequence/expert partition sizes.  Runtime counters are reset by
    prepare_rank() before each rank's fill loop.
    """
    tp: int = 4
    ep: int = 4
    seq_size: int = 8192
    all_expert_num: int = 32
    top_k: int = 8
    dispatch_mode: str = "push"

    # Reset before each rank is filled.
    rank_id: int = 0
    pre_pre_event_num: int = 0
    pre_event_num: int = 0
    pre_task_num: int = 0
    pre_cube_task_num: int = 0
    pre_vector_task_num: int = 0
    pre_mix_task_num: int = 0

    def __post_init__(self) -> None:
        """Reject topology values that would invalidate runtime arithmetic."""
        if self.dispatch_mode not in ("push", "pull"):
            raise ValueError("dispatch_mode must be push or pull")
        values = {
            "tp": self.tp,
            "ep": self.ep,
            "seq_size": self.seq_size,
            "all_expert_num": self.all_expert_num,
            "top_k": self.top_k,
        }
        for name, value in values.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if self.top_k > self.all_expert_num:
            raise ValueError(
                f"top_k ({self.top_k}) cannot exceed all_expert_num ({self.all_expert_num})."
            )
        if self.all_expert_num % self.ep:
            raise ValueError(
                f"all_expert_num ({self.all_expert_num}) must be divisible by ep ({self.ep})."
            )

    @property
    def single_rank_expert_num(self) -> int:
        """Number of experts assigned to a single rank."""
        return self.all_expert_num // self.ep

    @property
    def seq_all(self) -> int:
        """Total sequence length after accounting for EP and TP parallelism."""
        return (self.seq_size * self.ep * self.top_k) // self.tp

    @property
    def per_expert_seq(self) -> int:
        """Sequence length per expert (across all EP ranks)."""
        return self.seq_all // self.top_k

    @property
    def per_rank_seq(self) -> int:
        """Sequence length assigned to each rank."""
        return self.seq_all // self.ep

    @property
    def per_expert_seq_to_other(self) -> int:
        """Sequence length per expert when sending to other ranks."""
        return self.seq_all // (self.ep * self.top_k)

    @property
    def all_event_num(self) -> int:
        """Total number of events needed for the schedule."""
        return routed_event_count(self.all_expert_num, self.single_rank_expert_num, 3)

    @property
    def group_count(self) -> int:
        """Return the number of group-list entries required by each worker."""
        return self.single_rank_expert_num

    def prepare_rank(self, rank_id: int) -> None:
        """Start a rank-local fill without retaining counters from a previous rank."""
        self.pre_pre_event_num = 0
        self.pre_event_num = 0
        self.pre_task_num = 0
        self.pre_cube_task_num = 0
        self.pre_vector_task_num = 0
        self.pre_mix_task_num = 0
        self.rank_id = rank_id
