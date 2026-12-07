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
"""Whole-layer MegaKda persistent megakernel module (CP=1, Ulysses, AllGather, Prefix-Sum)."""

from hyper_multicore.modules.mega_kda.chunk_replay import KdaChunkReplayEngine, KdaChunkReplayPool
from hyper_multicore.modules.mega_kda.graph import (
    CP_MODE_ALLGATHER,
    CP_MODE_PREFIX_SUM,
    CP_MODE_ULYSSES,
    DUMMY_RUNTIME_CONFIG_BYTES,
    MegaKdaScheduleSpec,
    resolve_cp_mode,
    resolve_schedule_spec,
)
from hyper_multicore.modules.mega_kda.module import MegaKda

__all__ = [
    "CP_MODE_ALLGATHER",
    "CP_MODE_PREFIX_SUM",
    "CP_MODE_ULYSSES",
    "DUMMY_RUNTIME_CONFIG_BYTES",
    "KdaChunkReplayEngine",
    "KdaChunkReplayPool",
    "MegaKda",
    "MegaKdaScheduleSpec",
    "resolve_cp_mode",
    "resolve_schedule_spec",
]
