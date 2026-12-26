# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""SHMEM engine selection and channel capabilities."""

from __future__ import annotations

import os
from typing import NamedTuple

from hyper_multicore import shmem


class TransportCapabilities(NamedTuple):
    """Resolved transfer engine and the number of available UDMA queues per peer."""

    engine: str | None
    udma_qps: int


def requested_transport() -> str | None:
    """Read an explicit override or defer to the active SHMEM engine."""
    engine = os.environ.get("HYPER_MULTICORE_SHMEM_DATA_ENGINE")
    if engine is None:
        return None
    if engine not in ("mte", "mte_udma"):
        raise ValueError("SHMEM data engine must be mte or mte_udma")
    return "udma" if engine == "mte_udma" else "mte"


def runtime_transport(engine: str | None = None) -> TransportCapabilities:
    """Read current capabilities without caching across a restart or initializing SHMEM."""
    if engine == "mte":
        return TransportCapabilities("mte", 0)
    config = shmem.debug_state()["config"]
    if config is None:
        return TransportCapabilities(engine, 0)
    if config["data_engine"] == "mte_udma":
        return TransportCapabilities("udma", config["udma_qp_count"])
    if engine == "udma":
        raise ValueError("UDMA tasks require SHMEM initialized with mte_udma")
    return TransportCapabilities("mte", 0)
