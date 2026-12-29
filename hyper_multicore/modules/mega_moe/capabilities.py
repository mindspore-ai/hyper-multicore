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
"""Static support for the indexed engine. No SHMEM or device initialization."""
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .formats import BF16, MXFP8, operands

if TYPE_CHECKING:
    from .spec import MegaMoeSpec


@dataclass(frozen=True)
class IndexedFeatures:
    """Features supplied by a particular row provider and operand format."""

    mapped: bool
    scaled_dispatch: bool


_INDEXED = {
    (2201, "mte", BF16.name): IndexedFeatures(True, False),
    (3510, "udma", BF16.name): IndexedFeatures(False, False),
    (3510, "udma", MXFP8.name): IndexedFeatures(False, True),
}


def indexed_features(architecture: int, engine: str, precision: str) -> IndexedFeatures | None:
    """Return None for a combination with no compiled indexed provider."""
    return _INDEXED.get((architecture, engine, precision))


def require_indexed_features(spec: "MegaMoeSpec") -> IndexedFeatures:
    """Reject an unsupported request before constructing native queues."""
    profile = operands(spec)
    features = indexed_features(spec.architecture, spec.transport_engine, profile.name)
    if features is None:
        if profile.uses_scales:
            raise ValueError("MXFP8 indexed Dispatch requires UDMA on NPU_ARCH=3510")
        raise ValueError("indexed_bf16 requires MTE on 910C or UDMA on Ascend950")
    if not features.scaled_dispatch and MXFP8.name in (
            spec.forward_dispatch_dtype, spec.backward_dispatch_dtype, spec.input_replay_dtype):
        raise ValueError("indexed_bf16 requires BF16 Dispatch and replay")
    return features


def wave_store_span(architecture: int) -> int:
    """Number of 32-byte regions per writable bypass-store region."""
    return 4 if architecture == 2201 else 1


def supports_top8(architecture: int) -> bool:
    """Native ordered Top-8 is available for both operand formats on Ascend 950."""
    return architecture == 3510


def indexed_extensions(spec: "MegaMoeSpec") -> Iterator[str]:
    """ABI requirements for the selected replica plan."""
    yield "indexed_replica"
    if spec.dispatch_mode == "pull" or spec.forward_dispatch_dtype == BF16.name:
        yield "replica_dispatch_v2"
    if spec.indexed_moonep and spec.fuse_route_metadata:
        yield "indexed_moonep"
    if spec.udma_dual_qp:
        yield "indexed_replica_dual_qp"
