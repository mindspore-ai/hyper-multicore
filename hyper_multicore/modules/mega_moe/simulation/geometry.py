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
"""Rebuild captured schedules with the MXFP8 host graph."""
import struct

from hyper_multicore.tasks.bmm_mxfp8 import MxBmmTiling
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.indexed_queues import indexed_queue_view, with_home_queues
from hyper_multicore.modules.mega_moe.backends.mxfp8.input_pipeline import fuse_input_replay
from hyper_multicore.modules.mega_moe.backends.mxfp8.profile_plan import snapshot
from hyper_multicore.modules.mega_moe.backends.mxfp8.shared_expert import SharedMatmulTilings
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import finalize_backward_vector_schedule, share_forward_tail
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec


def _shared_geometry(rows, hidden, width):
    """Only M/N/K are used for queue construction. No CANN tiling or executable is emitted."""
    def _shape(m, n, k):
        return MxBmmTiling(0, struct.pack("<3I52x", m, n, k))

    return SharedMatmulTilings(
        rows, {"up": _shape(rows, 2 * width, hidden), "down": _shape(rows, hidden, width)},
        {"dw2": _shape(hidden, width, rows), "da": _shape(rows, width, hidden),
         "dw1": _shape(2 * width, hidden, rows), "dx": _shape(rows, hidden, 2 * width)},
    )


def native_plan(spec: MegaMoeSpec, phase: str, rows: int, *, view: str = "base", copies=None) -> dict:
    """Build worker queues using the same host graph and replay fusion as training."""
    shared = (_shared_geometry(rows, spec.hidden_size, spec.shared_intermediate_size)
              if spec.shared_intermediate_size else None)
    host = build_mxfp8_runtime(spec, forward=phase == "forward", shared_tilings=shared)
    if phase == "forward" and spec.balanced_indexed_push:
        host = share_forward_tail(host, spec)
    if phase == "backward":
        if spec.recompute.permute:
            host = fuse_input_replay(host, spec)
        host = finalize_backward_vector_schedule(host, spec)
        if spec.indexed_home_experts:
            host = with_home_queues(host, spec)
    if copies is not None:
        # A scheduler change can add or remove an alternate device image.
        view = indexed_queue_view(host.config, copies)
    return snapshot(host, spec, view=view)
