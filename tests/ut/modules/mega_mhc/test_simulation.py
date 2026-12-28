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
"""Check static MegaMHC graph binding and measured repartitioning."""
from collections import Counter

import pytest

from hyper_multicore.modules.mega_mhc.simulation import evaluate, partition, repartition


def _capture(tile):
    """Generate duration and trigger records from the native static lists."""
    graph = partition(256, 512, tile, 32)
    records = []
    for tid, (stage, index) in graph.stages.items():
        kind, lane = graph.owners[tid]
        args = {"direction": "forward", "rank": 0, "invocation_id": 7, "task_id": tid, "core_type": kind.upper(),
                "block_id": lane, "task_stage": stage, "stage_task_index": index}
        for offset, suffix in enumerate(("", "_TriggerEvent")):
            records.append({"ph": "X", "name": stage + suffix, "ts": 2 * tid + offset, "dur": 1, "args": args})
    workers = {"activeCubeWorkers": 32, "activeVectorWorkers": 64, "vectorWorkerStride": 1,
               "cubeSlots": 32, "vectorSlots": 64}
    call = {"direction": "forward", "rank": 0, "invocationId": 7, "kernelName": "HyperMegaMhc",
            "recordCount": len(records), "workerCapacities": workers, "droppedRecordCount": 0}
    return {"traceEvents": records, "megaKernelCycleTrace": {"invocations": [call], "droppedRecordCount": 0}}


def test_static_round_robin_and_event_zero():
    """Event zero is the post barrier, not an invalid ID."""
    graph = partition(2048, 512, 32, 32)
    assert graph.thresholds[0] == 64
    assert graph.deps[64] == (0,)
    assert graph.owners[128] == graph.owners[160] == ("aic", 0)
    trace = _capture(32)
    first = evaluate(trace, 256, 512, 32)
    assert evaluate(trace, 256, 512, 32) == first
    assert first["poll_us"] == {"aic": 51, "aiv": 151}
    assert len(first["spans"]) == 48
    assert evaluate(trace, 256, 512, 32, poll_us=0)["finish_us"] <= first["finish_us"]


def test_forward_plan_integrity():
    """Reject losses, wrong ownership, duplicate work and an unrelated tile."""
    trace = _capture(32)
    with pytest.raises(ValueError, match="production graph"):
        evaluate(trace, 256, 512, 64)
    trace["traceEvents"][0]["args"]["block_id"] = 55
    with pytest.raises(ValueError, match="production graph"):
        evaluate(trace, 256, 512, 32)
    trace = _capture(32)
    trace["traceEvents"][1] = trace["traceEvents"][0]
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(trace, 256, 512, 32)
    trace["megaKernelCycleTrace"]["droppedRecordCount"] = 1
    with pytest.raises(ValueError, match="complete"):
        evaluate(trace, 256, 512, 32)


def test_split_merge_and_resource_limits():
    """Splits and merges preserve even a partial tile. Unseen sizes receive no timing."""
    small, large = [evaluate(_capture(size), 250, 512, size) for size in (32, 64)]
    assert "finish_us" not in repartition([small], 64, 32)
    merge = repartition([small, large], 64, 32)
    split = repartition([large, small], 32, 16)
    assert merge["scope"] == "measured_service" and split["scope"] == "resource_sensitivity"
    assert merge["lineage"][3] == [{"task": 6, "rows": 32}, {"task": 7, "rows": 26}]
    counts = Counter()
    for parts in split["lineage"].values():
        for part in parts:
            counts[part["task"]] += part["rows"]
    assert sum(counts.values()) == 6 * 250 and len(counts) == 24
    assert 0 < split["finish_us"] and len(split["queues"]) < len(small["workers"])
    with pytest.raises(ValueError, match="Incompatible"):
        repartition([small], 32, 64)
