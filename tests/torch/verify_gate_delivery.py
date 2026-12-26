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
"""Exercise automatic profiling on an installed Gate-only wheel, without any development SDK."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import tempfile
import sys

import torch
import torch_npu  # pylint: disable=unused-import
from torch.utils.checkpoint import checkpoint

import hyper_multicore as hmc
from hyper_multicore.diagnostics import profiler


def main() -> None:
    """Check disabled, enabled, recomputed and disabled-again calls on two streams."""
    assert find_spec("hmc_sdk") is None and find_spec("hyper_multicore.ops") is None
    assert set(hmc.__all__) == {"MegaGate"}
    assert find_spec("hyper_multicore.modules.mega_moe") is None
    assert find_spec("hyper_multicore.shmem") is None
    torch.npu.set_device(0)
    torch.manual_seed(17)
    torch.npu.manual_seed(17)
    gate = hmc.MegaGate(hidden_size=5120, num_experts=384, top_k=6, scoring_func="sqrtsoftplus",
                        routed_scaling_factor=1.5)
    gate.weight = torch.nn.Parameter(torch.randn(384, 5120, device="npu", dtype=torch.bfloat16) * 0.02)
    gate.bias = torch.nn.Parameter(torch.zeros(384, device="npu"), requires_grad=False)
    hidden = torch.randn(1, 49, 5120, device="npu", dtype=torch.bfloat16, requires_grad=True)

    def step(recompute: bool = False) -> tuple:
        """Run one normal or checkpointed gate step."""
        if "--forward-only" in sys.argv:
            return gate(hidden)
        logits, scores, indices = checkpoint(gate, hidden, use_reentrant=False) if recompute else gate(hidden)
        loss = (scores * (indices.float() + 1)).sum() + logits.square().mean()
        return (logits, scores, indices, *torch.autograd.grad(loss, (hidden, gate.weight)))

    expected = step()
    torch.npu.synchronize()
    with tempfile.TemporaryDirectory() as temp, torch.npu.stream(torch.npu.Stream()):
        with profiler.profile(detailed_task_names=True) as capture:
            observed = [step(), step(True)]
            capture.step()
        trace = capture.export_chrome_trace(Path(temp) / "trace.json")
        observed.append(step())
        torch.npu.synchronize()
    for result in observed:
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    summary = trace["megaKernelCycleTrace"]
    keys = ("recordCount", "invocationCount", "droppedRecordCount")
    print({key: summary[key] for key in keys})
    assert summary["recordCount"] > 0 and summary["droppedRecordCount"] == 0
    assert summary["invocationCount"] >= (2 if "--forward-only" in sys.argv else 4)
    events = [e["args"] for e in trace["traceEvents"] if e.get("ph") == "X"]
    assert events and all("task_id" in event for event in events)


if __name__ == "__main__":
    main()
