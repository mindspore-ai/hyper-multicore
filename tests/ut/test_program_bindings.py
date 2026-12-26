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
"""Program-local Host lookup, diagnostic labels and dynamic grouping."""

# pylint: disable=protected-access
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hyper_multicore import runtime
from hyper_multicore.diagnostics.profiler import cycle_trace
from hyper_multicore.scheduler import EVENT_INVALID_ID
from tests.common.native_sources import native_source


def test_program_lookup_and_record_ownership():
    """The same opcode can have a different name, owner and target in a second program."""
    entries = {
        "One": (("arch22",), {"Read": (1, 7, "worker")}),
        "Two": (("arch35",), {"Write": (2, 7, "provider")}),
    }
    with patch.object(runtime, "_TASKS", entries):
        assert runtime.task_binding("One", "Read", target="arch22") == (1, 7)
        with pytest.raises(ValueError, match="unavailable"):
            runtime.task_binding("One", "Read", target="arch35")
        with pytest.raises(ValueError, match="Unknown task"):
            runtime.task_binding("Two", "Read")
        for entry, name, count in (("One", "Read", 2), ("Two", "Write", 1)):
            task = SimpleNamespace(task_type=7, dependent_event=EVENT_INVALID_ID, trigger_event=1)
            cfg = SimpleNamespace(task_num=1, all_tasks=[task], task_index_num=(0, 0, 0),
                                  cube_task_indices=[], vector_task_indices=[], mix_task_indices=[])
            metadata = SimpleNamespace(kernel_name=entry, task_stage_ids={}, task_stage_names={}, stage_names={},
                                       owner_label="group")
            profile = cycle_trace._configure_trace_metadata(cfg, metadata)
            assert profile.stage_names[task.profile_desc_id] == name
            assert profile.task_stage_names[0] == name
            completion = {item.opcode: item.completion for item in runtime.program_tasks(entry)}
            assert cycle_trace._records_for_task(task, completion) == count
            task.trigger_event = EVENT_INVALID_ID
            assert cycle_trace._records_for_task(task, completion) == 1


@pytest.mark.parametrize("sizes", [(0, 0), (16, 0), (0, 17), (8, 9), (1, 63), (47, 17)])
def test_grouped_peer_host_plan(tmp_path, sizes):
    """Run the actual autograd wrapper with a CPU stand-in for the mixed kernel and transport."""
    source = native_source(Path("sdk/examples/peer_linear/python/torch/peer_linear.py"), tmp_path)
    client = runpy.run_path(str(source))
    entries = {"SdkPeerLinear": (("arch22", "arch35"), {
        "Projection": (1, 1, "worker"), "Activation": (2, 2, "worker"), "ActivationGrad": (2, 3, "worker"),
    })}

    def _kernel(packed, queue):
        """Evaluate packed tiles independently of the NPU."""
        assert packed.shape == (sum((n + 15) // 16 for n in sizes), 512)
        assert queue.tolist() == [[1, queue[0, 1].item(), queue[0, 1].item()]] * len(packed)
        lhs, rhs = packed.float().view(-1, 2, 16, 16).unbind(1)
        output = lhs @ rhs.transpose(1, 2)
        y = (output + 1).square() if queue[0, 1] == 2 else 2 * (output + 1)
        return torch.stack((output, y), dim=1)

    x = (torch.arange(sum(sizes) * 16).reshape(-1, 16) % 5 - 2).half().requires_grad_()
    weight = torch.stack([torch.eye(16), -torch.eye(16)]).half().requires_grad_()
    ref_x, ref_weight = x.detach().float().requires_grad_(), weight.detach().float().requires_grad_()
    expected = torch.cat([(group @ w + 1).square() for group, w in zip(ref_x.split(sizes), ref_weight)])
    expected.sum().backward()
    op = client["_PeerLinear"]
    with patch.object(runtime, "_TASKS", entries), patch.dict(op.forward.__globals__, {
            "load_native": lambda: None, "_exchange": lambda tensor, *_: tensor}), \
            patch.object(torch.ops.hyper_multicore, "sdk_peer_linear", _kernel, create=True):
        actual = op.apply(x, weight, None, "push", sizes, None, None)
        actual.sum().backward()
    for result, reference in ((actual, expected), (x.grad, ref_x.grad), (weight.grad, ref_weight.grad)):
        torch.testing.assert_close(result.float(), reference, rtol=0, atol=0)
