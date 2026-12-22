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
"""Check BF16 Push activation replay descriptors and invocation lifetime."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from hyper_multicore.experimental import MergedOutput
from hyper_multicore.modules.mega_moe.backends.bf16 import resources, selective
from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts, _build_task_values
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec


def _config():
    return MegaMoeSpec(local_num_tokens=8192, hidden_size=8192, intermediate_size=3072, num_experts=128,
                       top_k=13, initial_capacity_factor=1.25, receive_capacity=133120, ep_size=128,
                       ep_group=None, rank_id=0, num_cube_cores=24, auto_tokens=True, schedule_tokens=8192,
                       apply_probs_before_fc2=True)


@pytest.mark.parametrize("local_count", [1, 2])
def test_termination_and_isolation(local_count):
    """All activation tasks must finish before completion, with unchanged backward edges."""
    spec = replace(_config(), num_experts=128 * local_count)
    args = dict(replica_pipeline=local_count == 2, reserve_merge_workers=local_count == 2)
    normal, _, grad, _ = _build_runtime_artifacts(spec, **args)
    assert normal.get_op("down_proj") and normal.get_op("combine")
    real = torch.ones((2, 8), dtype=torch.bfloat16)
    sample = selective.MergedOutput.record(real)

    def route():
        graph, config, back, _ = _build_runtime_artifacts(spec, activation_only=True, **args)
        assert [op.name for op in back.topological_sort()] == [op.name for op in grad.topological_sort()]
        assert [op.name for op in graph.topological_sort()] == ["dispatch", "up_proj", "swiglu"]
        terminal = _build_task_values(spec).all_event_num
        assert config.all_tasks[config.task_num].dependent_event == terminal
        producers = sum(config.all_tasks[i].trigger_event == terminal for i in range(config.task_num))
        assert config.all_event_num_triggers[terminal] == producers == graph.get_op("activation").task_num
        selective.replay_output(2, 8, real)

    seen = []
    assert sample.replay(route, lambda: seen.append(1)).data_ptr() == real.data_ptr()
    assert seen == [1] and selective.current_replay() is None
    with pytest.raises(RuntimeError, match="repeated"):
        sample.replay(route, lambda: None)


def test_output_lifetime_check():
    """Reject changed storage and clear state if checkpoint recomputation exits early."""
    real = torch.ones((2, 8), dtype=torch.bfloat16)
    sample = selective.MergedOutput.record(real)
    real.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        sample.replay(lambda: None, lambda: None)
    clean = selective.MergedOutput.record(real)
    with pytest.raises(ValueError, match="shape"):
        clean.replay(lambda: selective.replay_output(2, 5, real), lambda: None)
    assert selective.current_replay() is None


def test_no_unweighted_or_pull_replay():
    """Unsupported routes must reject a selective plan before native dispatch."""
    for spec in [replace(_config(), apply_probs_before_fc2=False), replace(_config(), dispatch_mode="pull")]:
        sample = selective.MergedOutput.record(torch.zeros((2, 8), dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="pre-FC2"):
            sample.replay(lambda: _build_runtime_artifacts(spec, activation_only=True), lambda: None)
        assert selective.current_replay() is None


def test_plan_cache_separates_activation_only(monkeypatch):
    """A replay for the same token bucket must never replace the ordinary training plan."""
    owner = object.__new__(resources.BF16Resources)
    owner.spec = _config()
    owner._plans = {}
    owner._token_capacity = 8192
    monkeypatch.setattr(owner, "route_spec", lambda _: owner.spec)
    monkeypatch.setattr(resources, "build_mega_moe_plan",
                        lambda spec, device, **options: SimpleNamespace(spec=spec, options=options))
    ordinary = owner.plan_for_tokens(8192, "cpu")
    output = torch.zeros((2, 8), dtype=torch.bfloat16)

    def route():
        plan = owner.plan_for_tokens(8192, "cpu")
        assert plan is not ordinary and plan.options["activation_only"]
        return selective.replay_output(2, 8, output)

    for _ in range(2):
        MergedOutput.record(output).replay(route, lambda: output)
        assert owner.plan_for_tokens(8192, "cpu") is ordinary
    assert len(owner._plans) == 2


def test_abort_or_unrestored_swap():
    """Reject a missing alias and clean context even on checkpoint early stop."""
    output = torch.zeros((2, 8), dtype=torch.bfloat16)
    record = MergedOutput.record(output)
    with torch.no_grad(), pytest.raises(RuntimeError, match="grad-enabled"):
        record.replay(lambda: output, lambda: output)

    def stop():
        raise LookupError("early stop")

    with pytest.raises(LookupError, match="early stop"):
        record.replay(stop, lambda: output)
    assert selective.current_replay() is None
    with pytest.raises(RuntimeError, match="repeated"):
        record.replay(stop, lambda: output)
    record = MergedOutput.record(output)
    output.untyped_storage().resize_(0)
    with pytest.raises(RuntimeError, match="restored"):
        record.replay(stop, lambda: output)


@pytest.mark.parametrize("early_stop", [True, False])
def test_non_reentrant_checkpoint(early_stop):
    """Exercise PyTorch saved tensors and early-stop unwinding with a CPU stand-in."""
    owner = torch.nn.Identity()
    saved = []
    calls = []

    def block(x):
        def routed():
            selective.bind_invocation(owner)
            calls.append(selective.current_replay() is not None)
            y = x * x
            if selective.current_replay() is not None:
                return selective.replay_output(2, 4, y)
            return y

        def shared():
            return x * (x + 1)

        if saved:
            return saved[0].replay(routed, shared)
        output, record = MergedOutput.capture(routed, shared)
        saved.append(record)
        return output

    value = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4).requires_grad_()
    with set_checkpoint_early_stop(early_stop):
        result = checkpoint(block, value, use_reentrant=False)
    assert torch.equal(result, 2 * value.square() + value)
    result.sum().backward()
    assert torch.equal(value.grad, 4 * value + 1)
    assert calls == [False, True]
    assert saved[0].invocation is None and selective.current_replay() is None
