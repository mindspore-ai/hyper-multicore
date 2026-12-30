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
"""NPU regressions for mHC numerics, concurrent invocations and diagnostics."""

import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401  # pylint: disable=unused-import

from hyper_multicore.diagnostics import dumper, profiler
from hyper_multicore.modules.mega_mhc.function import _hyper_mega_mhc_forward
from hyper_multicore.modules.mega_mhc_grad.function import hyper_mega_mhc_grad


def _make_case(seed: int) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Make two reproducible, distinct cases that share an LRU plan key."""
    torch.manual_seed(seed)
    device = torch.device("npu", torch.npu.current_device())
    tokens, hidden = 256, 512
    inputs = (
        torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16),
        torch.randn(tokens, 4, hidden, device=device, dtype=torch.bfloat16),
        torch.sigmoid(torch.randn(tokens, 4, device=device)),
        2 * torch.sigmoid(torch.randn(tokens, 4, device=device)),
        torch.softmax(torch.randn(tokens, 4, 4, device=device), dim=-1),
        torch.randn(24, 4 * hidden, device=device) / (4 * hidden) ** 0.5,
        torch.ones(3, device=device),
        torch.zeros(24, device=device),
        torch.ones(hidden, device=device, dtype=torch.bfloat16),
    )
    gradients = tuple(torch.randn_like(inputs[index]) * 0.1 for index in (1, 2, 3, 4, 0))
    return inputs, gradients


def _run_case(inputs: tuple[torch.Tensor, ...], gradients: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """Run paired forward/backward calls without a host or device synchronize."""
    outputs, cache = _hyper_mega_mhc_forward(*inputs, need_backward=True)
    grad_outputs = hyper_mega_mhc_grad(*gradients, *inputs, cache)
    return (*outputs, *grad_outputs)


def test_forward_epsilons_on_zero_rows() -> None:
    """Check both FLOAT attributes on zero rows, where each epsilon is directly observable."""
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    inputs, gradients = _make_case(42)
    zero_rows = slice(-32, None)
    previous_output, residual = inputs[:2]
    previous_output[zero_rows].zero_()
    residual[zero_rows].zero_()
    hc_eps, norm_eps = 1e-4, 1e-5
    outputs, cache = _hyper_mega_mhc_forward(*inputs, hc_eps=hc_eps, norm_eps=norm_eps, need_backward=True)

    # Zero residuals have zero mean square and, with the fixture's zero bias, zero pre-mix logits.
    inv_rms = cache.inv_rms.flatten()[zero_rows]
    pre_mix = outputs[1][zero_rows]
    torch.testing.assert_close(inv_rms, torch.full_like(inv_rms, norm_eps ** -0.5), rtol=1e-5, atol=0)
    torch.testing.assert_close(pre_mix, torch.full_like(pre_mix, 0.5 + hc_eps), rtol=0, atol=1e-6)
    assert all(torch.isfinite(value).all() for value in outputs)
    grad_outputs = hyper_mega_mhc_grad(*gradients, *inputs, cache, hc_eps=hc_eps)
    assert all(torch.isfinite(value).all() for value in grad_outputs)


def test_same_shape_multistream_forward_backward() -> None:
    """Compare concurrent invocations to serial native executions, not a performance golden."""
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    with torch.no_grad():
        cases = (_make_case(17), _make_case(23))
        # Warm both LRU plans on the default stream before testing counter isolation.
        expected = tuple(_run_case(*case) for case in cases)
        torch.npu.synchronize()
        default_stream = torch.npu.current_stream()
        streams = (torch.npu.Stream(), torch.npu.Stream())
        for stream in streams:
            stream.wait_stream(default_stream)
        pending = []
        for _ in range(4):
            for index, stream in enumerate(streams):
                with torch.npu.stream(stream):
                    pending.append((index, _run_case(*cases[index])))
        for stream in streams:
            stream.synchronize()
        for index, outputs in pending:
            for actual, serial in zip(outputs, expected[index]):
                torch.testing.assert_close(actual, serial, rtol=3e-3, atol=3e-3)


def _check_dump_inputs(manifest_path: Path, expected: dict[str, torch.Tensor], level: dumper.DumpLevel) -> None:
    """Compare each captured input to its source range in both native directions."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schemaVersion"] == 5
    assert manifest["level"] == level.value
    assert {item["direction"] for item in manifest["invocations"]} == {"forward", "backward"}
    for invocation in manifest["invocations"]:
        metadata = (invocation["tensors"] if level is dumper.DumpLevel.KERNEL else
                    [tensor for task in invocation["tasks"] for tensor in task["tensors"]])
        assert metadata, f"missing {invocation['direction']} snapshots"
        for tensor in metadata:
            payload = torch.load(manifest_path.parent / tensor["file"], weights_only=True)
            reference = expected[tensor["name"]].detach().cpu().reshape(-1)
            start = tensor.get("sourceOffsetBytes", 0) // payload.element_size()
            torch.testing.assert_close(
                payload.reshape(-1), reference[start:start + payload.numel()], rtol=0, atol=0,
            )


def test_diagnostics_forward_backward(tmp_path: Path) -> None:
    """Exercise the public profiler and dumper on the same forward/backward plans."""
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    with torch.no_grad():
        inputs, gradients = _make_case(31)
        expected = _run_case(inputs, gradients)
        torch.npu.synchronize()
        with profiler.profile() as capture:
            actual = _run_case(inputs, gradients)
        trace = capture.export_chrome_trace(tmp_path / "trace.json")
        invocations = trace["megaKernelCycleTrace"]["invocations"]
        assert {item["direction"] for item in invocations} == {"forward", "backward"}
        assert trace["megaKernelCycleTrace"]["droppedRecordCount"] == 0
        assert trace["megaKernelCycleTrace"]["recordCount"] > 0
        for output, reference in zip(actual, expected):
            torch.testing.assert_close(output, reference, rtol=3e-3, atol=3e-3)
        for level in dumper.DumpLevel:
            options = {"io": "input"} if level is dumper.DumpLevel.TASK else {}
            config = dumper.DumpConfig(
                tmp_path / level.value, level=level, tensor_names=("previous_output", "residual"), **options,
            )
            with dumper.dump(config) as session:
                actual = _run_case(inputs, gradients)
            for output, reference in zip(actual, expected):
                torch.testing.assert_close(output, reference, rtol=3e-3, atol=3e-3)
            manifest, = session.last_manifest_paths
            _check_dump_inputs(manifest, {"previous_output": inputs[0], "residual": inputs[1]}, level)
