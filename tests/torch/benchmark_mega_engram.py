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
"""Validate and time the full-size Engram projection and gate on one NPU."""
import json
from statistics import median

import torch
import torch_npu

from hyper_multicore.torch.mega_engram import mega_engram
from tests.common.multicore.mega_engram_golden import check_engram_error, engram_reference

_TOKENS = 8192
_WIDTH = 8192
_INNER = 6144
_CHUNKS = (_TOKENS, 2304)
_WARMUP = 5
_PAIRS = 20
_SEED = 880


def _inputs():
    """Reproduce the single-device workload with seven active tokens out of every eight."""
    torch.manual_seed(_SEED)
    torch.npu.manual_seed_all(_SEED)
    embeddings = torch.randn(1, _TOKENS, _INNER, device="npu")
    projection = torch.randn(5 * _WIDTH, _INNER, device="npu") / _INNER**0.5
    hidden = torch.randn(1, _TOKENS, 4, _WIDTH, dtype=torch.bfloat16, device="npu")
    weight = torch.ones(4, _WIDTH, device="npu")
    mask = (torch.arange(_TOKENS, device="npu") % 8 < 7).view(1, _TOKENS)
    inputs = tuple(t.requires_grad_() for t in (embeddings, projection, hidden, weight))
    return inputs, mask, torch.randn_like(hidden)


def _validate(inputs, mask, dy):
    """Both schedules must independently match eager autograd before timing."""
    reference = engram_reference(*inputs, mask)
    expected = (reference.detach(), *torch.autograd.grad(reference, inputs, dy))
    names = ("output", "embeddings", "projection", "hidden", "weight")
    errors = {}
    for chunk in _CHUNKS:
        output = mega_engram(*inputs, mask, chunk_tokens=chunk)
        actual = (output.detach(), *torch.autograd.grad(output, inputs, dy))
        errors[chunk] = {
            name: check_engram_error(result, target, name) for name, result, target in zip(names, actual, expected)
        }
        del actual, output
    return errors


def _measure(inputs, mask, dy, chunk, events):
    """Measure one complete call with events on the caller stream."""
    start, forward, end = events
    start.record()
    output = mega_engram(*inputs, mask, chunk_tokens=chunk)
    forward.record()
    grads = torch.autograd.grad(output, inputs, dy)
    end.record()
    torch.npu.synchronize()
    del grads
    return [start.elapsed_time(forward), forward.elapsed_time(end), start.elapsed_time(end)]


def main() -> None:
    """Print per-pair event times and independent reference errors as JSON."""
    inputs, mask, dy = _inputs()
    errors = _validate(inputs, mask, dy)
    events = [torch.npu.Event(enable_timing=True) for _ in range(3)]
    samples = {chunk: [] for chunk in _CHUNKS}
    for pair in range(_WARMUP + _PAIRS):
        for chunk in _CHUNKS if pair % 2 == 0 else reversed(_CHUNKS):
            times = _measure(inputs, mask, dy, chunk, events)
            if pair >= _WARMUP:
                samples[chunk].append(times)
    medians = {chunk: list(map(median, zip(*rows))) for chunk, rows in samples.items()}
    serial, tiled = _CHUNKS
    result = {
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "seed": _SEED,
        "tokens": _TOKENS,
        "width": _WIDTH,
        "inner": _INNER,
        "active": mask.float().mean().item(),
        "warmup_pairs": _WARMUP,
        "measured_pairs": _PAIRS,
        "columns": ["forward_ms", "backward_ms", "total_ms"],
        "relative_l2_vs_eager": errors,
        "medians": medians,
        "total_reduction_pct": 100 * (1 - medians[tiled][2] / medians[serial][2]),
        "samples": samples,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
