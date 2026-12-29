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
"""Check packed document boundaries and gradients on one NPU."""

import os
from unittest.mock import patch

import torch
import torch_npu

from hyper_multicore.modules.mega_kda import KdaChunkReplayEngine
from tests.torch.mega_kda.cases import compare, inputs_for, make_model, rollout, slice_inputs
from tests.torch.mega_kda.fp64 import PARAMETERS, reference as fp64_reference


def test_mega_kda_packed_training() -> None:
    """Compare equivalent offsets and isolate the suffix across a chunk boundary."""
    device = torch.device("npu", 0)
    torch_npu.npu.set_device(device)
    model = make_model(4, device, lower_bound=None)
    cut = 65
    data = inputs_for((1, 192), 4, device, 427)

    def _evaluate(first: int, **kwargs: object) -> tuple[torch.Tensor, ...]:
        prefix = inputs_for((1, cut), 4, device, first)
        inputs = tuple(torch.cat((a, b[:, cut:]), dim=1).requires_grad_() for a, b in zip(prefix, data))
        output = model(*inputs, **kwargs)
        assert output.shape == inputs[0].shape and output.dtype == torch.bfloat16
        gradients = torch.autograd.grad(output[:, cut:].float().sum(), (*inputs, *model.parameters()))
        assert len(gradients) == 12
        values = tuple(value.detach().cpu() for value in (output, *gradients))
        assert all(value.isfinite().all() for value in values)
        assert values[0][:, cut:].count_nonzero()
        assert all(not grad[:, :cut].count_nonzero() for grad in values[1:7])
        return values

    try:
        with patch.dict(os.environ, HYPER_MEGA_KDA_ALIGN_VARLEN="0"):
            reference = _evaluate(17, cu_seqlens_cpu=(0, cut, 192))
            repeated = _evaluate(17, cu_seqlens=torch.tensor([0, cut, cut, 192], dtype=torch.int32))
            changed = _evaluate(29, cu_seqlens_cpu=(0, cut, 192))
            for index, (expected, actual, modified) in enumerate(zip(reference, repeated, changed)):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if index < 7:
                    torch.testing.assert_close(modified[:, cut:], expected[:, cut:], rtol=0, atol=0)
    finally:
        model.release_resources()


def _check_accuracy(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    """Check this deterministic CP1 fixture against its FP64 reference."""
    value = actual.detach().cpu().double()
    assert value.shape == expected.shape and value.isfinite().all(), name
    assert expected.isfinite().all() and expected.norm() > 0, name
    relative = (value - expected).norm() / expected.norm()
    cosine = torch.nn.functional.cosine_similarity(value.flatten(), expected.flatten(), dim=0)
    # The tighter bound separates FP32 intermediates from early BF16 rounding.
    limit = 0.005 if name in ("output", "q", "k", "v") else 0.01
    assert relative < limit, f"{name}: relative L2 {relative.item():.6%} exceeds the bound of {limit:.2%}"
    assert cosine > 0.9999, f"{name}: cosine similarity {cosine.item():.8f} must exceed 0.9999"


def test_mega_kda_precision() -> None:
    """Compare all trainable inputs with FP64 and replay across both sides of chunk boundaries."""
    device = torch.device("npu", 0)
    torch_npu.npu.set_device(device)
    model = make_model(4, device, lower_bound=None)
    inputs = tuple(x.requires_grad_() for x in inputs_for((192,), 4, device, 427))
    dy = inputs_for((192,), 4, device, 419)[0]
    try:
        parameters = tuple(getattr(model, key) for key in PARAMETERS)
        output = model.train()(*inputs)
        gradients = torch.autograd.grad(output, (*inputs, *parameters), dy)
        expected = fp64_reference((*inputs, *parameters), dy, model.rms_norm_eps, model.scale)
        names = ("output", "q", "k", "v", "decay", "beta", "gate", *PARAMETERS)
        for name, actual, target in zip(names, (output, *gradients), expected, strict=True):
            _check_accuracy(actual, target, name)
        with torch.no_grad():
            engine = KdaChunkReplayEngine(model.eval(), max_slots=1)
            replay = rollout(engine, inputs, 0, (64,))
            assert compare(replay, output, check="training_vs_full_replay")
            for cut in (63, 64, 65, 127, 128, 131):
                engine.pool.reset_slot(0)
                prefix = engine.prefill(*slice_inputs(inputs, 0, cut), slot_id=0)
                suffix = rollout(engine, slice_inputs(inputs, cut, 192), 0, (1, 7, 4, 3))
                assert compare(torch.cat((prefix, suffix)), output, check="training_vs_replay", prompt=cut)
    finally:
        model.release_resources()
