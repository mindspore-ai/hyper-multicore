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
"""Numerical isolation of packed documents and unused Decode key rows."""
import os
from unittest.mock import patch

import torch
import torch_npu

from cases import KdaChunkReplayEngine, inputs_for, make_model, rollout, slice_inputs


def check_packed(device: torch.device, bound: float | None) -> None:
    """Vary the prefix and check the next document for cross-boundary leakage."""
    model = make_model(4, device, lower_bound=bound)
    try:
        for cut in (1, 13, 15, 16, 17, 25, 40, 57, 63):
            batch = inputs_for((128,), 4, device, 5901)
            previous = None
            for seed in (1, 2):
                prefix = inputs_for((cut,), 4, device, seed)
                xs = [torch.cat((a, b[cut:])).requires_grad_() for a, b in zip(prefix, batch)]
                if cut in (25, 40, 57):
                    # Saturate the decay so a reference across the cut would
                    # exceed the exponent clamp in one of the two directions.
                    with torch.no_grad():
                        xs[3].fill_(64.)
                y = model(*xs, cu_seqlens=[0, cut, 128])
                gradients = torch.autograd.grad(y[cut:].float().sum(), xs)
                assert all(torch.count_nonzero(g[:cut]).item() == 0 for g in gradients), (bound, cut)
                values = [t[cut:].detach() for t in (y, *gradients)]
                assert all(t.isfinite().all() for t in values)
                if previous is not None:
                    assert all(torch.equal(a, b) for a, b in zip(previous, values)), (bound, cut)
                previous = values
        print("PASS document isolation", bound, flush=True)
    finally:
        model.release_resources()


def check_append_tail(engine: KdaChunkReplayEngine, inputs: tuple[torch.Tensor, ...]) -> None:
    """Poison only inactive rows after prefill, before appending inside a diagonal tile."""
    keys = engine.pool.chunk_cache[0, :, -16 * 128:].view(-1, 16, 128)
    for length, append in ((1, 1), (7, 2), (10, 2), (14, 2), (17, 7), (33, 8), (61, 2)):
        used = length % 16
        reference = None
        for sentinel in (0., float("nan"), float("inf"), -float("inf")):
            engine.pool.reset_slot(0)
            rollout(engine, slice_inputs(inputs, 0, length), 0, (length,))
            history = keys[:, :used].cpu().clone()
            assert history.isfinite().all() and history.count_nonzero(), length
            keys[:, used:].fill_(sentinel)
            end = length + append
            step = rollout(engine, slice_inputs(inputs, length, end), 0, (append,))
            actual = keys.cpu()
            assert torch.equal(actual[:, :used], history), (length, sentinel)
            assert actual.isfinite().all() and not actual[:, used + append:].count_nonzero(), (length, sentinel)
            suffix = rollout(engine, slice_inputs(inputs, end, 65), 0, (3, 1, 7))
            output = torch.cat((step, suffix)).cpu()
            assert output.isfinite().all(), (length, sentinel)
            if reference is None:
                reference = output
            else:
                assert torch.equal(output.view(torch.int16), reference.view(torch.int16)), (length, sentinel)
    print("PASS Decode append preserves history and clears invalid rows", flush=True)


@torch.no_grad()
def check_decode(device: torch.device) -> None:
    """Verify that inactive rows cannot contaminate subsequent appends."""
    core = make_model(4, device).eval()
    try:
        engine = KdaChunkReplayEngine(core, max_slots=1)
        inputs = inputs_for((65,), 4, device, 850)
        for length in (1, 15, 16, 17, 63):
            expected = None
            for sentinel in (0., 42., float("nan")):
                engine.pool.reset_slot(0)
                # Last 16 x 128 FP32 elements are CC_OFF_KRHS_DIAG.
                engine.pool.chunk_cache[0, :, -16 * 128:].fill_(sentinel)
                prefix = rollout(engine, slice_inputs(inputs, 0, length), 0, (length,))
                suffix = rollout(engine, slice_inputs(inputs, length, 65), 0, (1, 7, 3))
                actual = torch.cat((prefix, suffix))
                assert torch.isfinite(actual).all(), (length, sentinel)
                if expected is not None:
                    assert torch.equal(actual, expected), (length, sentinel)
                expected = actual
        print("PASS unused Decode rows", flush=True)
        check_append_tail(engine, inputs)
    finally:
        core.release_resources()


if __name__ == "__main__":
    dev = torch.device("npu", 0)
    torch_npu.npu.set_device(dev)
    check_decode(dev)
    with patch.dict(os.environ, HYPER_MEGA_KDA_ALIGN_VARLEN="0"):
        for lower in (-5.5, -5., -6., 0., None):
            check_packed(dev, lower)
