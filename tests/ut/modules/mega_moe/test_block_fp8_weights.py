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
"""Block FP8 weight storage and refresh across autograd phases."""
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts
from hyper_multicore.modules.mega_moe.backends.mxfp8 import fx
from hyper_multicore.modules.mega_moe.backends.mxfp8.autograd import MXFP8ForwardState, execute_mxfp8_experts
from hyper_multicore.modules.mega_moe.backends.mxfp8.backend import prepare_weights
from hyper_multicore.modules.mega_moe.backends.mxfp8.fx import _operands, _quantize
from hyper_multicore.modules.mega_moe.backends.mxfp8.weights import MXFP8ExpertWeightBinding


@pytest.mark.parametrize("flatten", [False, True])
def test_block_fp8_single_payload_and_backward_refresh(flatten):
    """The two scale grids share qdata and a new gather replaces both operands."""
    shapes = ((2, 64, 256), (2, 128, 64))
    roots = [torch.nn.Parameter(torch.ones((e * m, n) if flatten else (e, m, n), dtype=torch.bfloat16))
             for e, m, n in shapes]
    for root, (e, m, n) in zip(roots, shapes):
        root.qdata = torch.ones_like(root, dtype=torch.float8_e4m3fn)
        root.scale2 = torch.full((e, m // 64, n, 2), 127, dtype=torch.uint8)
        root.scale1 = torch.full((e, m, n // 64, 2), 128, dtype=torch.uint8)
        if flatten:
            root.scale1 = root.scale1.flatten(0, 1)
            root.scale2 = root.scale2.flatten(0, 1)
        binding = MXFP8ExpertWeightBinding(root, (e, m, n), block_fp8=True)
        assert binding.resolve("forward").col_data.data_ptr() == binding.resolve("backward").row_data.data_ptr()
        del root.scale1

    class Execution:
        """Check the physical buffers passed to each launch."""

        def forward(self, hidden: torch.Tensor, route: Any, probs: torch.Tensor, up: Any, down: Any,
                    retain: bool, shared: Any) -> MXFP8ForwardState:
            """Check forward column scales and shared data storage."""
            del route, probs, shared
            assert retain
            for operand, root, (e, m, n) in zip((up, down), roots, shapes):
                assert operand.col_data.data_ptr() == root.qdata.data_ptr()
                assert operand.col_scale.data_ptr() == root.scale2.data_ptr()
                assert operand.col_scale.shape == (e, m // 64, n, 2)
            return MXFP8ForwardState(hidden.clone(), (), None)

        def backward(self, grad: torch.Tensor, saved: tuple, metadata: Any, up: Any, down: Any, shared: Any) -> tuple:
            """Check refreshed row scales on the current root."""
            del saved, metadata, shared
            for operand, root, (e, m, n) in zip((up, down), roots, shapes):
                assert operand.row_data.data_ptr() == root.qdata.data_ptr()
                assert operand.row_scale.data_ptr() == root.scale1.data_ptr()
                assert operand.row_scale.shape == (e, m, n // 64, 2)
            return grad, None, torch.ones(shapes[0]), torch.ones(shapes[1]), None

    x = torch.ones((2, 64), requires_grad=True)
    layer = SimpleNamespace(local_experts=2, hidden_size=64, intermediate_size=128, precision="block_fp8")
    y = execute_mxfp8_experts(x, None, torch.ones(2, 1), prepare_weights(layer, roots, x), Execution())
    for root, (e, m, n) in zip(roots, shapes):
        del root.scale2
        root.qdata = torch.zeros_like(root.qdata)
        root.scale1 = torch.zeros(e, m, n // 64, 2, dtype=torch.uint8)
    y.sum().backward()
    for root in roots:
        torch.testing.assert_close(root.grad, torch.ones_like(root))


def test_block_fp8_rejects_swapped_scale_grids_and_dual_axis_payloads():
    """A same-size packed grid for the other contraction is not interchangeable."""
    shape = (2, 64, 128)
    root = torch.empty(shape, dtype=torch.bfloat16)
    root.col_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.row_scale = torch.empty((2, 64, 2, 2), dtype=torch.uint8)
    binding = MXFP8ExpertWeightBinding(root, shape, block_fp8=True)
    with pytest.raises(ValueError, match="missing required col"):
        binding.resolve("forward")
    root.qdata = root.col_data
    root.scale2 = root.row_scale
    with pytest.raises(ValueError, match="col scale"):
        binding.resolve("forward")
    root.qdata = root.qdata.view(2, 128, 64)
    with pytest.raises(ValueError, match="qdata must match EIO"):
        binding.resolve("forward")


def test_block_fp8_fx_quantization_keeps_logical_weights_intact():
    """Quantize the contiguous EIO view and select the matching grid for each contraction."""
    weight = torch.randn(2, 128, 64, dtype=torch.bfloat16, requires_grad=True).mT
    data = torch.empty(2, 64, 128, dtype=torch.int8)
    row = torch.empty(2, 64, 2, 2, dtype=torch.uint8)
    col = torch.empty(2, 1, 128, 2, dtype=torch.uint8)
    with patch.object(fx, "torch_npu") as npu:
        npu.npu_dynamic_block_mx_quant.return_value = data, row, col
        root = _quantize(weight)
        source, = npu.npu_dynamic_block_mx_quant.call_args.args
        assert source.is_contiguous() and not source.requires_grad
        torch.testing.assert_close(source, weight)
    assert not hasattr(weight, "qdata")
    forward, = _operands((root,), "forward")
    backward, = _operands((root,), "backward")
    assert forward.col_data.data_ptr() == backward.row_data.data_ptr() == data.data_ptr()
    assert forward.col_scale.data_ptr() == col.data_ptr()
    assert backward.row_scale.data_ptr() == row.data_ptr()


def test_block_fp8_rejects_shared_experts_and_unsupported_fx_routing():
    """Reject unsupported configurations before allocating execution resources."""
    with pytest.raises(ValueError, match="routed experts only"):
        MegaMoeExperts(precision="block_fp8", hidden_size=64, intermediate_size=64,
                       num_experts=2, top_k=1, shared_intermediate_size=64)
    for before, planner in ((False, None), (True, object())):
        executor = SimpleNamespace(apply_probs_before_fc2=before, _planner=planner)
        with pytest.raises(ValueError, match="pre-FC2"):
            fx.forward_fx(executor, None, None, None, ())
