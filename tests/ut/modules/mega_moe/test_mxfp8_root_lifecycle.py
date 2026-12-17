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
"""Backward must resolve freshly gathered physical storage on the original root."""
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock
import weakref

import pytest
import torch

from hyper_multicore.modules.mega_moe.backends.mxfp8 import autograd
from hyper_multicore.modules.mega_moe.backends.mxfp8.autograd import MXFP8ForwardState, execute_mxfp8_experts
from hyper_multicore.modules.mega_moe.backends.mxfp8.backend import prepare_weights
from hyper_multicore.modules.mega_moe.backends.mxfp8.weights import MXFP8ExpertWeightBinding


def physical(root, shape):
    """Attach packed row and column weights to the logical root."""
    e, m, n = shape
    root.col_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.col_scale = torch.empty((e, m // 64, n, 2), dtype=torch.uint8)
    root.row_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.row_scale = torch.empty((e, m, n // 64, 2), dtype=torch.uint8)


def test_missing_backward_storage_reports_required_axis():
    """Report the missing row axis when resolving backward weights."""
    shape = (1, 64, 128)
    root = torch.empty(shape, dtype=torch.bfloat16)
    physical(root, shape)
    del root.row_data
    binding = MXFP8ExpertWeightBinding(root, shape)
    binding.resolve('forward')
    with pytest.raises(ValueError, match='missing required row data/scale'):
        binding.resolve('backward')


class _LogicalWeight(torch.Tensor):
    """Expose parameter metadata while physical MX weights live on separate tensors."""

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise NotImplementedError(func)


@pytest.mark.parametrize('overlap', [None, 'logical_weight', 'physical_data', 'physical_scale', 'destination'])
def test_framework_destinations_with_logical_weight_wrappers(overlap):
    """Accept storage-less roots and reject aliased weight or destination buffers."""
    shape = (1, 64, 64)
    destinations = torch.empty((2, *shape), dtype=torch.float32).unbind()
    # pylint: disable-next=protected-access
    logical = torch.Tensor._make_wrapper_subclass(_LogicalWeight, shape, dtype=torch.bfloat16, device='cpu')
    plain = torch.empty(shape, dtype=torch.bfloat16)
    if overlap == 'logical_weight':
        plain = destinations[1].view(torch.bfloat16)[..., :64]
    for root in (logical, plain):
        physical(root, shape)
    if overlap == 'physical_data':
        logical.row_data = destinations[0].view(torch.float8_e4m3fn).flatten()[:logical.numel()].view(shape)
    if overlap == 'physical_scale':
        logical.row_scale = destinations[0].view(torch.uint8).flatten()[:128].view(1, 64, 1, 2)
    if overlap == 'destination':
        destinations = (destinations[0], destinations[0])

    bindings = tuple(MXFP8ExpertWeightBinding(root, shape) for root in (logical, plain))
    ctx = SimpleNamespace(weight1=bindings[0], weight2=bindings[1], shared_weights=None,
                          routed_up_restore=None, saved_tensors=(), direct_weight_grad=True,
                          weight_grad_buffers=lambda _: (destinations, 0, lambda: None))
    if overlap:
        with pytest.raises(ValueError, match='must not overlap'):
            autograd._prepare_backward(ctx)  # pylint: disable=protected-access
    else:
        *_, replay, external, _ = autograd._prepare_backward(ctx)  # pylint: disable=protected-access
        assert external[0] is destinations
        assert replay['weight_grad_destinations'] is destinations


@pytest.mark.parametrize("row_only", [True, False])
def test_fresh_physical_root_in_backward_and_no_grad_retention(row_only):
    """Verify phase-local physical weights and inference lifetime."""
    shapes = ((1, 64, 128), (1, 64, 64))
    roots = [torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16)) for shape in shapes]
    for root, shape in zip(roots, shapes):
        physical(root, shape)
    x = torch.ones((4, 64), dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones((4, 1), requires_grad=True)

    class Execution:
        """Record which physical parameters each phase consumes."""
        def forward(self, hidden, route, probabilities, w1, w2, retained, shared):
            """Record the forward weight and retain the requested state."""
            del route, probabilities, w2
            assert shared is None
            self.retained = retained
            assert w1.col_data.data_ptr() == roots[0].col_data.data_ptr()
            assert w1.row_data is None
            self.forward_view = weakref.ref(w1.col_data)
            return MXFP8ForwardState(hidden.clone(), (), None)

        def backward(self, grad, saved, metadata, w1, w2, shared):
            """Check that backward consumes the newly materialized weights."""
            del saved, metadata
            assert shared is None
            for weight, root in zip((w1, w2), roots):
                assert weight.row_data.data_ptr() == root.row_data.data_ptr()
                assert weight.row_scale.data_ptr() == root.row_scale.data_ptr()
                assert weight.col_data is None and weight.col_scale is None
            return grad, torch.zeros_like(probs), *(torch.zeros_like(root) for root in roots), None

    layer = SimpleNamespace(local_experts=1, hidden_size=64, intermediate_size=64)
    execution = Execution()
    y = execute_mxfp8_experts(x, None, probs, prepare_weights(layer, roots, x), execution)
    assert execution.retained
    assert execution.forward_view() is None
    for root, shape in zip(roots, shapes):
        physical(root, shape)
        if row_only:
            root.col_data = root.col_scale = None
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    assert all(torch.equal(root.grad, torch.zeros_like(root)) for root in roots)
    for root, shape in zip(roots, shapes):
        physical(root, shape)
        root.row_data = root.row_scale = None
    with torch.no_grad():
        execute_mxfp8_experts(x, None, probs, prepare_weights(layer, roots, x), execution)
    assert not execution.retained


def test_routed_up_offload_restores_only_the_saved_gmm1_output():
    """Restore up before execution and keep other autograd saves on their normal path."""
    shapes = ((1, 64, 128), (1, 64, 64))
    roots = tuple(torch.empty(shape, dtype=torch.bfloat16) for shape in shapes)
    for root, shape in zip(roots, shapes):
        physical(root, shape)
    x = torch.ones((4, 64), dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones((4, 1), requires_grad=True)
    up = torch.full((4, 128), 3, dtype=torch.bfloat16)
    neighbor = torch.full_like(up, 4)
    restored = up.clone()
    offloaded = []
    restores = []

    def offload(tensor):
        offloaded.append(tensor)

        def restore():
            restores.append(True)
            return restored

        return restore

    class Execution:
        """Emit enough saved state to distinguish up from another equal-shaped activation."""

        def forward(self, hidden, *args):
            """Save two distinct activations with identical layouts."""
            del args
            return MXFP8ForwardState(hidden.clone(), (neighbor, up), None, routed_up=up)

        def backward(self, grad, saved, *args):
            """Consume only the restored copy of up."""
            del args
            assert saved[0] is neighbor
            assert saved[1] is restored
            return grad, torch.zeros_like(probs), None, None, None

    layer = SimpleNamespace(local_experts=1, hidden_size=64, intermediate_size=64)
    execution = Execution()
    y = execute_mxfp8_experts(x, None, probs, prepare_weights(layer, roots, x), execution, routed_up_offload=offload)
    assert len(offloaded) == 1 and offloaded[0] is up
    assert y.grad_fn.saved_tensors[1] is None
    y.sum().backward(retain_graph=True)
    y.sum().backward()
    assert restores == [True]
    assert torch.equal(x.grad, torch.full_like(x, 2))
    with torch.no_grad():
        execute_mxfp8_experts(x, None, probs, prepare_weights(layer, roots, x), execution, routed_up_offload=offload)
    assert len(offloaded) == 1


@pytest.mark.parametrize("failure", ["weight_axis", "restore"])
def test_framework_preparation_failure_releases_graph(failure):
    """Local preparation errors prevent launch and invalidate the failed graph."""
    shape = (1, 64, 64)
    roots = (torch.zeros(1, 64, 128, dtype=torch.bfloat16), torch.zeros(shape, dtype=torch.bfloat16))
    for root in roots:
        physical(root, root.shape)
    x = torch.ones((4, 64), dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones((4, 1), requires_grad=True)
    workspace = Mock()
    up = x.detach().clone()
    restore = Mock(side_effect=RuntimeError("injected GMM1 restore failure"))
    execution = SimpleNamespace(
        forward=Mock(return_value=MXFP8ForwardState(x.detach().clone(), (up,), None, workspace, up)),
        backward=Mock(side_effect=AssertionError("preparation must stop before native backward")),
    )
    layer = SimpleNamespace(local_experts=1, hidden_size=64, intermediate_size=64)
    result = execute_mxfp8_experts(x, None, probs, prepare_weights(layer, roots, x), execution,
                                  routed_up_offload=lambda _: restore)
    if failure == "weight_axis":
        del roots[0].row_data
        error, message = ValueError, "missing required row data/scale"
    else:
        error, message = RuntimeError, "injected GMM1 restore failure"
    with pytest.raises(error, match=message):
        result.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="backward already failed for this output"):
        result.sum().backward(retain_graph=True)
    assert restore.call_count == int(failure == "restore")
    execution.backward.assert_not_called()
    workspace.release_graph.assert_called_once()


@pytest.mark.parametrize("failure", ["shared_forward", "saved_tensors"])
def test_framework_preparation_releases_graph_on_shared_replay_or_saved_tensor_errors(failure):
    """Apply the same pre-submit checks and cleanup to other preparation errors."""
    context = Mock(routed_up_restore=None, backward_failed=False)
    context.execution.resources.spec.recompute.shared = "full"
    context.shared_weights = Mock(), Mock()
    error = ValueError(f"missing {failure}")
    if failure == "shared_forward":
        context.shared_weights[0].resolve.side_effect = [None, error]
    else:
        type(context).saved_tensors = PropertyMock(side_effect=error)

    with pytest.raises(ValueError, match=f"missing {failure}"):
        autograd._MXFP8ExpertsFunction.backward(context, torch.ones(4))  # pylint: disable=protected-access
    context.weight_grad_buffers.assert_not_called()
    context.execution.backward.assert_not_called()
    context.workspace.release_graph.assert_called_once_with(context)
