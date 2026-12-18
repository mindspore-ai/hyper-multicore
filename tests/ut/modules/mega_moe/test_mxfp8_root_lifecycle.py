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
from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch

from hyper_multicore.modules.mega_moe.backends.mxfp8 import autograd
from hyper_multicore.modules.mega_moe.backends.mxfp8.autograd import MXFP8ForwardState, execute_mxfp8_experts
from hyper_multicore.modules.mega_moe.backends.mxfp8.weights import MXFP8ExpertWeightBinding
from hyper_multicore.modules.mega_moe import invocation


@pytest.mark.parametrize("mode,bound,plan,maximum", [
    ("exact", None, 128, 2), ("bounded_device", None, 128, 128), ("bounded_device", 257, 384, 384),
])
def test_prepared_indexed_push_uses_the_admitted_counts(mode, bound, plan, maximum):
    """Compile the external physical table directly with actual source and receive sizes."""
    counts = torch.tensor([[1, 0, 1, 0], [0, 0, 1, 0]], dtype=torch.int32)
    ids = torch.tensor([[0], [2]], dtype=torch.int32)
    hidden = torch.zeros((2, 64))
    probabilities = torch.ones((2, 1))
    prepared = invocation.PreparedExpertInvocation(ids, counts, object())
    spec = SimpleNamespace(ep_size=2, local_experts=2, num_experts=4, rank_id=0,
                           auto_tokens=True, top_k=1, hidden_size=64, fuse_token_permute=True, compute_split=None,
                           route_mode=mode, device_route_token_bound=bound)
    resources = SimpleNamespace(spec=spec, workspace=object(), prepare_auto_workspace=Mock())
    metadata = SimpleNamespace(combine_size=torch.zeros(4, dtype=torch.int32))
    records = torch.empty(4, dtype=torch.int32)
    with (
        patch.object(torch.Tensor, 'pin_memory', lambda tensor: tensor),
        patch.object(torch.npu, 'current_stream', return_value=object()),
        patch.object(invocation, '_build_device_metadata', return_value=(None, None, None, None)) as build,
        patch.object(invocation, '_bind_metadata_views', return_value=metadata),
        patch.object(invocation, '_publish_indexed_records', return_value=records),
    ):
        route = prepared.prepare(hidden, resources, probabilities)
        descriptor = prepared._host_table
        prepared.prepare(hidden, resources, probabilities)
        assert prepared._host_table is descriptor
    resources.prepare_auto_workspace.assert_called_with(plan, plan, hidden)
    table = build.call_args.args[1]
    torch.testing.assert_close(table[:, 3:], counts)
    assert table[:, 1].tolist() == [2, 1]
    assert table[:, 2].tolist() == [3 << 14, 3 << 14]
    assert build.call_args.args[4] == maximum
    assert build.call_args.args[11] == (mode == "exact")
    assert build.call_args.args[-1] == (plan if mode == "exact" else bound or 2)
    assert route.maximum_received_slots == 2
    assert route.indexed_dispatch
    assert route.dispatch_records is records


@pytest.mark.parametrize("bound", [127, 128, 2**30])
def test_prepared_push_rejects_source_receive_or_offset_overflow(bound):
    """All ranks reject from the shared counts before workspace allocation."""
    counts = torch.tensor([[128, 0, 0, 0], [128, 0, 0, 0]], dtype=torch.int32)
    prepared = invocation.PreparedExpertInvocation(torch.zeros(128, 1, dtype=torch.int32), counts, object())
    spec = SimpleNamespace(ep_size=2, local_experts=2, num_experts=4, rank_id=1,
                           auto_tokens=True, top_k=1, hidden_size=64, fuse_token_permute=True,
                           route_mode="bounded_device", device_route_token_bound=bound)
    resources = SimpleNamespace(spec=spec, workspace=object(), prepare_auto_workspace=Mock())
    with pytest.raises(ValueError, match="exceeds"):
        prepared.prepare(torch.zeros(128, 64), resources, torch.ones(128, 1))
    resources.prepare_auto_workspace.assert_not_called()


def test_prepared_bf16_push_keeps_exact_local_capacity():
    """A3 can reuse the supplied host summary without reading device counts."""
    counts = torch.tensor([[1, 0, 1, 0], [0, 0, 1, 0]], dtype=torch.int32)
    rows = [[0, 2, 0, 2, 0, 1, 1], [0, 1, 0, 1, 0, 1, 2]]
    prepared = invocation.PreparedExpertInvocation(torch.tensor([[0], [2]]), counts, object(), rows)
    spec = SimpleNamespace(ep_size=2, local_experts=2, num_experts=4, rank_id=0,
                           auto_tokens=True, top_k=1, hidden_size=64, fuse_token_permute=False, route_mode="exact")
    resources = SimpleNamespace(spec=spec, workspace=object(), prepare_auto_workspace=Mock())
    hidden = torch.zeros(2, 64, dtype=torch.bfloat16)
    metadata = Mock()
    metadata.with_active_experts.return_value.combine_size = torch.zeros(4, dtype=torch.int32)
    with (
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("Unexpected readback")),
        patch.object(invocation, "_dynamic_route_metadata", return_value=metadata) as build,
        patch.object(invocation, "_permute_topk_input", return_value=(hidden, None)),
    ):
        route = prepared.prepare(hidden, resources)
    resources.prepare_auto_workspace.assert_called_once_with(128, 2, hidden)
    assert build.call_args.args[-1] == 1
    assert route.maximum_received_slots == 2


def test_managed_mx_uses_external_weights_and_delivers_physical_gradients():
    """The external owner holds forward and backward leases around the native consumers."""
    hidden, scores = torch.ones(2, 64, requires_grad=True), torch.ones(2, 1, requires_grad=True)
    home = tuple(torch.empty(1, 64, 64, requires_grad=True) for _ in range(2))
    physical_gradients = tuple(torch.ones(2, 64, 64) for _ in range(2))
    binding = Mock()
    forward_weights, backward_weights = (object(), object()), (object(), object())
    binding.acquire.side_effect = [forward_weights, backward_weights]
    binding.gradients.return_value = (None, None)
    route = SimpleNamespace(weight_binding=binding)
    execution = SimpleNamespace(
        forward=Mock(return_value=MXFP8ForwardState(hidden.detach().clone(), (), None)),
        backward=Mock(return_value=(torch.ones_like(hidden), torch.ones_like(scores), *physical_gradients, None)),
    )

    execute_mxfp8_experts(hidden, *home, route, scores, (None, None), execution).sum().backward()
    assert execution.forward.call_args.args[3:5] == forward_weights
    assert execution.backward.call_args.args[3:5] == backward_weights
    assert binding.gradients.call_args.args[0] == physical_gradients
    assert [call[0] for call in binding.method_calls] == [
        'acquire', 'release', 'begin_backward', 'acquire', 'gradients', 'release', 'finish_backward',
    ]
    assert all(weight.grad is None for weight in home)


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

    execution = Execution()
    y = execute_mxfp8_experts(x, *roots, None, probs, shapes, execution)
    assert execution.retained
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
        execute_mxfp8_experts(x, *roots, None, probs, shapes, execution)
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

    execution = Execution()
    y = execute_mxfp8_experts(x, *roots, None, probs, shapes, execution, routed_up_offload=offload)
    assert len(offloaded) == 1 and offloaded[0] is up
    assert y.grad_fn.saved_tensors[1] is None
    y.sum().backward(retain_graph=True)
    y.sum().backward()
    assert restores == [True]
    assert torch.equal(x.grad, torch.full_like(x, 2))
    with torch.no_grad():
        execute_mxfp8_experts(x, *roots, None, probs, shapes, execution, routed_up_offload=offload)
    assert len(offloaded) == 1


@pytest.mark.parametrize("failure", ["weight_axis", "restore"])
def test_framework_preparation_failure_releases_graph(failure):
    """Local preparation errors prevent launch and invalidate the failed graph."""
    shape = (1, 64, 64)
    roots = tuple(torch.zeros(shape, dtype=torch.bfloat16) for _ in range(2))
    for root in roots:
        physical(root, shape)
    x = torch.ones((4, 64), dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones((4, 1), requires_grad=True)
    workspace = Mock()
    up = x.detach().clone()
    restore = Mock(side_effect=RuntimeError("injected GMM1 restore failure"))
    execution = SimpleNamespace(
        forward=Mock(return_value=MXFP8ForwardState(x.detach().clone(), (up,), None, workspace, up)),
        backward=Mock(side_effect=AssertionError("preparation must stop before native backward")),
    )
    result = execute_mxfp8_experts(x, *roots, None, probs, (shape, shape), execution,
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
    context = Mock(routed_up_restore=None, backward_failed=False, managed_weights=None)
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


def test_indexed_preparation_is_single_use_and_rejects_stale_workspace():
    """Only the original invocation on the same stream may consume preallocated views."""
    item = invocation.PreparedExpertInvocation(None, None, None)
    resources = SimpleNamespace(workspace=SimpleNamespace(expert_buffer=object()))
    stream, result = object(), object()
    saved = (resources, resources.workspace.expert_buffer, stream, 128, 256, result)
    item.forward_preparation = saved
    assert item._consume_preparation(resources, stream, 128, 256) is result
    assert item._consume_preparation(resources, stream, 128, 256) is None
    for args in [(object(), 128, 256), (stream, 256, 256), (stream, 128, 512)]:
        item.forward_preparation = saved
        assert item._consume_preparation(resources, *args) is None
        assert item.forward_preparation is None
    resources.workspace.expert_buffer = object()
    item.forward_preparation = saved
    assert item._consume_preparation(resources, stream, 128, 256) is None
