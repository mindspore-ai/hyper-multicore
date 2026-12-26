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
import weakref

import pytest
import torch

from hyper_multicore.modules.mega_moe.backends.mxfp8 import autograd, replica_backend
from hyper_multicore.modules.mega_moe.workspace import MegaMoeWorkspace
from hyper_multicore.modules.mega_moe.backends.mxfp8.autograd import (
    MXFP8ForwardState, _offload_activations, _restore_up, execute_mxfp8_experts,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.backend import prepare_weights
from hyper_multicore.modules.mega_moe.backends.mxfp8.weights import MXFP8ExpertWeightBinding, MXFP8PhysicalWeight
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
                           auto_tokens=True, reduction_cores=0, device_route_receive_factor=1.0,
                           top_k=1, hidden_size=64, fuse_token_permute=True, compute_split=None,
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
    resources.prepare_auto_workspace.assert_called_with(plan, plan)
    table = build.call_args.args[1]
    torch.testing.assert_close(table[:, 3:], counts)
    assert table[:, 1].tolist() == [2, 1]
    assert table[:, 2].tolist() == [3 << 14, 3 << 14]
    assert build.call_args.args[4] == maximum
    assert build.call_args.args[11] is False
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
                           auto_tokens=True, reduction_cores=0, device_route_receive_factor=1.0,
                           top_k=1, hidden_size=64, fuse_token_permute=True,
                           route_mode="bounded_device", device_route_token_bound=bound)
    resources = SimpleNamespace(spec=spec, workspace=object(), prepare_auto_workspace=Mock())
    with pytest.raises(ValueError, match="exceeds"):
        prepared.prepare(torch.zeros(128, 64), resources, torch.ones(128, 1))
    resources.prepare_auto_workspace.assert_not_called()


@pytest.mark.parametrize("minimum", [None, 0, 1])
def test_prepared_bf16_push_keeps_exact_local_capacity(minimum):
    """A3 can reuse the supplied host summary without reading device counts."""
    counts = torch.tensor([[1, 0, 1, 0], [0, 0, 1, 0]], dtype=torch.int32)
    rows = [[0, 2, 0, 2, 0, 1, 1], [0, 1, 0, 1, 0, 1, 2]]
    if minimum is not None:
        if minimum:
            counts[1] = torch.tensor([0, 1, 0, 0])
            rows[0][6], rows[1][6] = 2, 1
        rows[0].append(minimum)
        rows[1].append(0)
    prepared = invocation.PreparedExpertInvocation(torch.tensor([[0], [2]]), counts, object(), rows)
    spec = SimpleNamespace(ep_size=2, local_experts=2, num_experts=4, rank_id=0,
                           auto_tokens=True, reduction_cores=0, device_route_receive_factor=1.0,
                           top_k=1, hidden_size=64, fuse_token_permute=False, route_mode="exact")
    resources = SimpleNamespace(spec=spec, workspace=object(), prepare_auto_workspace=Mock())
    hidden = torch.zeros(2, 64, dtype=torch.bfloat16)
    metadata = Mock()
    metadata.with_active_experts.return_value.combine_size = torch.zeros(4, dtype=torch.int32)
    with (
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("Unexpected readback")),
        patch.object(invocation, "_compute_route_metadata", return_value=metadata) as build,
        patch.object(torch.nn.functional, "pad", side_effect=AssertionError("Unexpected count padding")),
        patch.object(invocation, "_permute_topk_input", return_value=(hidden, None)),
    ):
        route = prepared.prepare(hidden, resources)
    resources.prepare_auto_workspace.assert_called_once_with(128, 2)
    assert build.call_args.args[1] is counts
    assert build.call_args.args[-1] == (2 if minimum else 1)
    assert metadata.with_active_experts.call_args.args[0] is bool(minimum)
    assert route.maximum_received_slots == 2


@pytest.mark.parametrize("exact", [True, False])
def test_managed_buffers_are_taken_only_after_exact_physical_acquire(exact):
    binding = Mock()
    buffers = (torch.zeros(2, 3, 4), torch.zeros(2, 4, 3))
    binding.acquire.return_value = tuple(MXFP8PhysicalWeight(t.shape) for t in buffers)
    binding.take_zeroed_grads.return_value = buffers
    ctx = SimpleNamespace(managed_weights=binding, saved_tensors=(),
                          execution_metadata=SimpleNamespace(exact_physical=exact))
    options = autograd._prepare_backward(ctx)[3]
    if exact:
        assert options["zeroed_grads"] is buffers
        assert [call[0] for call in binding.method_calls] == ["begin_backward", "acquire", "take_zeroed_grads"]
        binding.take_zeroed_grads.return_value = (buffers[0], buffers[0].view_as(buffers[1]))
        with pytest.raises(ValueError, match="must not overlap"):
            autograd._prepare_backward(ctx)
    else:
        assert not options
        binding.take_zeroed_grads.assert_not_called()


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

    execute_mxfp8_experts(hidden, route, scores, home, execution).sum().backward()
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


@pytest.fixture(name="replica_call")
def _replica_call():
    """Execute with fresh physical weights on every call, retaining the same logical roots."""
    shapes = ((2, 64, 128), (2, 64, 64))
    roots = [torch.nn.Parameter(torch.empty(e * m, n)) for e, m, n in shapes]
    x = torch.ones(3, 64, dtype=torch.bfloat16, requires_grad=True)
    p = torch.ones(3, 1, requires_grad=True)
    workspace = MegaMoeWorkspace(shared=True)

    def _invoke(index, **callbacks):
        for root, shape in zip(roots, shapes):
            physical(root, shape)
        binding = SimpleNamespace(placement=index, prefetch=None, gradients=None)
        module = SimpleNamespace(local_experts=2, hidden_size=64, intermediate_size=64, nograd_no_clone=True)
        return replica_backend.forward(module, x, x, None, p, prepare_weights(module, roots, x), None,
                                       SimpleNamespace(weight_binding=binding), **callbacks)

    return shapes, roots, x, p, workspace, _invoke


@pytest.mark.parametrize("failure", [None, "row_axis", "launch"])
def test_replica_graph_lease_and_backward_retry(monkeypatch, replica_call, failure):
    """Retain only live calls, including when backward fails before launching."""
    shapes, roots, x, p, workspace, invoke = replica_call
    track, release = Mock(wraps=workspace.track_graph), Mock(wraps=workspace.release_graph)
    monkeypatch.setattr(workspace, "track_graph", track)
    monkeypatch.setattr(workspace, "release_graph", release)
    seen = []

    def _forward(self, hidden, route, probs, w1, w2, retain, shared):
        assert shared is None and self.placement == route.weight_binding.placement
        for w, root in zip((w1, w2), roots):
            assert w.col_data.data_ptr() == root.col_data.data_ptr()
        saved = tuple(probs.new_tensor(i) for i in range(15)) if retain else ()
        return MXFP8ForwardState(hidden.clone(), saved, self.placement, workspace)

    def _backward(self, grad, saved, metadata, w1, w2, shared):
        assert shared is None and self.placement == metadata
        assert [t.item() for t in saved] == list(range(15))
        for w, root in zip((w1, w2), roots):
            assert w.row_data.data_ptr() == root.row_data.data_ptr()
        seen.append(metadata)
        if failure == "launch" and metadata == 2:
            raise RuntimeError("injected launch failure")
        return grad, torch.full_like(p, 2), torch.full(shapes[0], 3.), torch.full(shapes[1], 4.), None

    monkeypatch.setattr(replica_backend.MXFP8Execution, "forward", _forward)
    monkeypatch.setattr(replica_backend.MXFP8Execution, "backward", _backward)
    with torch.no_grad():
        assert not invoke(0).requires_grad and workspace.can_close()
    first, second = invoke(1), invoke(2)
    assert track.call_count == 2 and not workspace.can_close()
    for root, shape in zip(roots, shapes):
        physical(root, shape)
        root.col_data = root.col_scale = None
    if failure:
        if failure == "row_axis":
            del roots[0].row_data
        with pytest.raises((ValueError, RuntimeError), match="row data|injected launch"):
            second.sum().backward(retain_graph=True)
        with pytest.raises(RuntimeError, match="already failed"):
            second.sum().backward()
        physical(roots[0], shapes[0])
    else:
        second.sum().backward(retain_graph=True)
        assert release.call_count == 0
        second.sum().backward()
        assert seen == [2, 2]
    assert release.call_count == 1 and not workspace.can_close()
    grads = torch.autograd.grad(first.sum(), (x, p, *roots))
    for value, actual, original in zip((1, 2, 3, 4), grads, (x, p, *roots)):
        assert actual.dtype == original.dtype and actual.shape == original.shape
        assert torch.equal(actual, torch.full_like(original, value))
    assert seen[-1] == 1 and release.call_count == 2 and workspace.can_close()


@pytest.mark.parametrize("failure", [None, "accumulate", "return"])
def test_replica_framework_callbacks_follow_return(monkeypatch, replica_call, failure):
    """Only publish FP32 outputs after the replica backward, never on a failed return."""
    _, roots, x, p, workspace, invoke = replica_call
    targets = tuple(torch.empty_like(root) for root in roots)
    commit, restore = Mock(), Mock(return_value=x.detach().clone())

    def provide(current):
        assert all(a is b for a, b in zip(current, roots))
        return targets, int(failure == "accumulate"), commit

    def forward(unused_execution, hidden, *_args):
        del unused_execution
        up = hidden.clone()
        return MXFP8ForwardState(hidden.clone(), (up,), None, workspace, routed_up=up)

    def backward(unused_execution, grad, saved, *_args, weight_grad_destinations, accumulate_mask):
        del unused_execution
        assert saved[0] is restore.return_value
        assert not accumulate_mask and weight_grad_destinations is targets
        commit.assert_not_called()
        if failure:
            raise RuntimeError("injected replica return failure")
        for i, tensor in enumerate(targets):
            tensor.fill_(i + 1)
        return grad, torch.ones_like(p), *targets, None

    monkeypatch.setattr(replica_backend.MXFP8Execution, 'forward', forward)
    monkeypatch.setattr(replica_backend.MXFP8Execution, 'backward', backward)
    y = invoke(0, weight_grad_buffers=provide, routed_up_offload=lambda _: restore)
    if failure:
        with pytest.raises((ValueError, RuntimeError), match="zero accumulation|injected replica"):
            y.sum().backward()
        commit.assert_not_called()
    else:
        y.sum().backward()
        restore.assert_called_once_with()
        commit.assert_called_once_with()
        assert x.grad is not None and p.grad is not None
        assert all(torch.all(t == i + 1) for i, t in enumerate(targets))
    assert all(root.grad is None for root in roots)
    assert workspace.can_close()


@pytest.mark.parametrize("rows", [None, 1, 3, 7])
def test_exact_routed_up_preserves_local_rows_and_physical_stride(rows):
    """Keep a standalone live prefix and restore a plan-sized activation."""
    up = torch.arange(7 * 8, dtype=torch.bfloat16).reshape(7, 8).clone()
    ctx = SimpleNamespace(routed_up_restore=None)
    state = MXFP8ForwardState(up, (up,), None, routed_up=up, routed_up_rows=rows)
    stored = []

    def _offer(value):
        stored.append(value)
        return lambda: value

    assert _offload_activations(ctx, state, _offer) == (None,)
    value, = stored
    assert (value is up) == (rows is None or rows == 7)
    assert value.is_contiguous() and value.nbytes == value.untyped_storage().nbytes()
    if value is not up:
        assert value.data_ptr() != up.data_ptr()
    _, restore, *layout = ctx.routed_up_restore
    out = _restore_up(restore(), *layout)
    assert out.shape == up.shape and torch.equal(out[:rows], up[:rows])
    if rows is not None:
        assert not torch.count_nonzero(out[rows:])
    with pytest.raises(ValueError, match="contiguous"):
        _restore_up(value[:-1], *layout)
    assert _offload_activations(ctx, state, lambda _: None)[0] is up


@pytest.mark.parametrize("rows", [0, 8])
def test_reject_invalid_routed_up_rows(rows):
    """Reject invalid local capacity before submitting any transfer."""
    up = torch.empty((7, 8), dtype=torch.bfloat16)
    state = MXFP8ForwardState(up, (up,), None, routed_up=up, routed_up_rows=rows)
    with pytest.raises(ValueError, match="local rows"):
        _offload_activations(None, state, None)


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
