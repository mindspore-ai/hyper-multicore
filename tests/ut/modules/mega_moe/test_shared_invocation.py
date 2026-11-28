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
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Shared error convergence, source leases and dynamic MX plan bounds."""
from collections import OrderedDict
import struct
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts, SwiGLUParameters
from hyper_multicore.modules.mega_moe import invocation, route as route_module
from hyper_multicore.modules.mega_moe.route import _INVALID_WEIGHT_MASK
from hyper_multicore.modules.mega_moe.backends.mxfp8 import backend
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.tasks import bmm_mxfp8
from hyper_multicore.tasks.quantization_mxfp8 import MX_QUANT_TASK, MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK


@pytest.mark.parametrize('mode', ['push', 'pull'])
def test_error_converges_in_existing_route_and_releases_source_lease(mode):
    """Use the existing collective to reject weights and release the Pull lease."""
    resources = SimpleNamespace(spec=SimpleNamespace(dispatch_mode=mode, auto_tokens=True),
                                workspace=Mock(), prepare_auto_workspace=Mock(), placement=None)
    hidden, ids, probs = torch.ones(1, 64), torch.zeros(1, 1), torch.ones(1, 1)
    def _reject(*args, **options):
        del args
        assert options['autograd_mask'] == _INVALID_WEIGHT_MASK
        options['prepare_workspace'](128, 0)
        raise ValueError('collective invalid weight')
    # Invalid roots are deliberately not inspected before the collective.
    with patch.object(invocation, 'prepare_topk_route', side_effect=_reject) as route:
        with pytest.raises(ValueError, match='collective invalid weight'):
            with invocation.prepare_expert_invocation(hidden, ids, probs, None, (None, None),
                                                       resources, weight_error=True):
                pytest.fail('invalid roots must never reach a backend')
    route.assert_called_once()
    assert resources.workspace.release.call_count == int(mode == 'pull')


@pytest.mark.parametrize("rank", [0, 1])
def test_shared_tiling_failure_reports_rank_and_local_cause(monkeypatch, rank):
    spec = MegaMoeSpec(128, 64, 64, 2, 1, None, 256, 2, None, rank, 32, auto_tokens=True,
                       precision='mxfp8', shared_intermediate_size=64)
    tokens = 1 - rank
    hidden = torch.empty((tokens, 64), dtype=torch.bfloat16)
    ids, probs = torch.zeros((tokens, 1), dtype=torch.int32), torch.ones((tokens, 1))
    workspace = Mock(route_cache=OrderedDict(), route_header_cache=OrderedDict())
    resources = SimpleNamespace(spec=spec, workspace=workspace, prepare_auto_workspace=Mock(), placement=None)
    layer = SimpleNamespace(
        ep_size=2, _planner=None, _prepare_forward_inputs=Mock(return_value=(hidden, False)),
        _get_execution_resources=Mock(return_value=resources),
        _backend=SimpleNamespace(prepare_shared_tilings=backend.prepare_shared_tilings, forward=Mock()),
    )
    healthy = [[0, 1, 0, 1, 0], [0, 0, 0, 0, 0]]
    cached = Mock(raw=healthy, signature=route_module._route_cache_signature(spec, hidden.device))
    if rank == 1:
        key = cached.signature, route_module._route_descriptor_key(healthy)
        workspace.route_cache[key] = cached
        workspace.route_cache_probe_after = 0
    failed = [[0, 1, route_module._SHARED_TILING_ERROR_MASK, 1, 0], healthy[1]]

    def gather(output, payload, *, group, async_op):
        assert group is spec.ep_group and async_op
        assert payload.tolist() == failed[rank]
        output.copy_(torch.tensor(failed, dtype=payload.dtype).flatten())
        return Mock()

    monkeypatch.setattr(torch.npu, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(route_module.dist, 'all_gather_into_tensor', gather)
    monkeypatch.setattr(route_module, '_permute_topk_input', lambda x, indices: (x, indices.flatten()))
    monkeypatch.setattr(bmm_mxfp8, '_native_tiling', Mock(side_effect=AttributeError('missing DoOpTilingForCompile')))
    bmm_mxfp8.make_mx_bmm_tiling.cache_clear()
    try:
        with torch.no_grad(), pytest.raises(ValueError, match=r"tiling failed on EP ranks \[0\]") as caught:
            MegaMoeExperts.forward(layer, hidden, ids, probs, expert_weights=(hidden, hidden),
                                   shared_expert_weights=(hidden, hidden))
    finally:
        bmm_mxfp8.make_mx_bmm_tiling.cache_clear()
    assert (caught.value.__cause__ is not None) == (rank == 0)
    assert ('Shared expert up (NT, (1, 128, 64))' in str(caught.value)) == (rank == 0)
    assert ('missing DoOpTilingForCompile' in str(caught.value)) == (rank == 0)
    cached.wait.assert_not_called()
    resources.prepare_auto_workspace.assert_not_called()
    layer._backend.forward.assert_not_called()


@pytest.mark.parametrize('mode', ['push', 'pull'])
def test_mx_tail_plans_keep_complete_communication_coverage(mode):
    """Cover every source and destination fragment in a tail plan."""
    spec = MegaMoeSpec(640, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 32,
                       dispatch_mode=mode, dispatch_split=512, combine_split=512,
                       transport_engine='udma', precision='mxfp8')
    for forward in (True, False):
        program = build_mxfp8_runtime(spec, forward=forward)
        for name in ('dispatch', 'combine'):
            op = program.graph.get_op(name)
            assert op.task_num == spec.num_experts * 2
            assert op.split_value == 512
        assert program.config.queue_layout == 2


@pytest.mark.parametrize("forward,activation_task", [(True, MX_SWIGLU_TASK), (False, MX_SWIGLU_GRAD_TASK)])
@pytest.mark.parametrize("clamp_limit", [None, 0.5])
def test_mx_clamp_descriptor(forward, activation_task, clamp_limit):
    """Send the same clamp to every activation worker without clipping inputs or upstream gradients."""
    spec = MegaMoeSpec(128, 512, 128, 24, 8, 1.25, 1024, 4, None, 0, 32,
                       architecture=3510, precision="mxfp8",
                       activation_parameters=SwiGLUParameters(clamp_limit=clamp_limit))
    data = build_mxfp8_runtime(spec, forward=forward).quant_descriptors
    records = list(struct.iter_unpack("<IHH8IfI2Q", data))
    expected_tasks = {activation_task, MX_QUANT_TASK}
    assert {record[9] for record in records} == expected_tasks
    for record in records:
        assert record[1] == 2
        expected = (clamp_limit or 0.0) if record[9] == activation_task else 0.0
        assert record[11] == expected


def test_mx_plan_cache_distinguishes_committed_token_coverage():
    """Check plan coverage and reuse within the committed source capacity."""
    resources = backend.Resources.__new__(backend.Resources)
    resources.spec = MegaMoeSpec(128, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 32,
                                 transport_engine='udma', precision='mxfp8')
    resources._token_capacity = 1024  # pylint: disable=protected-access
    resources._plans = OrderedDict()  # pylint: disable=protected-access
    with patch.object(backend, '_device_runtime', side_effect=lambda host, device, spec: host):
        small = resources.plan_for_capacity(8192, 'cpu', tokens=128)
        large = resources.plan_for_capacity(8192, 'cpu', tokens=640)
        assert resources.plan_for_capacity(8192, 'cpu', tokens=128) is small
        assert small.spec.local_num_tokens == 128
        assert large.spec.local_num_tokens == 640
        assert small.forward.graph.get_op('dispatch').task_num < large.forward.graph.get_op('dispatch').task_num
        with pytest.raises(ValueError, match='committed'):
            resources.plan_for_capacity(8192, 'cpu', tokens=2048)
