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
"""MX scalar operands share the token completion protocol, with separate ABI ports."""
from dataclasses import replace

from hyper_multicore.scheduler.graph import ComputeGraph, TensorEffect
from ..probability import ProbabilityLayout, ProbabilityTaskBinding, ProbabilityFillConfig, probability_stride
from ..task_options import MegaMoeTransportPayload
from ..probability_abi import MX_PROBABILITY_POSITION_FORWARD, MX_PROBABILITY_POSITION_BACKWARD
from ..spec import MegaMoeSpec


def probability_positions(forward: bool) -> tuple[int, int]:
    """Return the scalar-workspace and saved-activation ABI ports for this direction."""
    position = MX_PROBABILITY_POSITION_FORWARD if forward else MX_PROBABILITY_POSITION_BACKWARD
    return position, position + 1


def declare_mx_probability_transport(graph: ComputeGraph, spec: MegaMoeSpec, *, forward: bool,
                                     position: int | None = None, dispatch_only: bool = False) -> None:
    """Bind probability payloads to the token transport completion events."""
    if position is None:
        position, _ = probability_positions(forward)
    layout = ProbabilityLayout(probability_stride(spec), position)
    for name, option, reads, writes, remote in (
        ('dispatch', MegaMoeTransportPayload.TOKENS_WITH_PROBABILITIES, ('source_p',), (), ('received_p',)),
        ('combine', MegaMoeTransportPayload.TOKENS_WITH_PROBABILITY_GRADIENTS,
         ('received_dp',), (), ('returned_dp',)),
    ):
        if (forward or dispatch_only) and name == 'combine':
            continue
        op = graph.get_op(name)
        operand = layout.tensor_spec()
        remote_reads = ()
        if name == 'dispatch' and spec.dispatch_mode == 'pull':
            reads, writes, remote, remote_reads = (), ('received_p',), (), ('source_p',)
        binding = ProbabilityTaskBinding(layout, option, reads, writes, remote)
        op.outputs.append(operand)
        op.param_positions.append(position)
        op.split_spec = replace(op.split_spec, split_output_dims=[*op.split_spec.split_output_dims, -1])
        op.tensor_effects = (TensorEffect(operand, reads, writes, remote, remote_reads,
                                        completion='token_and_scalar'),)
        op.fill_config = ProbabilityFillConfig(op.fill_config, binding)
