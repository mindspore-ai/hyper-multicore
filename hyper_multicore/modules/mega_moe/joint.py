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
"""Joint execution of two BF16 expert banks with independent weights."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace
from functools import partial

import torch

from hyper_multicore._loader import validate_native_compatibility
from hyper_multicore._native_manifest import select_shmem_backend
from hyper_multicore.diagnostics.api import is_tensor_dump_active
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.torch import ops as multicore_ops

from .backends.bf16.autograd import execute_mega_moe_with_permutation
from .backends.bf16.execution import _plan_options
from .indexed.autograd import execute_mxfp8_experts
from .indexed.execution import MXFP8Execution
from .indexed.weights import BF16ExpertWeightBinding, MXFP8ForwardWeights
from .invocation import prepare_expert_invocation
from .joint_replay import JointReplay
from .module import MegaMoeExperts, _InvalidExpertWeights
from .numerics import MegaMoeNumericsOptions, SiTUGLUParameters, SwiGLUParameters
from .recompute import MegaMoeRecomputeOptions
from .route import _permute_topk_input_out, restore_topk_output
from .routing import MegaMoeRoutingOptions


_ExpertInput = tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]


class JointMegaMoeExperts(MegaMoeExperts):
    """Run equally shaped trainable and frozen experts with one EP route.

    The caller owns both parameter sets and the original executor. Only trainable
    experts can be replicated. Each output preserves its bank's input shape.
    Joint replication always uses device routing, even when the trainable
    executor uses the legacy host planner for independent calls.
    """

    def __init__(self, executor: MegaMoeExperts, *, indexed_dispatch: str | None = None,
                 fused: bool = True, replay_input: bool = False, indexed_split: int = 4096,
                 compact_transport: bool = False, separate_replay_receive: bool = False,
                 integrated_output: bool = False, forward_push_out: bool = False) -> None:
        """Use the first bank's configuration and optional replica resources for A3 Push."""
        if executor.precision != "bf16" or isinstance(executor, JointMegaMoeExperts):
            raise ValueError("Joint execution requires an ordinary BF16 executor")
        if executor._planner is not None and executor._planner.__class__ is not HotReplicaPlanner:
            raise ValueError("Joint execution supports only the built-in HotReplicaPlanner")
        native = validate_native_compatibility()
        _, backend = select_shmem_backend(native["manifest"], 2201)
        if not backend.get("capabilities", {}).get("frozen_expert_bank", False):
            raise RuntimeError("The loaded HMC vendor has no A3 joint expert kernel")
        config = executor._resource_group.specification
        routing, options = self._joint_options(executor._planner, executor.local_experts, config, indexed_dispatch)
        if compact_transport and indexed_dispatch != "push":
            raise ValueError("compact_transport requires indexed joint Push")
        self._separate_replay_receive = separate_replay_receive
        self._integrated_output = integrated_output
        self._forward_push_out = forward_push_out
        self._indexed_joint = indexed_dispatch is not None
        recompute = None
        if self._indexed_joint:
            self._check_indexed(executor, backend, config, indexed_dispatch, replay_input)
            recompute = MegaMoeRecomputeOptions(permute=replay_input)
            options = replace(options, indexed_bf16=True, compact_transport=compact_transport,
                              fuse_route_metadata=fused, scheduler=None,
                              dispatch_split=indexed_split, combine_split=indexed_split)
        super().__init__(
            hidden_size=executor.hidden_size, intermediate_size=executor.intermediate_size,
            num_experts=2 * executor.num_experts, top_k=executor.top_k,
            ep_group=executor._ep_group, activation=executor.activation,
            numerics_options=MegaMoeNumericsOptions(
                apply_probs_before_fc2=executor.apply_probs_before_fc2,
                partial_weight_grad_dtype="float32" if self._indexed_joint else config["partial_weight_grad_dtype"],
                token_reduction="default" if self._indexed_joint else None),
            tuning_options=options, routing_options=routing, recompute_options=recompute,
        )
        self._trainable = executor
        self._home = executor.local_experts
        self._weight_shapes = {layout: tuple((self._home, *shape[1:]) for shape in shapes)
                               for layout, shapes in self._weight_shapes.items()}
        self._id_maps = {}

    @staticmethod
    def _joint_options(planner, home, config, indexed_dispatch):
        """Share the resolved queue and placement budget of the trainable executor."""
        options = MegaMoeTuningOptions(dispatch_mode="push")
        routing = None
        if planner is not None:
            # A device planner must mark the frozen half of each rank in the same count exchange.
            # The guest budget belongs to one trainable bank even though the logical width doubles.
            routing = MegaMoeRoutingOptions(
                dispatch_mode=indexed_dispatch or "push",
                planner=HotReplicaPlanner(
                    replica_slots_per_rank=config["replica_slots_per_rank"] or home,
                    cross_node_cost=planner.cross_node_cost,
                    preserve_token_order=planner.preserve_token_order),
                token_bound=config["device_route_token_bound"],
                receive_factor=config["device_route_receive_factor"],
            )
            options = MegaMoeTuningOptions(
                scheduler=MegaMoeSchedulerOptions(queue_ready_lookahead=config.get("ready_depth")),
                dispatch_split=config["dispatch_split"], combine_split=config["combine_split"],
            )
        return routing, options

    def _check_indexed(self, executor, backend, config, indexed_dispatch, replay_input):
        """Check the two-bank contract before creating the indexed resources."""
        if not backend.get("capabilities", {}).get("indexed_joint_bf16", False):
            raise RuntimeError("The loaded HMC vendor has no indexed joint BF16 kernel")
        activation = executor.activation
        valid_activation = (isinstance(activation, SiTUGLUParameters)
                            or (isinstance(activation, SwiGLUParameters) and activation.clamp_limit is None))
        if (indexed_dispatch not in ("push", "pull") or not config["device_replica_planner"]
                or config["route_mode"] != "bounded_device" or executor.intermediate_size % 64 != 0
                or executor.apply_probs_before_fc2 or not valid_activation):
            raise ValueError(
                "Indexed joint requires aligned unclamped SwiGLU or SiTUGLU, bounded HotReplica and post-FC2 weights"
            )
        if self._separate_replay_receive and (indexed_dispatch != "push" or replay_input):
            raise ValueError("Joint checkpoint storage requires single-dispatch Push")

    def _create_execution_resources(self, tensor, *, shared, active_specifications):
        """Joint routes only need the original bank's weights, not its token storage."""
        return self._backend.Resources(
            self._resource_group.specification, tensor, expert_weight_layout=self._require_pending_layout(),
            shared=shared, active_specifications=active_specifications,
            joint_weight_source=self._trainable._resource_group.specification,  # pylint: disable=protected-access
        )

    def _infer_weight_layout(self, shape1, shape2):
        """Reject either bank in EIO before a second pair can replace the pending layout."""
        layout = super()._infer_weight_layout(shape1, shape2)
        if layout != "EOI":
            raise _InvalidExpertWeights("Joint experts require EOI weights for both banks")
        return layout

    def _bank_rows(self, hidden, ids, probs):
        """Flatten each bank independently so either one can have zero local rows."""
        if hidden.shape[-1] != self.hidden_size:
            raise ValueError("Incorrect hidden size for joint expert input")
        rows = hidden.reshape(-1, self.hidden_size)
        if ids.shape != probs.shape or ids.shape != (rows.shape[0], self.top_k):
            raise ValueError("Each bank requires a [tokens, top_k] route")
        if ids.device != hidden.device or probs.device != hidden.device:
            raise ValueError("Route tensors must be on the same device as their bank")
        return rows

    def _join_ids(self, left, right):
        """Interleave home experts by rank while keeping each bank's token order."""
        device = left.device
        if device not in self._id_maps:
            logical = torch.arange(self.num_experts // 2, dtype=torch.int32, device="cpu")
            first = logical + (logical // self._home) * self._home
            self._id_maps[device] = (first.to(device), (first + self._home).to(device))
        first, second = self._id_maps[device]
        return torch.cat((first.index_select(0, left.flatten()),
                          second.index_select(0, right.flatten()))).view(-1, self.top_k)

    def _prepare_banks(self, left, right, ids, probs, weights, frozen_weights):
        """Check each weight pair before publishing the joint participation flags."""
        hidden, checked, _ = self._prepare_forward_inputs(torch.cat((left, right)), ids, probs, weights)
        _, fixed, _ = self._prepare_forward_inputs(hidden, ids, probs, frozen_weights)
        error = checked is None or fixed is None or any(
            weight.requires_grad or weight.dtype != hidden.dtype for weight in frozen_weights)
        return hidden, error

    @property
    def indexed(self) -> bool:
        """Whether both banks execute on the indexed graph."""
        return self._indexed_joint

    @staticmethod
    def _can_push_out(hidden, spec):
        """Limit source/Combine aliasing to the bounded, aligned joint MTE path."""
        return (spec.route_mode == "bounded_device" and spec.dispatch_mode == "push"
                and not spec.fuse_token_permute and not spec.apply_probs_before_fc2
                and hidden.device.type == "npu" and hidden.dtype == torch.bfloat16
                and hidden.shape[-1] % 32 == 0 and not is_tensor_dump_active())

    @contextmanager
    def _replay_push(self, layout, hidden, ids, probs, resources, *, reuse_mapping=True):
        """Refresh the token values without retaining SHMEM views across checkpoints."""
        if not self._can_push_out(hidden, resources.spec):
            raise ValueError("An aligned BF16 bounded Push joint layout is required")
        workspace = resources.workspace
        with torch.no_grad():
            resources.prepare_auto_workspace(layout.metadata.plan_tokens, layout.maximum_received_slots)
        workspace.claim()
        try:
            with torch.no_grad():
                output = workspace.routed_buffer[:ids.numel()]
                if reuse_mapping:
                    mapping = layout.unpermute_mapping
                    if mapping.numel() != ids.numel():
                        raise ValueError("Incompatible joint mapping for replay")
                    if mapping.numel():
                        probabilities = probs.float().contiguous()
                        multicore_ops.moe_token_permute_from_mapping_out(
                            hidden.contiguous(), mapping, probabilities, output, probabilities.new_empty(ids.numel()))
                else:
                    output, mapping = _permute_topk_input_out(hidden, ids, output)
            yield replace(layout, routed_tokens=output, unpermute_mapping=mapping, push_claimed=True)
        finally:
            workspace.release(stream=workspace.lease_stream)

    def _route(self, hidden, ids, probs, weights, resources, *, original, error, checkpoint, overlap, wait):
        """Bind a fresh route or a single checkpoint-owned communication layout."""
        prepare = partial(
            prepare_expert_invocation, hidden, ids, probs, None, weights, resources, weight_error=error,
            planner=self._planner, joint_owner=None if original is None else original.placement,
            push_out=self._forward_push_out and original is not None and self._can_push_out(hidden, resources.spec),
        )
        if checkpoint is None:
            if self._separate_replay_receive or overlap is not None or wait is not None:
                raise ValueError("Joint replay storage and scheduling callbacks require a checkpoint")
            return prepare()
        if error:
            raise RuntimeError("Invalid joint checkpoint weights")
        # pylint: disable-next=protected-access
        return checkpoint._route(prepare, self._replay_push, hidden, ids, probs, weights, resources, original,
                                 overlap=overlap, wait=wait)

    def _indexed_forward(self, hidden, probs, weights, frozen, resources, route, checkpoint):
        """Keep the two EOI banks separate. The joint stage skips the frozen TN tasks."""
        if not route.indexed_dispatch or route.weight_binding is None:
            raise RuntimeError("Indexed joint requires an indexed planner binding")
        bindings = tuple(BF16ExpertWeightBinding(w, tuple(w.shape), joint=True) for w in weights)
        current = MXFP8ForwardWeights(bindings, tuple(b.resolve("forward") for b in bindings))
        execution = MXFP8Execution(resources, nograd_no_clone=self.nograd_no_clone)
        execution.frozen_weights = frozen
        if self._separate_replay_receive:
            execution.checkpoint = checkpoint
        return execute_mxfp8_experts(hidden, route, probs, current, execution)

    # pylint: disable=arguments-differ,protected-access
    def forward(self, *, trainable: _ExpertInput, frozen: _ExpertInput,
                checkpoint: JointReplay | None = None, overlap: Callable[[], None] | None = None,
                wait: Callable[[], None] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Pass each bank as (hidden_states, topk_ids, topk_weights, expert_weights)."""
        if is_tensor_dump_active():
            raise ValueError("Joint experts do not support tensor dumps")
        x1, ids1, probs1, weights = trainable
        x2, ids2, probs2, frozen_weights = frozen
        if (x1.device, x1.dtype, probs1.dtype) != (x2.device, x2.dtype, probs2.dtype):
            raise ValueError("Joint experts require matching devices and dtypes")
        left = self._bank_rows(x1, ids1, probs1)
        right = self._bank_rows(x2, ids2, probs2)
        ids = (self._join_ids(ids1, ids2) if checkpoint is None
               else checkpoint._join_ids(self, ids1, ids2, self._join_ids))
        probs = torch.cat((probs1, probs2))
        hidden, error = self._prepare_banks(left, right, ids, probs, weights, frozen_weights)
        resources = self._get_execution_resources(hidden)
        spec = resources.spec
        if (spec.architecture, spec.expert_weight_layout, spec.transport_engine) != (2201, "EOI", "mte"):
            raise ValueError("Joint experts require A3 BF16 EOI weights and MTE")
        executor = self._trainable
        original = None
        schedule = {"error": error, "checkpoint": checkpoint, "overlap": overlap, "wait": wait}
        if self._indexed_joint:
            with self._route(hidden, ids, probs, weights, resources, original=resources, **schedule) as route:
                output = self._indexed_forward(hidden, probs, weights, frozen_weights, resources, route, checkpoint)
            first, second = output.split((left.shape[0], right.shape[0]), dim=0)
            return first.reshape_as(x1), second.reshape_as(x2)
        if executor._planner is not None:
            _, original_weights, _ = executor._prepare_forward_inputs(left, ids1, probs1, weights)
            schedule["error"] |= original_weights is None
            original = executor._get_execution_resources(hidden)
        with self._route(hidden, ids, probs, weights, resources, original=original, **schedule) as route:
            binding = route.weight_binding
            options = _plan_options(spec, weights, binding)
            plan = resources.plan_for_tokens(route.metadata.plan_tokens, hidden.device,
                                             frozen_home_experts=self._home, **options)
            integrated = spec.apply_probs_before_fc2 or self._integrated_output
            output = execute_mega_moe_with_permutation(
                hidden, ids, *weights, route, plan, resources.workspace,
                topk_weights=probs if integrated else None,
                weight_binding=binding, frozen_weights=frozen_weights, workspace_claimed=route.push_claimed,
            )
            if not integrated:
                output = restore_topk_output(output, route.unpermute_mapping, probs)
        if binding is not None:
            original.placement.record_submission(binding.mode)
        if self._integrated_output:
            # Both gradients return to one tensor. Two slices would independently
            # zero-fill that tensor and add the two disjoint gradients.
            first, second = output.split((left.shape[0], right.shape[0]), dim=0)
            return first.reshape_as(x1), second.reshape_as(x2)
        split = left.shape[0]
        return output[:split].reshape_as(x1), output[split:].reshape_as(x2)
