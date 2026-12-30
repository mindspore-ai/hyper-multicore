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
"""Build the static graph and tiling plan for managed MegaMoe execution."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from hyper_multicore.diagnostics import MegaKernelDiagnostics, prepare_mega_kernel_diagnostics
from hyper_multicore.modules.mega_moe.backends.bf16.backward.gen_runtime_data import (
    build_config_for_rank as build_backward_config,
)
from hyper_multicore.modules.mega_moe.backends.bf16.backward.graph import (
    build_backward_graph,
)
from hyper_multicore.modules.mega_moe.backends.bf16.backward.storage import can_reuse_backward_dispatch
from hyper_multicore.modules.mega_moe.backends.bf16.backward.tiling_tables import (
    get_act_grad_tiling_bytes,
    get_gate_grad_tiling_bytes,
    get_w1_grad_tiling_bytes,
    get_w2_grad_tiling_bytes,
)
from hyper_multicore.modules.mega_moe.backends.bf16.forward.gen_runtime_data import (
    build_config_for_rank as build_forward_config,
)
from hyper_multicore.modules.mega_moe.backends.bf16.forward.graph import (
    build_forward_graph,
)
from hyper_multicore.modules.mega_moe.backends.bf16.forward.tiling_tables import (
    get_down_proj_tiling_bytes,
    get_up_proj_tiling_bytes,
)
from hyper_multicore.modules.mega_moe.schedule import configure_expert_queues
from hyper_multicore.scheduler.config import (
    FAST_DEPENDENCY_POLL_INTERVAL_US,
    TaskSplitValue,
)
from hyper_multicore.scheduler.graph import ComputeGraph
from hyper_multicore.tasks.gmm import GroupedMatmulTaskMode

from ...diagnostics import REPLICA_TRACE_STAGES, _mega_moe_owner_options, _adapt_mega_moe_diagnostic_graph
from ...probability import (
    PROBABILITY_POSITION_FORWARD, PROBABILITY_POSITION_BACKWARD,
)

from ...schedule_policy import (
    MegaMoeSchedulePolicy, compact_graph,
)
from ...spec import MegaMoeSpec, _COMMUNICATION_SPLIT, _align_capacity
from ...task_dump import attach_view_resolver
from .activation import prepare_activation_tiling
from .replay import replay_images


@dataclass(frozen=True)
class MegaMoePlan:
    """Rank-local schedules and tiling tensors for forward and backward."""

    spec: MegaMoeSpec
    forward_graph: ComputeGraph
    fwd_diagnostics: MegaKernelDiagnostics
    event_counter_bytes: int
    up_proj_tiling: Any
    swiglu_tiling: Any
    down_proj_tiling: Any
    backward_graph: ComputeGraph
    bwd_diagnostics: MegaKernelDiagnostics
    act_grad_tiling: Any
    gate_grad_tiling: Any
    w1_grad_tiling: Any
    w2_grad_tiling: Any
    swiglu_grad_tiling: Any
    replay: dict[str, torch.Tensor] = field(default_factory=dict, repr=False, compare=False)
    reuse_backward_dispatch: bool = False
    weight_grad_dtype: torch.dtype | None = None
    weight_gradients: bool = True
    _recorded_streams: set = field(default_factory=set, repr=False, compare=False)

    @property
    def fwd_runtime_config_tensor(self) -> Any:
        """Return the original ordinary forward RuntimeConfig."""
        return self.fwd_diagnostics.runtime_config_tensor

    @property
    def bwd_runtime_config_tensor(self) -> Any:
        """Return the original ordinary backward RuntimeConfig."""
        return self.bwd_diagnostics.runtime_config_tensor


    def record_stream(self, runtime_config_tensor: Any, *, stream: Any = None) -> None:
        """Register immutable plan storage once per stream, preserving allocator lifetime."""
        if not isinstance(runtime_config_tensor, torch.Tensor) or runtime_config_tensor.device.type != "npu":
            return
        if stream is None:
            stream = torch.npu.current_stream(runtime_config_tensor.device)
        # Reading npu_stream can drain the PTA queue while Python holds the GIL.
        key = (runtime_config_tensor.device, stream.stream_id)
        if key not in self._recorded_streams:
            tensors = [value for value in vars(self).values() if isinstance(value, torch.Tensor)]
            tensors.extend((self.fwd_runtime_config_tensor, self.bwd_runtime_config_tensor))
            for tensor in tensors:
                if isinstance(tensor, torch.Tensor) and tensor.device.type == "npu":
                    tensor.record_stream(stream)
            self._recorded_streams.add(key)
        if (runtime_config_tensor is not self.fwd_runtime_config_tensor
                and runtime_config_tensor is not self.bwd_runtime_config_tensor):
            # Diagnostic buffers are per invocation and cannot share the ordinary cache.
            runtime_config_tensor.record_stream(stream)


# Keep the existing free-function call sites without another Python wrapper call.
record_plan_stream = MegaMoePlan.record_stream


def _tensor_from_bytes(data: bytes, device: Any) -> torch.Tensor:
    """Copy serialized runtime data into a device uint8 tensor."""
    array = np.frombuffer(bytearray(data), dtype=np.uint8).copy()
    return torch.from_numpy(array).to(device=device, dtype=torch.uint8)


def _build_task_values(spec: MegaMoeSpec) -> TaskSplitValue:
    """Translate rank-local token shape into scheduler task coordinates.

    Args:
        spec: Validated local-token and expert topology specification.

    Returns:
        Scheduler values whose single partition is the rank-local input.
    """
    return TaskSplitValue(
        tp=1,
        ep=spec.ep_size,
        seq_size=spec.plan_tokens,
        all_expert_num=spec.num_experts,
        top_k=spec.top_k,
        dispatch_mode=spec.dispatch_mode,
    )


def _uses_explicit_queues(spec: MegaMoeSpec) -> bool:
    """Validate the device-specific queue and lowering contract."""
    explicit_queues = spec.architecture == 3510
    if explicit_queues and (spec.batch_experts or spec.nominal_schedule or spec.lowering == "compact"):
        raise ValueError("NPU_ARCH=3510 requires dense per-expert lowering")
    if not explicit_queues and spec.schedule_policy != "auto":
        raise ValueError("Named MegaMoE schedule policies require NPU_ARCH=3510")
    return explicit_queues


def _communication_splits(spec: MegaMoeSpec, explicit_queues: bool) -> tuple[int, int]:
    """Resolve the default communication splits for large arch35 Pull routes."""
    dispatch_split, combine_split = spec.dispatch_split, spec.combine_split
    if (explicit_queues and spec.auto_tokens and spec.lowering == "auto"
            and spec.dispatch_mode == "pull" and spec.transport_engine == "mte"):
        # Coarsen default descriptors when EP already supplies communication
        # concurrency. Keep at least four fragments at large source lengths.
        fragments = max(4, 2 * spec.num_cube_cores // spec.ep_size)
        rows = (spec.plan_tokens + fragments - 1) // fragments
        split = min(_align_capacity(rows), 8 * _COMMUNICATION_SPLIT)
        if dispatch_split == _COMMUNICATION_SPLIT:
            dispatch_split = split
        if combine_split == _COMMUNICATION_SPLIT:
            combine_split = split
    return dispatch_split, combine_split


def _build_runtime_artifacts(
    spec: MegaMoeSpec, weight_grad_dtype: torch.dtype | None = None, *,
    replica_pipeline: bool = False, reserve_merge_workers: bool = False, weight_gradients: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """Build forward/backward graphs and their serialized RuntimeConfig objects."""
    explicit_queues = _uses_explicit_queues(spec)
    task_values = _build_task_values(spec)
    dispatch_split, combine_split = _communication_splits(spec, explicit_queues)
    forward_graph = build_forward_graph(
        task_values,
        dispatch_sv=dispatch_split,
        swiglu_sv=spec.swiglu_split,
        combine_sv=combine_split,
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        num_cube_cores=spec.num_cube_cores,
        activation_parameters=spec.activation_parameters,
        apply_probs_before_fc2=spec.apply_probs_before_fc2,
        expert_weight_layout=spec.expert_weight_layout,
    )
    compact_dispatch = spec.dispatch_mode == "push" or spec.compact_pull
    compact = (not explicit_queues and spec.lowering != "dense" and compact_dispatch
               and spec.intermediate_size < 2048
               and compact_graph(forward_graph, task_values, 2 * spec.num_cube_cores, spec.nominal_schedule))
    if not compact and (spec.lowering == "compact" or spec.nominal_schedule):
        raise ValueError("The requested compact lowering is unavailable for this MegaMoE configuration")
    forward_graph.propagate_splits(task_values)
    attach_view_resolver(forward_graph)
    forward_data = build_forward_config(
        forward_graph,
        task_values,
        spec.rank_id,
        spec.num_cube_cores,
    )
    backward_graph = build_backward_graph(
        task_values,
        dispatch_sv=dispatch_split,
        swiglu_sv=spec.swiglu_split,
        combine_sv=combine_split,
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        num_cube_cores=spec.num_cube_cores,
        activation_parameters=spec.activation_parameters,
        apply_probs_before_fc2=spec.apply_probs_before_fc2,
        expert_weight_layout=spec.expert_weight_layout,
        weight_gradients=weight_gradients,
    )
    if weight_gradients and weight_grad_dtype == torch.float32:
        for name in ("w1_grad", "w2_grad"):
            backward_graph.get_op(name).outputs[0].dtype_size = 4
    if compact:
        compact_graph(backward_graph, task_values, 2 * spec.num_cube_cores, spec.nominal_schedule)
    backward_graph.propagate_splits(task_values)
    attach_view_resolver(backward_graph)
    backward_data = build_backward_config(
        backward_graph,
        task_values,
        spec.rank_id,
        spec.num_cube_cores,
    )
    if explicit_queues:
        forward_data = configure_expert_queues(
            forward_data, forward_graph, spec, forward=True)
        backward_data = configure_expert_queues(
            backward_data, backward_graph, spec, forward=False, bf16_replica_helpers=replica_pipeline)
    else:
        _schedule_arch22(
            spec, task_values, forward_graph, forward_data, backward_graph, backward_data,
            compact=compact, replica_pipeline=replica_pipeline, reserve_merge_workers=reserve_merge_workers,
        )
    return forward_graph, forward_data, backward_graph, backward_data


def _schedule_frozen_bank(forward, backward, spec, home):
    """Keep per-expert GMMs and remove the frozen bank's dW producers."""
    if (spec.architecture != 2201 or spec.batch_experts or spec.dispatch_mode != "push"
            or not 0 < 2 * home <= spec.local_experts):
        raise ValueError("Frozen expert banks require A3 Push and per-expert GMMs")
    cubes = spec.num_cube_cores
    for task_id in forward.cube_task_indices[:forward.task_index_num[0]]:
        forward.all_tasks[task_id].extra_value_1 = GroupedMatmulTaskMode.SINGLE_GROUP
    active = []
    for task_id in backward.cube_task_indices[:backward.task_index_num[0]]:
        task = backward.all_tasks[task_id]
        expert = task.task_index // cubes
        if home <= expert < 2 * home and task.outputs[0].input_position in (6, 18):
            event = task.trigger_event
            if event:
                backward.all_event_num_triggers[event] -= 1
            continue
        task.extra_value_1 = GroupedMatmulTaskMode.SINGLE_GROUP
        active.append(task_id)
    backward.cube_task_indices[:len(active)] = active
    backward.task_index_num[0] = len(active)
    if backward.queue_layout:
        for lane in range(cubes):
            backward.worker_queues[lane].end = len(active)


def _schedule_arch22(
    spec, task_values, forward_graph, forward_data, backward_graph, backward_data, *,
    compact, replica_pipeline, reserve_merge_workers,
) -> None:
    """Configure dependency lookahead, projection waves and replica consumers."""
    policy = MegaMoeSchedulePolicy(
        vector_ready_queue=bool(compact),
        vector_ready_depth=256 if spec.ready_depth is None else spec.ready_depth,
        pipeline_vector=bool(compact) and not spec.batch_experts,
        pipeline_cube=bool(compact) and not spec.batch_experts,
        batch_experts=spec.batch_experts,
        dependency_poll_interval=FAST_DEPENDENCY_POLL_INTERVAL_US,
    )
    backward_policy = policy
    if replica_pipeline:
        # Replica gradients require complete Cube projection waves. Interleaving
        # can hide peer dispatches behind tasks that depend on those waves.
        workers = spec.num_cube_cores if reserve_merge_workers else backward_data.num_workers
        fits_window = backward_data.task_index_num[1] <= workers * policy.vector_ready_depth
        backward_policy = replace(policy, pipeline_cube=False, pipeline_vector=policy.pipeline_vector and fits_window)
    for graph, config, schedule, forward in (
        (forward_graph, forward_data, policy, True), (backward_graph, backward_data, backward_policy, False),
    ):
        schedule.apply(config, graph, task_values, spec.num_cube_cores, forward=forward)
        if replica_pipeline and not schedule.pipeline_cube:
            for task_id in config.cube_task_indices[:config.task_index_num[0]]:
                config.all_tasks[task_id].extra_value_1 = GroupedMatmulTaskMode.SINGLE_GROUP
    if compact and reserve_merge_workers:
        end = backward_data.task_index_num[1]
        for worker, queue in enumerate(backward_data.worker_queues[spec.num_cube_cores:]):
            queue.begin = min(worker // 2, end) if worker % 2 else end
            queue.stride = spec.num_cube_cores


def _prepare_diagnostics(
    spec: MegaMoeSpec,
    forward_graph: ComputeGraph,
    forward_config: Any,
    backward_graph: ComputeGraph,
    backward_config: Any,
    device: Any,
    *,
    replica_pipeline: bool,
) -> tuple[MegaKernelDiagnostics, MegaKernelDiagnostics]:
    """Bind forward/backward plans to the public diagnostics integration API."""
    topology = _build_task_values(spec)
    topology.rank_id = spec.rank_id
    options = {
        "kernel_name": "mega_moe",
        "graph_adapter": _adapt_mega_moe_diagnostic_graph,
        "device": device,
        "rank": dist.get_rank() if dist.is_initialized() else spec.rank_id,
        **_mega_moe_owner_options(topology, num_cube_cores=spec.num_cube_cores),
    }
    forward_options, backward_options = {}, {}
    if replica_pipeline:
        options.update(profile_extra_stages=REPLICA_TRACE_STAGES, profile_extra_aic_records_per_task=1)
        forward_options["profile_extra_aiv_records_per_worker"] = 2
        # Per projection: weight publication, reduce, longest ready wait, drain, publish and at
        # most one ACK wait per guest. The physical width bounds guest slots.
        backward_options["profile_extra_aiv_records_per_worker"] = 2 * (5 + spec.local_experts)
    return (
        prepare_mega_kernel_diagnostics(
            forward_graph, forward_config,
            parameter_count=PROBABILITY_POSITION_FORWARD + 1 if spec.apply_probs_before_fc2 else 16,
            **options, **forward_options),
        prepare_mega_kernel_diagnostics(
            backward_graph, backward_config,
            parameter_count=PROBABILITY_POSITION_BACKWARD + 1 if spec.apply_probs_before_fc2 else 20,
            **options, **backward_options),
    )


def _gradient_tilings(spec, backward_graph, device, gmm_options, weight_gradients):
    """Bind all three ABI slots even when the plan omits weight-gradient tasks."""
    act_grad_tiling = _tensor_from_bytes(
        get_act_grad_tiling_bytes(backward_graph.get_op("act_grad").split_value, **gmm_options), device)
    # The existing native ABI requires tiling tensors for both dW slots.
    # The input-gradient graph has no task that dereferences those slots.
    w1_grad_tiling = w2_grad_tiling = act_grad_tiling
    if weight_gradients:
        w1_grad_tiling = _tensor_from_bytes(
            get_w1_grad_tiling_bytes(backward_graph.get_op("w1_grad").split_value,
                                    expert_weight_layout=spec.expert_weight_layout, **gmm_options), device)
        w2_grad_tiling = _tensor_from_bytes(
            get_w2_grad_tiling_bytes(backward_graph.get_op("w2_grad").split_value,
                                    expert_weight_layout=spec.expert_weight_layout, **gmm_options), device)
    return act_grad_tiling, w1_grad_tiling, w2_grad_tiling


def _validate_gradient_plan(spec, weight_grad_dtype, replica_pipeline, reserve_merge_workers, weight_gradients):
    """Keep the replica protocol consistent with the gradient tasks present in the graph."""
    if weight_grad_dtype not in (None, torch.float32):
        raise ValueError("Partial expert gradients support only the native dtype or FP32")
    if replica_pipeline and (spec.architecture not in (2201, 3510) or spec.batch_experts):
        raise ValueError("BF16 replica pipeline requires per-expert GMMs")
    if replica_pipeline and spec.architecture == 3510 and weight_grad_dtype != torch.float32:
        raise ValueError("Ascend950 BF16 replica TN requires FP32 weight gradients")
    if reserve_merge_workers and not (replica_pipeline and weight_gradients):
        raise ValueError("Replica merge workers require a split-weight plan with weight gradients")


def build_mega_moe_plan(
    spec: MegaMoeSpec, device: Any, *, weight_grad_dtype: torch.dtype | None = None,
    replica_pipeline: bool = False, reserve_merge_workers: bool = False, weight_gradients: bool = True,
    frozen_home_experts: int = 0,
) -> MegaMoePlan:
    """Build trimmed dense forward/backward runtime images without fusion slots.

    Args:
        spec: Validated local-token and expert topology specification.
        device: NPU device receiving serialized descriptors and tiling tensors.
        weight_grad_dtype: Keep partial expert weight gradients in FP32.
        replica_pipeline: Use one GMM group per split weight destination.
        reserve_merge_workers: Give the even AIV lanes to owner gradient consumers.

    Returns:
        Rank-local forward and backward runtime resources.
    """
    _validate_gradient_plan(spec, weight_grad_dtype, replica_pipeline, reserve_merge_workers, weight_gradients)
    forward_graph, forward_config, backward_graph, backward_config = _build_runtime_artifacts(
        spec, weight_grad_dtype, replica_pipeline=replica_pipeline, reserve_merge_workers=reserve_merge_workers,
        weight_gradients=weight_gradients)
    if frozen_home_experts:
        _schedule_frozen_bank(forward_config, backward_config, spec, frozen_home_experts)
    fwd_diagnostics, bwd_diagnostics = _prepare_diagnostics(
        spec, forward_graph, forward_config, backward_graph, backward_config, device, replica_pipeline=replica_pipeline,
    )
    gmm_options = {
        "hidden_size": spec.hidden_size,
        "intermediate_size": spec.intermediate_size,
        "num_groups": (1 if replica_pipeline or frozen_home_experts or (
                       not spec.batch_experts and hasattr(forward_graph.get_op("dispatch"), "compact_lanes"))
                       else spec.local_experts),
        "num_cube_cores": spec.num_cube_cores,
    }
    act_grad_tiling, w1_grad_tiling, w2_grad_tiling = _gradient_tilings(
        spec, backward_graph, device, gmm_options, weight_gradients)
    return MegaMoePlan(
        spec=spec,
        event_counter_bytes=forward_config.event_capacity * 4,
        replay={name: _tensor_from_bytes(image, device) for name, image in replay_images(
            spec, forward_graph, forward_config, _build_task_values(spec))},
        weight_grad_dtype=weight_grad_dtype,
        weight_gradients=weight_gradients,
        reuse_backward_dispatch=weight_gradients and can_reuse_backward_dispatch(
            backward_config, spec.local_experts, spec.num_cube_cores,
        ),
        forward_graph=forward_graph,
        fwd_diagnostics=fwd_diagnostics,
        up_proj_tiling=_tensor_from_bytes(
            get_up_proj_tiling_bytes(forward_graph.get_op("up_proj").split_value, **gmm_options),
            device,
        ),
        swiglu_tiling=_tensor_from_bytes(
            prepare_activation_tiling(
                spec.activation_parameters, intermediate_size=spec.intermediate_size,
                num_cube_cores=spec.num_cube_cores,
                backward=False, rows_per_task=forward_graph.get_op("activation").split_value,
            ),
            device,
        ),
        down_proj_tiling=_tensor_from_bytes(
            get_down_proj_tiling_bytes(forward_graph.get_op("down_proj").split_value, **gmm_options),
            device,
        ),
        backward_graph=backward_graph,
        bwd_diagnostics=bwd_diagnostics,
        act_grad_tiling=act_grad_tiling,
        gate_grad_tiling=_tensor_from_bytes(
            get_gate_grad_tiling_bytes(backward_graph.get_op("gate_grad").split_value, **gmm_options),
            device,
        ),
        w1_grad_tiling=w1_grad_tiling,
        w2_grad_tiling=w2_grad_tiling,
        swiglu_grad_tiling=_tensor_from_bytes(
            prepare_activation_tiling(
                spec.activation_parameters, intermediate_size=spec.intermediate_size,
                num_cube_cores=spec.num_cube_cores,
                backward=True, rows_per_task=backward_graph.get_op("activation").split_value,
            ),
            device,
        ),
    )
