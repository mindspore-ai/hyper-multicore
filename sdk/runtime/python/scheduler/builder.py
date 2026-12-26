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
"""
Standalone RuntimeConfig builder.

build_runtime_config() is the generic framework entry point for converting a
ComputeGraph and its partition into a binary RuntimeConfigC.  It omits
graph-specific post-processing (add_terminate, revise_task_queue, etc.) — call
build_config_for_rank() from a model's gen_runtime_data.py for full generation.
"""
from typing import Protocol

from hyper_multicore._core_spec import DEFAULT_CORE_SPEC
from hyper_multicore.scheduler.config import (
    ATOMIC_ADD_VALUE_LEN,
    EVENT_INVALID_ID,
    MIN_EVENT_CAPACITY,
    TaskAiCoreType,
    TaskDescC,
    RuntimeConfigC,
)
from hyper_multicore.scheduler._core.graph import TilePartition
from hyper_multicore.scheduler._core.writer import TaskSpan, compile_plan
from hyper_multicore.scheduler.graph import ComputeGraph
from hyper_multicore.scheduler.task_block import fill_task_block
from hyper_multicore.scheduler.runtime import allocate_runtime_config


class RankPartition(Protocol):
    """Component-owned fill state for graphs using a per-rank task builder."""

    @property
    def group_count(self) -> int:
        """Number of group-list entries reserved per worker."""

    def prepare_rank(self, rank_id: int) -> None:
        """Initialize all counters for the target rank."""


def allocate_graph_config(graph: ComputeGraph, tsv: RankPartition,
                          num_cube_cores: int = DEFAULT_CORE_SPEC.num_cube_cores, *,
                          event_capacity: int = MIN_EVENT_CAPACITY) -> RuntimeConfigC:
    """Allocate graph tasks plus the terminal before any fill operation.

    Args:
        graph: Graph after split propagation.
        tsv: Topology supplying the size of per-worker group-list scratch.
        num_cube_cores: Available Cube workers whose group lists need scratch.
        event_capacity: Resolved number of event slots for the graph.

    Returns:
        Zero-initialized runtime with sufficient task, queue and event slots.
    """
    required = 1 + sum(op.task_num for op in graph.topological_sort())
    config = allocate_runtime_config(
        required, event_capacity, tsv.group_count,
        num_workers=2 * num_cube_cores,
    )
    config.task_validator = graph.task_validator
    return config


def _write_span(cfg: RuntimeConfigC, span: TaskSpan) -> None:
    """Lower a static batch to the existing descriptor format in one block."""
    task = TaskDescC()
    task.task_type = span.opcode
    task.task_aicore_type = span.core
    task.task_split_num = len(span.ids)
    task.task_split_value = span.split_value
    task.dependency_poll_interval_us = span.poll_interval_us
    block = fill_task_block(cfg, span.ids.start, len(span.ids), task)
    block["task_index"] = range(len(span.ids))
    block["dependent_event"] = [EVENT_INVALID_ID if event is None else event for event in span.waits]
    block["trigger_event"] = [EVENT_INVALID_ID if event is None else event for event in span.signals]


def _build_tile_config(graph: ComputeGraph, cubes: int, capacity: int) -> RuntimeConfigC:
    """Adapt component fills and preserve the single-group layout of the wire ABI."""
    cube = TaskAiCoreType.TASK_AICORE_CUBE
    vector = TaskAiCoreType.TASK_AICORE_VECTOR
    plan = compile_plan(
        graph, lambda node, writer: node.fill_config.fill(writer, node),
        workers={cube: cubes, vector: 2 * cubes},
        event_capacity=capacity - ATOMIC_ADD_VALUE_LEN + 1,
    )
    count = sum(len(span.ids) for span in plan.spans)
    cfg = allocate_runtime_config(count + 1, capacity, 1, num_workers=2 * cubes)
    cfg.task_validator = graph.task_validator
    cfg.task_num = count
    cfg.atomic_add_values[0] = 1
    for span in plan.spans:
        _write_span(cfg, span)
    for event, threshold in plan.thresholds:
        cfg.all_event_num_triggers[event] = threshold
    queues = {cube: (0, cfg.cube_task_indices), vector: (1, cfg.vector_task_indices)}
    for core, ids in plan.queues:
        index, queue = queues[core]
        cfg.task_index_num[index] = len(ids)
        queue[:len(ids)] = ids
    return cfg


def build_runtime_config(graph: ComputeGraph, tsv: RankPartition | TilePartition,
                         rank_id: int = 0,
                         num_cube_cores: int = DEFAULT_CORE_SPEC.num_cube_cores, *,
                         event_capacity: int = MIN_EVENT_CAPACITY) -> RuntimeConfigC:
    """
    Build RuntimeConfigC for a single rank from a ComputeGraph.

    Args:
        graph: A fully-built ComputeGraph after propagate_splits() has been called.
        tsv: Component tile partition or legacy distributed topology.
        rank_id: Target rank (written to tsv.rank_id before filling).
        num_cube_cores: Number of Cube workers.
        event_capacity: Resolved number of event slots for the graph.

    Returns:
        RuntimeConfigC ready to be serialized with serialize_runtime_config(cfg).
    """
    if isinstance(tsv, TilePartition):
        return _build_tile_config(graph, num_cube_cores, event_capacity)
    cfg = allocate_graph_config(graph, tsv, num_cube_cores, event_capacity=event_capacity)
    tsv.prepare_rank(rank_id)
    nodes = graph.topological_sort()
    for op in nodes:
        op.fill_config.fill(cfg, op, tsv)

    cfg.task_num = sum(op.task_num for op in nodes)
    cfg.atomic_add_values[0] = 1
    return cfg
