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
ComputeGraph + TaskSplitValue into a binary RuntimeConfigC.  It omits
graph-specific post-processing (add_terminate, revise_task_queue, etc.) — call
build_config_for_rank() from a model's gen_runtime_data.py for full generation.
"""
from hyper_multicore._core_spec import DEFAULT_CORE_SPEC
from hyper_multicore.scheduler.config import (
    MIN_EVENT_CAPACITY,
    RuntimeConfigC,
    TaskSplitValue,
    init_task_split_value,
)
from hyper_multicore.scheduler.graph import ComputeGraph
from hyper_multicore.scheduler.runtime import allocate_runtime_config


def allocate_graph_config(graph: ComputeGraph, tsv: TaskSplitValue,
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
        required, event_capacity, tsv.single_rank_expert_num,
        num_workers=2 * num_cube_cores,
    )
    config.task_validator = graph.task_validator
    return config


def build_runtime_config(graph: ComputeGraph, tsv: TaskSplitValue,
                         rank_id: int = 0,
                         num_cube_cores: int = DEFAULT_CORE_SPEC.num_cube_cores, *,
                         event_capacity: int = MIN_EVENT_CAPACITY) -> RuntimeConfigC:
    """
    Build RuntimeConfigC for a single rank from a ComputeGraph.

    Args:
        graph: A fully-built ComputeGraph after propagate_splits() has been called.
        tsv:   TaskSplitValue with TP/EP/seq topology.
        rank_id: Target rank (written to tsv.rank_id before filling).
        num_cube_cores: Number of Cube workers.
        event_capacity: Resolved number of event slots for the graph.

    Returns:
        RuntimeConfigC ready to be serialized with serialize_runtime_config(cfg).
    """
    cfg = allocate_graph_config(graph, tsv, num_cube_cores, event_capacity=event_capacity)
    cfg.num_workers    = 2 * num_cube_cores

    init_task_split_value(tsv)
    tsv.rank_id = rank_id

    for op in graph.topological_sort():
        op.fill_config.fill(cfg, op, tsv)

    cfg.task_num = sum(op.task_num for op in graph.topological_sort())
    cfg.atomic_add_values[0] = 1
    return cfg
