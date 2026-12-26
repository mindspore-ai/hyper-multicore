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
"""Pure AIC/AIV token-tile task graph for shifted Single-Pass HyperMegaMhc."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from hyper_multicore.runtime import PlanWriter, TilePartition, task_binding
from hyper_multicore.scheduler import (
    ATOMIC_ADD_VALUE_LEN, ComputeGraph, MIN_EVENT_CAPACITY, OpType, OperatorNode, SplitSpec, TaskAiCoreType,
    TaskType, TensorSpec,
)


DEFAULT_TOKEN_TILE = 32
_STAGE1_BS_FACTOR = 32
POST_DONE_EVENT = 0
NORM_EVENT_BASE = 1


@dataclass(frozen=True)
class MegaMhcEventLayout:
    """Contiguous event ranges for one shape-bound pipeline."""

    post_done: int
    norm_base: int
    input_mix_base: int
    projection_base: int
    final: int
    event_count: int


def build_event_layout(tile_count: int) -> MegaMhcEventLayout:
    """Return event IDs for a six-stage, per-token-tile pipeline.

    Args:
        tile_count: Number of logical token tiles.
    """
    if tile_count <= 0:
        raise ValueError(f"tile_count must be positive, got {tile_count}.")
    input_mix_base = NORM_EVENT_BASE + tile_count
    projection_base = input_mix_base + tile_count
    final = projection_base + tile_count
    event_count = final + ATOMIC_ADD_VALUE_LEN
    if event_count > MIN_EVENT_CAPACITY:
        raise ValueError(
            f"HyperMegaMhc needs {event_count} events for {tile_count} token tiles, "
            f"but RuntimeConfig supports only {MIN_EVENT_CAPACITY}."
        )
    return MegaMhcEventLayout(
        post_done=POST_DONE_EVENT,
        norm_base=NORM_EVENT_BASE,
        input_mix_base=input_mix_base,
        projection_base=projection_base,
        final=final,
        event_count=event_count,
    )


def resolve_token_tile(token_count: int, requested_tile: int, num_cube_cores: int) -> int:
    """Choose an aligned tile that fits event and native Stage1 workspace limits.

    Args:
        token_count: Total flattened token count.
        requested_tile: Preferred token count per task.
        num_cube_cores: Number of Cube cores.
    """
    if token_count <= 0 or requested_tile <= 0 or num_cube_cores <= 0:
        raise ValueError(
            "token_count, requested_tile, and num_cube_cores must all be positive, "
            f"got {(token_count, requested_tile, num_cube_cores)}."
        )
    max_tiles = (MIN_EVENT_CAPACITY - NORM_EVENT_BASE - ATOMIC_ADD_VALUE_LEN) // 3
    minimum_tile = (token_count + max_tiles - 1) // max_tiles
    minimum_tile = (minimum_tile + _STAGE1_BS_FACTOR - 1) // _STAGE1_BS_FACTOR * _STAGE1_BS_FACTOR
    token_tile = max(requested_tile, minimum_tile)
    token_tile = (token_tile + _STAGE1_BS_FACTOR - 1) // _STAGE1_BS_FACTOR * _STAGE1_BS_FACTOR
    stage1_workspace_rows = 4 * num_cube_cores * _STAGE1_BS_FACTOR
    if token_tile > stage1_workspace_rows:
        raise ValueError(
            f"token tile {token_tile} exceeds the native Stage1 X-cast workspace capacity "
            f"of {stage1_workspace_rows} rows."
        )
    return token_tile


def _order_waves(writer: PlanWriter, tile_count: int, wave_size: int) -> None:
    """Fill Projection gaps with NormCast/InputMix/RMSNorm waves before Mapping."""
    ids = {span.opcode: span.ids for span in writer.spans}
    order = list(ids[TaskType.TASK_MHC_POST])
    stages = (TaskType.TASK_MHC_NORM_CAST, TaskType.TASK_MHC_INPUT_MIX, TaskType.TASK_RMS_NORM)
    for start in range(0, tile_count, wave_size):
        for stage in stages:
            order.extend(ids[stage][start:start + wave_size])
    order.extend(ids[TaskType.TASK_MHC_MAPPING])
    writer.reorder(TaskAiCoreType.TASK_AICORE_VECTOR, order)


@dataclass(frozen=True)
class _ForwardFill:
    """The component owns its ring reuse dependencies and vector wave order."""

    stage: TaskType
    ring_slots: int = 0
    wave_size: int = 0

    def fill(self, writer: PlanWriter, op: OperatorNode) -> None:
        """Emit one stage using the shared tile partition."""
        count = op.task_num
        layout = build_event_layout(count)
        norm = range(layout.norm_base, layout.norm_base + count)
        projection = range(layout.projection_base, layout.projection_base + count)
        mix = range(layout.input_mix_base, layout.input_mix_base + count)
        if self.stage == TaskType.TASK_MHC_POST:
            waits, signals = None, layout.post_done
        elif self.stage == TaskType.TASK_MHC_NORM_CAST:
            waits = (layout.post_done if i < self.ring_slots else projection[i - self.ring_slots]
                     for i in range(count))
            signals = norm
        elif self.stage == TaskType.TASK_MHC_PROJECTION:
            waits, signals = norm, projection
        elif self.stage == TaskType.TASK_MHC_INPUT_MIX:
            waits, signals = norm, mix
        elif self.stage == TaskType.TASK_MHC_MAPPING:
            waits, signals = projection, layout.final
        elif self.stage == TaskType.TASK_RMS_NORM:
            waits, signals = mix, layout.final
        else:
            raise ValueError(f"Unexpected forward stage {self.stage}")
        writer.emit(*task_binding("HyperMegaMhc", self.stage.name), count, op.split_value, waits=waits, signals=signals)
        if self.stage == TaskType.TASK_RMS_NORM:
            _order_waves(writer, count, self.wave_size)


def _assemble_forward_graph(
    partition: TilePartition,
    post: OperatorNode,
    norm_cast: OperatorNode,
    projection: OperatorNode,
    input_mix: OperatorNode,
    rms_norm: OperatorNode,
    mapping: OperatorNode,
) -> ComputeGraph:
    """Connect the forward stages and resolve their task splits."""
    graph = ComputeGraph()
    for operator in (post, norm_cast, projection, input_mix, rms_norm, mapping):
        graph.add_op(operator)
    graph.add_edge(post, norm_cast).add_edge(norm_cast, projection).add_edge(projection, mapping)
    graph.add_edge(norm_cast, input_mix).add_edge(input_mix, rms_norm)
    graph.propagate_splits(partition)
    return graph


def _make_post_and_norm_cast(
    residual: TensorSpec,
    updated_residual: TensorSpec,
    normalized: TensorSpec,
    token_tile: int,
    task_num_fn: Callable[[TilePartition], int],
    ring_slots: int,
) -> tuple[OperatorNode, OperatorNode]:
    """Create the two opening AIV stages."""
    post = OperatorNode(
        name="mhc_post",
        op_type=OpType.MHC_POST,
        inputs=[residual],
        outputs=[updated_residual],
        param_positions=[1, 12],
        split_value=token_tile,
        split_spec=SplitSpec(None, task_num_fn, [0]),
        tiling_position=18,
        fill_config=_ForwardFill(TaskType.TASK_MHC_POST),
        diagnostic_stage_name="MhcPost",
    )
    norm_cast = OperatorNode(
        name="mhc_norm_cast",
        op_type=OpType.MHC_NORM_CAST,
        inputs=[updated_residual],
        outputs=[normalized],
        param_positions=[12, 17],
        split_value=token_tile,
        split_spec=SplitSpec(None, task_num_fn, [0]),
        tiling_position=18,
        fill_config=_ForwardFill(TaskType.TASK_MHC_NORM_CAST, ring_slots=ring_slots),
        diagnostic_stage_name="MhcNormCast",
    )
    return post, norm_cast


def build_mega_mhc_graph(
    token_count: int,
    hidden_size: int,
    num_cube_cores: int,
    token_tile: int = DEFAULT_TOKEN_TILE,
) -> tuple[ComputeGraph, TilePartition]:
    """Build the overlapped Projection and shifted InputMix/RMSNorm token pipeline.

    Args:
        token_count: Total flattened token count.
        hidden_size: Hidden dimension.
        num_cube_cores: Number of Cube cores.
        token_tile: Preferred token count per task.
    """
    if token_count <= 0 or hidden_size <= 0 or num_cube_cores <= 0:
        raise ValueError(
            "token_count, hidden_size, and num_cube_cores must all be positive, "
            f"got {(token_count, hidden_size, num_cube_cores)}."
        )
    token_tile = resolve_token_tile(token_count, token_tile, num_cube_cores)
    partition = TilePartition(token_count, token_tile)
    tile_count = partition.count
    build_event_layout(tile_count)
    stage1_workspace_rows = 4 * num_cube_cores * _STAGE1_BS_FACTOR
    ring_slots = min(tile_count, stage1_workspace_rows // token_tile)

    residual = TensorSpec("residual", [token_count, 4, hidden_size], 1)
    updated_residual = TensorSpec("updated_residual", [token_count, 4, hidden_size], 12)
    normalized = TensorSpec("normalized", [token_tile, 4, hidden_size], 17, dtype_size=4)
    projection = TensorSpec("projection", [token_count, 24], 17, dtype_size=4)
    mappings = TensorSpec("mappings", [token_count, 24], 13, dtype_size=4)
    mixed_input = TensorSpec("mixed_input", [token_count, hidden_size], 17)
    block_input = TensorSpec("block_input", [token_count, hidden_size], 16)

    def task_num_fn(tsv: TilePartition) -> int:
        """Return the token tile count shared by all forward stages.

        Args:
            tsv: Resolved tile partition.
        """
        return tsv.count

    post, norm_cast = _make_post_and_norm_cast(
        residual,
        updated_residual,
        normalized,
        token_tile,
        task_num_fn,
        ring_slots,
    )
    projection_op = OperatorNode(
        name="mhc_projection",
        op_type=OpType.MHC_PROJECTION,
        inputs=[normalized],
        outputs=[projection],
        param_positions=[17],
        split_value=token_tile,
        split_spec=SplitSpec(None, task_num_fn, [0]),
        tiling_position=18,
        fill_config=_ForwardFill(TaskType.TASK_MHC_PROJECTION),
        diagnostic_stage_name="MhcProjection",
    )
    input_mix = OperatorNode(
        name="mhc_input_mix",
        op_type=OpType.MHC_INPUT_MIX,
        inputs=[updated_residual],
        outputs=[mixed_input],
        param_positions=[12, 2, 17],
        split_value=token_tile,
        split_spec=SplitSpec(None, task_num_fn, [0]),
        tiling_position=18,
        fill_config=_ForwardFill(TaskType.TASK_MHC_INPUT_MIX),
        diagnostic_stage_name="MhcInputMix",
    )
    rms_norm = OperatorNode(
        name="mhc_rms_norm",
        op_type=OpType.RMS_NORM,
        inputs=[mixed_input],
        outputs=[block_input],
        param_positions=[16],
        split_value=token_tile,
        split_spec=SplitSpec(None, task_num_fn, [0]),
        tiling_position=18,
        fill_config=_ForwardFill(TaskType.TASK_RMS_NORM, wave_size=2 * num_cube_cores),
        diagnostic_stage_name="ShiftedRmsNorm",
    )
    mapping = OperatorNode(
        name="mhc_mapping",
        op_type=OpType.MHC_MAPPING,
        inputs=[projection, updated_residual],
        outputs=[mappings],
        param_positions=[17, 12, 13],
        split_value=token_tile,
        split_spec=SplitSpec(None, task_num_fn, [0]),
        tiling_position=18,
        fill_config=_ForwardFill(TaskType.TASK_MHC_MAPPING),
        diagnostic_stage_name="MhcMapping/Sinkhorn",
    )
    graph = _assemble_forward_graph(
        partition, post, norm_cast, projection_op, input_mix, rms_norm, mapping
    )
    return graph, partition
