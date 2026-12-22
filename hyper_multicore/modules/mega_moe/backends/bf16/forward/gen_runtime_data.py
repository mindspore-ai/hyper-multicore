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
Forward pass: generate RuntimeConfig binary files and tiling binary files.

Usage:
    python gen_runtime_data.py [--tp 4] [--ep 4] [--seq_size 8192]
                               [--all_expert_num 32] [--top_k 8]
                               [--output_dir mega_moe_tp4_ep4_910b]

Outputs (rank-independent):
    <output_dir>/up_proj_tiling.bin
    <output_dir>/swiglu_tiling.bin
    <output_dir>/down_proj_tiling.bin
    <output_dir>/all_event_counters.bin   graph-sized int32 zeros (at least 4 KB)
    <output_dir>/gmm_workspace.bin        256 MiB zeros

Outputs (per rank):
    <output_dir>/runtime_config_input_rank_<i>.bin
"""
import argparse
from dataclasses import dataclass
import os

from hyper_multicore.modules.mega_moe.backends.bf16.activation import prepare_activation_tiling
from hyper_multicore.modules.mega_moe.numerics import SiTUGLUParameters, SwiGLUParameters
from hyper_multicore._core_spec import DEFAULT_CORE_SPEC
from hyper_multicore.modules.mega_moe.backends.bf16.forward.graph import (
    build_forward_graph,
)
from hyper_multicore.modules.mega_moe.backends.bf16.forward.tiling_tables import (
    get_down_proj_tiling_bytes,
    get_up_proj_tiling_bytes,
)
from hyper_multicore.modules.mega_moe.spec import expert_event_layout
from hyper_multicore.scheduler.builder import allocate_graph_config
from hyper_multicore.scheduler.config import (
    RuntimeConfigC,
    TaskSplitValue,
    configure_ready_handshake,
    event_workspace_bytes,
    init_task_split_value,
    validate_runtime_config,
)
from hyper_multicore.scheduler.graph import ComputeGraph
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.scheduler import revise_task_queue
from hyper_multicore.tasks.utils import add_dynamic_data, add_terminate


@dataclass(frozen=True)
class _GenerationContext:
    """Prepared arguments, topology and graph for forward data generation."""

    args: argparse.Namespace
    task_values: TaskSplitValue
    graph: ComputeGraph
    activation: SwiGLUParameters | SiTUGLUParameters


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for forward data generation."""
    p = argparse.ArgumentParser()
    p.add_argument('--tp',                type=int, default=4)
    p.add_argument('--ep',                type=int, default=4)
    p.add_argument('--seq_size',          type=int, default=8192)
    p.add_argument('--all_expert_num',    type=int, default=32)
    p.add_argument('--top_k',             type=int, default=8)
    p.add_argument('--hidden_size',       type=int, default=7168,
                   help='Model hidden dimension (e.g. 7168 for Qwen3-235B)')
    p.add_argument('--intermediate_size', type=int, default=2048,
                   help='FFN intermediate dimension after SwiGLU halving (half of up-proj output, e.g. 2048)')
    p.add_argument('--dtype_size',        type=int, default=2,
                   help='Activation bytes per element: bf16=2, fp32=4')
    p.add_argument('--num_cube_cores',    type=int, default=DEFAULT_CORE_SPEC.num_cube_cores,
                   help=f'Number of Cube cores (default: {DEFAULT_CORE_SPEC.num_cube_cores})')
    p.add_argument('--output_dir',        type=str,
                   default='mega_moe_tp4_ep4_910b')
    p.add_argument('--situ_beta', type=float, help='Select BF16 SiTUGLU with this gate scale')
    p.add_argument('--situ_linear_beta', type=float, default=0.0, help='Optional up-branch tanh scale')
    return p.parse_args()


def build_config_for_rank(graph: ComputeGraph, tsv: TaskSplitValue, rank_id: int,
                          num_cube_cores: int = DEFAULT_CORE_SPEC.num_cube_cores) -> RuntimeConfigC:
    """Build RuntimeConfig for a single rank.

    Args:
        graph: Propagated forward compute graph.
        tsv: Task split values for the target topology.
        rank_id: Rank-local identifier.
        num_cube_cores: Available cube-core count.

    Returns:
        Validated runtime image including transport handshakes and profiler metadata.
    """
    event_capacity, _ = expert_event_layout(tsv.all_expert_num, tsv.ep)
    cfg = allocate_graph_config(graph, tsv, num_cube_cores, event_capacity=event_capacity)
    cfg.num_workers    = 2 * num_cube_cores   # A 1:2 mixed launch uses two AIVs per Cube.

    init_task_split_value(tsv)
    tsv.rank_id = rank_id   # C++ forward never sets rank_id; all ranks use default 0

    # Fill tasks in topological order
    ordered = graph.topological_sort()
    for op in ordered:
        op.fill_config.fill(cfg, op, tsv)

    # task_num_all = sum of all op tasks (no +1 for terminate)
    task_num_all = sum(op.task_num for op in ordered)

    dispatch_op = graph.get_op("dispatch")
    activation_op = graph.get_op("activation")
    if ordered[-1] is activation_op:
        # No down-projection consumes per-expert activation credits. The terminal
        # event must instead wait for every activation, including empty tiles.
        remaining = activation_op.task_num
        for idx in range(task_num_all - remaining, task_num_all):
            cfg.all_tasks[idx].trigger_event = tsv.all_event_num
        tsv.pre_pre_event_num = tsv.all_event_num - 1
        tsv.pre_event_num = tsv.all_event_num
        add_terminate(cfg, tsv, remaining)
        combine_tasks = 0
    else:
        combine_tasks = graph.get_op("combine").task_num
        add_terminate(cfg, tsv, combine_tasks // tsv.ep * tsv.ep)
    revise_task_queue(cfg, tsv, dispatch_op.task_num, activation_op.task_num, combine_tasks)
    add_dynamic_data(cfg, tsv, dynamic_input_position=6)

    cfg.task_num = task_num_all
    cfg.atomic_add_values[0] = 1
    configure_ready_handshake(cfg, tsv)
    validate_runtime_config(cfg, tsv, num_cube_cores)
    return cfg


def write_bin(path: str, data: bytes) -> None:
    """Write binary data to a file, creating parent directories if needed.

    Args:
        path: Destination file path.
        data: Serialized payload bytes.
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)
    print(f"  wrote {len(data):>10,} bytes → {path}")


def _prepare_generation(args: argparse.Namespace) -> _GenerationContext:
    """Build and propagate the forward graph from command-line arguments."""
    task_values = TaskSplitValue(
        tp=args.tp, ep=args.ep,
        seq_size=args.seq_size,
        all_expert_num=args.all_expert_num,
        top_k=args.top_k,
    )
    if args.situ_beta is None and args.situ_linear_beta:
        raise ValueError("situ_linear_beta requires situ_beta")
    activation = (SwiGLUParameters() if args.situ_beta is None
                  else SiTUGLUParameters(beta=args.situ_beta, linear_beta=args.situ_linear_beta))
    if isinstance(activation, SiTUGLUParameters) and args.dtype_size != 2:
        raise ValueError("SiTUGLU requires BF16 inputs")
    graph = build_forward_graph(task_values,
                                dispatch_sv=128,  up_proj_sv=4096,
                                swiglu_sv=128,    down_proj_sv=4096,
                                combine_sv=128,
                                hidden_size=args.hidden_size,
                                intermediate_size=args.intermediate_size,
                                dtype_size=args.dtype_size,
                                num_cube_cores=args.num_cube_cores, activation_parameters=activation)
    graph.propagate_splits(task_values)
    return _GenerationContext(args, task_values, graph, activation)


def _describe_graph(context: _GenerationContext) -> None:
    """Print the resolved forward task counts."""
    args = context.args
    graph = context.graph

    dispatch_op  = graph.get_op("dispatch")
    up_proj_op   = graph.get_op("up_proj")
    activation_op = graph.get_op("activation")
    down_proj_op = graph.get_op("down_proj")
    combine_op   = graph.get_op("combine")

    print(f"[fwd] tp={args.tp} ep={args.ep} seq={args.seq_size} "
          f"E={args.all_expert_num} topk={args.top_k}")
    print(f"      dispatch={dispatch_op.task_num}  up_proj={up_proj_op.task_num}  "
          f"{activation_op.name}={activation_op.task_num}  down_proj={down_proj_op.task_num}  "
          f"combine={combine_op.task_num}")


def _write_tiling_files(context: _GenerationContext) -> None:
    """Write all rank-independent forward tiling files."""
    args = context.args
    graph = context.graph
    num_groups = context.task_values.single_rank_expert_num
    up_proj_op = graph.get_op("up_proj")
    activation_op = graph.get_op("activation")
    down_proj_op = graph.get_op("down_proj")
    up_proj_bytes   = get_up_proj_tiling_bytes(up_proj_op.split_value,
                                               hidden_size=args.hidden_size,
                                               intermediate_size=args.intermediate_size,
                                               num_groups=num_groups,
                                               num_cube_cores=args.num_cube_cores)
    down_proj_bytes = get_down_proj_tiling_bytes(down_proj_op.split_value,
                                                 hidden_size=args.hidden_size,
                                                 intermediate_size=args.intermediate_size,
                                                 num_groups=num_groups,
                                                 num_cube_cores=args.num_cube_cores)
    swiglu_bytes    = prepare_activation_tiling(
        context.activation, backward=False, rows_per_task=activation_op.split_value,
        intermediate_size=args.intermediate_size, num_cube_cores=args.num_cube_cores,
    )

    write_bin(os.path.join(args.output_dir, 'up_proj_tiling.bin'), up_proj_bytes)
    write_bin(os.path.join(args.output_dir, 'swiglu_tiling.bin'), swiglu_bytes)
    write_bin(os.path.join(args.output_dir, 'down_proj_tiling.bin'), down_proj_bytes)


def _write_common_buffers(context: _GenerationContext) -> None:
    """Write event-counter and GMM workspace payloads."""
    task_values = context.task_values
    output_dir = context.args.output_dir
    event_capacity, _ = expert_event_layout(task_values.all_expert_num, task_values.ep)
    write_bin(os.path.join(output_dir, 'all_event_counters.bin'),
              bytes(event_workspace_bytes(task_values.ep, event_capacity)))
    write_bin(os.path.join(output_dir, 'gmm_workspace.bin'),
              bytes(256 * 1024 * 1024))


def _write_runtime_configs(context: _GenerationContext) -> None:
    """Write one forward runtime configuration per EP rank."""
    args = context.args
    for rank_id in range(args.ep):
        cfg = build_config_for_rank(
            context.graph,
            context.task_values,
            rank_id,
            num_cube_cores=args.num_cube_cores,
        )
        data = serialize_runtime_config(cfg)
        path = os.path.join(args.output_dir, f'runtime_config_input_rank_{rank_id}.bin')
        write_bin(path, data)


def main() -> None:
    """Entry point for forward pass runtime data generation."""
    context = _prepare_generation(parse_args())
    _describe_graph(context)
    _write_tiling_files(context)
    _write_common_buffers(context)
    _write_runtime_configs(context)
    print("[fwd] done.")


if __name__ == '__main__':
    main()
