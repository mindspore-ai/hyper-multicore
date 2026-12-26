# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Component replay: F/R/B, empty experts, fresh roots, streams and optional trace.

Run under torchrun after activating the source-built payload. Normal correctness
replay is separate from performance measurement. No downstream framework needed.
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import os
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from hyper_multicore.diagnostics.common.schedule import DiagnosticAction
from hyper_multicore.diagnostics.profiler.api import ProfilerSession
from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import MegaMoeTuningOptions

def _check_cross_stream_gradients(inputs, axes, module, roots):
    """Check backward on a retained context after a second stream has run."""
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    contexts = []
    for index in range(2):
        x, probs, ids, dy = inputs(index + 2)
        axes()
        streams[index].wait_stream(torch.npu.current_stream())
        with torch.npu.stream(streams[index]):
            out = module(x, ids, probs, expert_weights=tuple(roots))
        contexts.append((x, probs, out, dy))
    for index in (1, 0):
        x, probs, out, dy = contexts[index]
        axes(True, True)
        streams[1 - index].wait_stream(torch.npu.current_stream())
        with torch.npu.stream(streams[1 - index]):
            grads = torch.autograd.grad(out, (x, probs, *roots), grad_outputs=dy)
        torch.npu.synchronize()
        if not all((bool(t.float().isfinite().all().item()) for t in grads)):
            raise RuntimeError('old-context stream gradient')


def _measure_training_steps(a, axes, inputs, module, roots):
    """Measure synchronized training steps after three warmup iterations."""
    timings = []
    if a.benchmark:
        if a.profile:
            raise ValueError('Benchmark and profiling must be separate launches')
        axes(True)
        x, probs, ids, dy = inputs(0)
        torch.npu.synchronize()
        for iteration in range(10):
            start, end = (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
            wall = time.perf_counter()
            start.record()
            out = module(x, ids, probs, expert_weights=tuple(roots))
            grads = torch.autograd.grad(out, (x, probs, *roots), grad_outputs=dy)
            end.record()
            end.synchronize()
            if iteration >= 3:
                timings.append({'event_ms': start.elapsed_time(end), 'wall_ms': (time.perf_counter() - wall) * 1000})
            del grads  # Retain the gradient storage through the timed synchronization.
    return timings


def _bind_axes(precision, roots, physical, backward: bool = False, fresh: bool = False) -> None:
    """Select the physical axes needed for this invocation."""
    if precision == 'bf16':
        return
    for root, data in zip(roots, physical):
        data = tuple((t.clone() for t in data)) if fresh else data
        root.row_data, root.row_scale = (data[0], data[1]) if backward else (None, None)
        root.col_data, root.col_scale = data[2:]


def _check_microstep(out, grads, empty, experts, device, rank, top_k):
    """Check gradient finiteness and inactive expert slots."""
    if not all((bool(t.float().isfinite().all().item()) for t in (out, *grads))):
        raise RuntimeError('nonfinite output/gradient')
    if empty:
        inactive = torch.arange(experts, device=device) + rank * experts >= top_k
        for grad in grads[2:]:
            if torch.count_nonzero(grad.reshape(experts, -1)[inactive]).item():
                raise RuntimeError('empty expert gradient')


def main() -> None:
    """Replay the expert component and report forward and backward evidence."""
    p = argparse.ArgumentParser()
    p.add_argument('--precision', choices=['bf16', 'mxfp8'], default='mxfp8')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--intermediate', type=int, default=128)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['push', 'pull'], default='push')
    p.add_argument('--tokens', type=int, default=128)
    p.add_argument('--empty', action='store_true')
    p.add_argument('--profile', action='store_true')
    p.add_argument('--save-tensors', action='store_true')
    p.add_argument('--benchmark', action='store_true')
    a = p.parse_args()
    rank = int(os.environ['RANK'])
    local = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(local)
    dist.init_process_group('hccl', timeout=timedelta(seconds=120))
    world = dist.get_world_size()
    dev = torch.device('npu', local)
    torch.manual_seed(1729 + rank)
    torch.npu.manual_seed(1729 + rank)
    h, i, e, k = (a.hidden, a.intermediate, 6, 8)
    shapes = ((e, h, 2 * i), (e, i, h))
    physical = []
    roots = []
    for shape in shapes:
        w = torch.randn(shape, dtype=torch.bfloat16, device=dev) * 0.02
        quant = None
        if a.precision == 'mxfp8':
            quant = torch_npu.npu_dynamic_mx_quant_with_dual_axis(w, dst_type=torch.float8_e4m3fn, scale_alg=1)
        root = torch.nn.Parameter(w)
        roots.append(root)
        physical.append(quant)
    module = MegaMoeExperts(precision=a.precision, hidden_size=h, intermediate_size=i,
                            num_experts=e * world, top_k=k, ep_group=dist.group.WORLD,
                            tuning_options=MegaMoeTuningOptions(
                                dispatch_mode=a.mode, dispatch_split=512, combine_split=512,
                                initial_capacity_factor=2 if a.mode == 'push' else None))

    axes = partial(_bind_axes, a.precision, roots, physical)

    def inputs(index: int) -> tuple:
        """Generate repeatable inputs for one step."""
        x = (torch.randn(a.tokens, h, dtype=torch.bfloat16, device=dev) * 0.1).requires_grad_()
        probs = torch.softmax(torch.randn(a.tokens, k, device=dev), -1).requires_grad_()
        ids = (torch.arange(a.tokens * k, device=dev).reshape(-1, k) + index) % (k if a.empty else e * world)
        return (x, probs, ids, torch.randn_like(x) * 0.1)
    records = []

    def sig(t: torch.Tensor) -> dict:
        """Record shape and digest for cross-run comparison."""
        data = t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        return {'shape': list(t.shape), 'sha256': hashlib.sha256(data).hexdigest()}
    prof = None
    if a.profile:
        prof = ProfilerSession(
            schedule=lambda _: DiagnosticAction.RECORD_AND_SAVE, on_trace_ready=lambda _: None,
            detailed_task_names=True, max_pending_calls=3)
    with prof if prof is not None else nullcontext():
        for micro in range(1 if a.profile else 2):
            x, probs, ids, dy = inputs(micro)
            axes()
            with torch.no_grad():
                first = module(x, ids, probs, expert_weights=tuple(roots))
            axes()
            out = module(x, ids, probs, expert_weights=tuple(roots))
            torch.testing.assert_close(first, out, rtol=0, atol=0)
            axes(True, True)
            grads = torch.autograd.grad(out, (x, probs, *roots), grad_outputs=dy)
            torch.npu.synchronize()
            _check_microstep(out, grads, a.empty, e, dev, rank, k)
            records.append({'micro': micro, 'input': sig(x), 'results': [sig(t) for t in (out, *grads)]})
            a.output.mkdir(parents=True, exist_ok=True)
            if a.save_tensors:
                torch.save([t.detach().cpu() for t in (out, *grads)], a.output / f'rank{rank:05d}-micro{micro}.pt')
    if prof:
        prof.export_chrome_trace(a.output / f'rank{rank:05d}-trace.json')
    else:
        _check_cross_stream_gradients(inputs, axes, module, roots)
    timings = _measure_training_steps(a, axes, inputs, module, roots)
    module.close()
    dist.barrier()
    a.output.mkdir(parents=True, exist_ok=True)
    result = {
        'passed': True, 'rank': rank, 'world': world, 'precision': a.precision, 'mode': a.mode, 'empty': a.empty,
        'shape': {'tokens': a.tokens, 'hidden': h, 'intermediate': i, 'experts_per_rank': e, 'top_k': k},
        'records': records, 'timings': timings,
    }
    (a.output / f'rank{rank:05d}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'rank': rank, 'passed': True}), flush=True)
    dist.destroy_process_group()
if __name__ == '__main__':
    main()
