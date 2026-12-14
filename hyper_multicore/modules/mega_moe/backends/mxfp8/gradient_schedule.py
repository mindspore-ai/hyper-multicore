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
"""Place existing late gradient partitions on communication workers."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from hyper_multicore.scheduler.worker_queues import install_worker_queues, worker_queue_bounds
from ...spec import MegaMoeSpec
from ...transport import TRANSPORT_TASKS, validate_transport_owners

if TYPE_CHECKING:
    from .graph import MXFP8Runtime


def _worker_layout(cfg, cores):
    """Recover independent queue regions before changing local math placement."""
    cubes, vectors = [], []
    candidates, fifo = set(), set()
    for worker, queue in enumerate(cfg.worker_queues):
        indices = cfg.cube_task_indices if worker < cores else cfg.vector_task_indices
        split, end = worker_queue_bounds(cfg, worker)
        candidates.update(indices[split:end])
        fifo.update(indices[end:queue.end])
        (cubes if worker < cores else vectors).append(list(indices[queue.begin:queue.end:queue.stride]))
    return cubes, vectors, candidates, fifo


def _gradient_owners(cfg, vectors, gradients, cores, excluded):
    """Verify that existing math partitions can be paired with transport owners."""
    math_owners = [w for w, q in enumerate(vectors) if any(t in gradients for t in q)]
    transport_owners = [w for w, q in enumerate(vectors)
                        if any(cfg.all_tasks[t].task_type in TRANSPORT_TASKS for t in q)]
    if (len(math_owners) != cores or len(transport_owners) != cores
            or set(math_owners).intersection(transport_owners)
            or set(gradients).intersection(excluded)):
        raise ValueError('gradient borrowing requires disjoint math and communication worker groups')
    return math_owners, transport_owners


def _lend_partitions(cfg, spec, vectors, gradients, owners, candidates, fifo):
    """Keep original communications in FIFO while prioritizing borrowed math."""
    cores, count = spec.num_cube_cores, spec.gradient_borrow_experts
    math_owners, transport_owners = owners
    depths = [q.ready_depth for q in cfg.worker_queues[cores:]]
    candidate_depths = list(cfg.worker_candidate_depths)
    for src, dst in zip(math_owners, transport_owners):
        chosen = [t for t in vectors[src] if t in gradients
                  and cfg.all_tasks[t].task_index // (2 * cores) >= spec.local_experts - count
                  and cfg.all_tasks[t].task_index % (2 * cores) >= cores]
        if len(chosen) != count:
            raise ValueError('gradient borrowing requires one upper-half partition per late expert and worker')
        selected = set(chosen)
        vectors[src] = [t for t in vectors[src] if t not in selected]
        original = set(vectors[dst])
        vectors[dst].extend(chosen)
        # Only local math can precede the original transport FIFO. Existing
        # communications keep both their owner and their order, without preemption.
        candidates.difference_update(original)
        fifo.update(original)
        depths[src] = max(1, min(depths[src], sum(t not in candidates and t not in fifo for t in vectors[src])))
        depths[dst] = count
        candidate_depths[cores + dst] = 1
    return depths, candidate_depths


def borrow_gradient_workers(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Move local math only; preserve descriptors, credits and transport order."""
    count = spec.gradient_borrow_experts
    if not count:
        return host
    cores = spec.num_cube_cores
    if (count != 4 or spec.architecture != 3510 or cores != 32
            or spec.ep_size not in (32, 64)
            or spec.compute_split is not None or not spec.prioritize_routed
            or not spec.recompute.permute or spec.local_experts < count):
        raise ValueError('gradient borrowing requires arch35, 32 Cube cores, EP32/EP64, whole-expert '
                         'routed input replay and at least four local experts')
    cfg = host.config
    offset = 0
    gradients = range(0)
    for op in host.graph.topological_sort():
        if op.name == 'swiglu_grad_quant':
            gradients = range(offset, offset + op.task_num)
        offset += op.task_num
    if len(gradients) != spec.local_experts * 2 * cores:
        raise ValueError('gradient borrowing requires two logical partitions per math worker')
    cubes, vectors, candidates, fifo = _worker_layout(cfg, cores)
    owners = _gradient_owners(cfg, vectors, gradients, cores, candidates | fifo)
    depths, candidate_depths = _lend_partitions(cfg, spec, vectors, gradients, owners, candidates, fifo)
    result = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cfg.worker_queues[0].ready_depth,
        vector_ready_depths=depths, candidate_tasks=candidates,
        candidate_depths=candidate_depths, fifo_candidates=fifo)
    validate_transport_owners(result, spec, vectors)
    result.schedule_info = {**cfg.schedule_info, 'gradient_borrow_experts': count}
    return replace(host, config=result)
