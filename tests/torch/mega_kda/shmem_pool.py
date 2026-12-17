# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun on a fresh multi-rank SHMEM root."""
import os
from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from hyper_multicore import shmem
from hyper_multicore.modules.mega_kda import resources
from hyper_multicore.modules.mega_kda.graph import resolve_schedule_spec


def main():
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    rank, cp = dist.get_rank(), dist.get_world_size()
    assert cp > 1
    pool = resources.MegaKdaResourcePool(device, dist.group.WORLD, cp, share_pool=False)

    def get(heads):
        return pool.get(resolve_schedule_spec(1024, heads, 128, cp_size=cp, cp_rank=rank, cp_mode="prefix_sum"))

    def check_count(count):
        state = shmem.debug_state()
        assert state["allocated_count"] == count and not state["leaked_allocations"], state

    try:
        first, second = get(4), get(8)
        if rank == 1:
            get(4)  # Deliberately change only this rank's local LRU order.
        original = resources._query_active_shmem_heap

        def simulate_pressure(mod):
            refs, heap, available = original(mod)
            return refs, heap, 0 if rank == 1 and len(pool._shared._cache) == 2 else available

        with patch.object(resources, "_query_active_shmem_heap", simulate_pressure):
            get(12)
        check_count(6)
        assert get(8) is second
        assert all(buf is not first for buf in pool._shared._cache.values())
        allocate = shmem.empty
        for index in range(3):
            calls = 0

            def fail_uniformly(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == index + 1:
                    raise MemoryError("injected allocation failure")
                return allocate(*args, **kwargs)

            # No peer may enter the native collective alone.
            with patch.object(shmem, "empty", fail_uniformly):
                try:
                    get(16)
                except RuntimeError as error:
                    assert "injected allocation failure" in str(error)
                else:
                    raise AssertionError("allocation unexpectedly succeeded")
            check_count(6)
        get(16)
        check_count(9)
    finally:
        pool.release()
        assert shmem.debug_state()["reference_count"] == 0
        dist.destroy_process_group()
    if rank == 0:
        print("PASS", cp, "ranks, eviction, rollback and retry")


if __name__ == "__main__":
    main()
