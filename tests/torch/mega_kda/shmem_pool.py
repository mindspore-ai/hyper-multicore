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
"""Run with torchrun on a fresh multi-rank SHMEM root."""
import os
from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from hyper_multicore import shmem
from hyper_multicore.modules.mega_kda import resources
from hyper_multicore.modules.mega_kda.resources import _query_active_shmem_heap
from hyper_multicore.modules.mega_kda.graph import resolve_schedule_spec


def main() -> None:
    """Exercise coordinated eviction, rollback and recovery across ranks."""
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    rank, cp = dist.get_rank(), dist.get_world_size()
    assert cp > 1
    pool = resources.MegaKdaResourcePool(device, dist.group.WORLD, cp, share_pool=False)

    def get(heads: int) -> resources.MegaKdaBuffers:
        """Request the shared buffers for a particular head count."""
        return pool.get(resolve_schedule_spec(1024, heads, 128, cp_size=cp, cp_rank=rank, cp_mode="prefix_sum"))

    def check_count(count: int) -> None:
        """Check that all live symmetric allocations are accounted for."""
        state = shmem.debug_state()
        assert state["allocated_count"] == count and not state["leaked_allocations"], state

    try:
        first, second = get(4), get(8)
        if rank == 1:
            get(4)  # Deliberately change only this rank's local LRU order.
        original = _query_active_shmem_heap

        def simulate_pressure(mod: object) -> tuple[int, int, int]:
            """Force eviction on just one participant."""
            refs, heap, available = original(mod)
            return refs, heap, 0 if rank == 1 and len(pool.cached_buffers) == 2 else available

        with patch.object(resources, "_query_active_shmem_heap", simulate_pressure):
            get(12)
        check_count(6)
        assert get(8) is second
        assert all(buf is not first for buf in pool.cached_buffers)
        allocate = shmem.empty
        for index in range(3):
            calls = 0

            def fail_uniformly(*args: object, target: int = index + 1, **kwargs: object) -> torch.Tensor:
                """Fail at the same allocation on each participant."""
                nonlocal calls
                calls += 1
                if calls == target:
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
