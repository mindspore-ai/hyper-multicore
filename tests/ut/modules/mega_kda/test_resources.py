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
"""Exercise MegaKda cache misses and rollback without a device or a native SHMEM heap."""

from unittest.mock import Mock

from collections.abc import Iterator

import pytest
import torch

from hyper_multicore import _collective, shmem
from hyper_multicore.modules.mega_kda import resources
from hyper_multicore.modules.mega_kda.graph import MegaKdaScheduleSpec, resolve_schedule_spec
from hyper_multicore.modules.mega_kda.resources import _KDA_CLEANUP, _SharedKdaPool


@pytest.fixture(name="pool")
def buffer_pool(monkeypatch: pytest.MonkeyPatch) -> Iterator[_SharedKdaPool]:
    """Track tensor identities so an old entry cannot be freed by a failed new allocation."""
    backing = _SharedKdaPool(torch.device("cpu"), object(), 2)
    monkeypatch.setattr(backing, "validate_shmem_preflight", lambda *args, **kwargs: (0, 0))
    monkeypatch.setattr(resources, "_query_active_shmem_heap", lambda mod: (1, 1 << 29, 1 << 28))
    for name in ("acquire", "release", "host_barrier", "free"):
        monkeypatch.setattr(shmem, name, Mock())
    monkeypatch.setattr(shmem, "empty", Mock(side_effect=torch.empty))
    try:
        yield backing
    finally:
        backing.close()


def spec(heads: int = 4) -> MegaKdaScheduleSpec:
    """Select a distinct CP2 buffer shape for each head count."""
    return resolve_schedule_spec(128, heads, 128, cp_size=2, cp_mode="prefix_sum")


def test_diagnostic_failure_precedes_shmem(pool, monkeypatch):
    with monkeypatch.context() as fault:
        fault.setattr(torch, "zeros", Mock(side_effect=MemoryError("diagnostic OOM")))
        with pytest.raises(RuntimeError, match="diagnostic OOM") as failure:
            pool.get(spec(), 256)
    assert isinstance(failure.value.__cause__, MemoryError)
    shmem.acquire.assert_not_called()
    shmem.empty.assert_not_called()
    assert not pool.cached_buffers
    assert pool.get(spec(), 256).diagnostic_buffer.count_nonzero() == 0


def test_peer_diagnostic_failure_keeps_existing_entry(pool, monkeypatch):
    """Preserve the previous cache entry when a peer runs out of memory."""
    first = pool.get(spec(), 256)
    peer_error = Mock(return_value=[None, ("MemoryError", "peer OOM")])
    monkeypatch.setattr(_collective, "exchange", peer_error)
    with pytest.raises(RuntimeError, match="peer OOM"):
        pool.get(spec(8), 256)
    assert peer_error.call_args.kwargs["group"] is pool.cp_group
    assert shmem.empty.call_count == 3
    shmem.free.assert_not_called()
    shmem.release.assert_not_called()
    assert pool.get(spec(), 256) is first


@pytest.mark.parametrize("warm", [False, True])
def test_peer_failure_after_construction_rolls_back_only_new_buffers(pool, monkeypatch, warm):
    """Free failed allocations in reverse order and retain warm entries."""
    first = pool.get(spec(), 256) if warm else None
    new = []

    def allocate(*args: object, **kwargs: object) -> torch.Tensor:
        """Track successful allocations for reverse-order rollback checks."""
        new.append(torch.empty(*args, **kwargs))
        return new[-1]

    def exchange(local: object, **kwargs: str) -> list[object]:
        """Emulate both participants in the allocation protocol."""
        if kwargs["failure_prefix"].startswith("MegaKda buffer initialization"):
            return [local, ("MemoryError", "peer failed to publish")]
        return [local, local]

    with monkeypatch.context() as fault:
        fault.setattr(shmem, "empty", allocate)
        fault.setattr(_collective, "exchange", exchange)
        with pytest.raises(RuntimeError, match="peer failed to publish"):
            pool.get(spec(8), 256)
    assert len(new) == 3
    assert [id(c.args[0]) for c in shmem.free.call_args_list] == [id(t) for t in reversed(new)]
    assert len(pool.cached_buffers) == int(warm)
    assert _KDA_CLEANUP.is_registered(pool) == warm
    assert shmem.release.call_count == int(not warm)
    if warm:
        assert pool.get(spec(), 256) is first
    second = pool.get(spec(8), 256)
    assert pool.get(spec(8), 256) is second


def test_third_symmetric_allocation_failure(pool):
    send, recv = torch.empty(1), torch.empty(1)
    shmem.empty.side_effect = [send, recv, MemoryError("event allocation")]
    with pytest.raises(RuntimeError, match="event allocation"):
        pool.get(spec(), 256)
    assert [id(c.args[0]) for c in shmem.free.call_args_list] == [id(recv), id(send)]
    shmem.release.assert_called_once_with()
    assert not pool.cached_buffers


def test_cp1_does_not_participate_in_collectives(monkeypatch):
    exchange = Mock(side_effect=AssertionError("unexpected collective"))
    monkeypatch.setattr(_collective, "exchange", exchange)
    local = _SharedKdaPool(torch.device("cpu"), None, 1)
    cfg = resolve_schedule_spec(128, 4, 128)
    assert local.get(cfg, 256) is local.get(cfg, 256)
    local.close()


def test_local_registration_failure_allows_retry(pool, monkeypatch):
    """Ensure failed registration leaves no stale cleanup handle."""
    register = _KDA_CLEANUP.register

    def fail_after_register(backing: _SharedKdaPool) -> None:
        """Fail after the registry mutation to exercise cleanup."""
        register(backing)
        raise MemoryError("registry failure")

    with monkeypatch.context() as fault:
        fault.setattr(_KDA_CLEANUP, "register", fail_after_register)
        with pytest.raises(RuntimeError, match="registry failure"):
            pool.get(spec(), 256)
    assert not pool.cached_buffers
    assert not _KDA_CLEANUP.is_registered(pool)
    assert shmem.free.call_count == 3
    shmem.release.assert_called_once_with()
    assert pool.get(spec(), 256).event_counters.count_nonzero() == 0


def test_common_idle_victim_and_minimum_space(pool, monkeypatch):
    """Evict a common idle buffer when only one peer is short of space."""
    first = pool.get(spec(), 256)
    second = pool.get(spec(8), 256)

    def exchange(local: object, **kwargs: str) -> list[object]:
        """Emulate both participants in the allocation protocol."""
        if kwargs["failure_prefix"].endswith("eviction preflight") and len(pool.cached_buffers) == 2:
            key, order, idle, refs, heap, _ = local
            return [local, (key, order[::-1], idle[1:], refs, heap, 0)]
        return [local, local]

    monkeypatch.setattr(_collective, "exchange", exchange)
    pool.get(spec(12), 256)
    assert shmem.free.call_args_list[0].args[0] is second.comm_send_buf
    assert shmem.free.call_count == 3
    assert pool.get(spec(), 256) is first


def test_no_common_idle_entry_fails_before_free(pool, monkeypatch):
    """Reject eviction without freeing any active buffer."""
    first = pool.get(spec(), 256)
    first.active_launches = 1
    monkeypatch.setattr(resources, "_query_active_shmem_heap", lambda mod: (1, 1 << 29, 0))
    try:
        with pytest.raises(RuntimeError, match="No common idle"):
            pool.get(spec(8), 256)
        shmem.free.assert_not_called()
        assert shmem.empty.call_count == 3
    finally:
        first.active_launches = 0


def test_existing_heap_checks_remaining_bytes(monkeypatch):
    backing = _SharedKdaPool(torch.device("cpu"), None, 2)
    monkeypatch.setattr(resources, "_probe_shmem_state", lambda mod: (True, 1, 4096, 512))
    with pytest.raises(RuntimeError, match="Insufficient SHMEM"):
        backing.validate_shmem_preflight(shmem, 1024, allow_external_share=True)


@pytest.mark.parametrize("failed_index", [0, 1, 2])
def test_peer_partial_allocation_stops_group(monkeypatch, failed_index):
    """Require a worker restart after asymmetric allocation failure."""
    backing = _SharedKdaPool(torch.device("cpu"), object(), 2)
    monkeypatch.setattr(backing, "validate_shmem_preflight", lambda *args, **kwargs: (0, 0))
    for name in ("acquire", "release", "free"):
        monkeypatch.setattr(shmem, name, Mock())
    monkeypatch.setattr(shmem, "empty", Mock(side_effect=torch.empty))

    def exchange(local: object, **kwargs: str) -> list[object]:
        """Emulate both participants in the allocation protocol."""
        if kwargs["failure_prefix"] == "MegaKda allocation rollback":
            return [True, False]
        if shmem.empty.call_count == failed_index + 1:
            return [None, ("MemoryError", "peer allocation")]
        return [local, local]

    monkeypatch.setattr(_collective, "exchange", exchange)
    with pytest.raises(RuntimeError, match="restart the worker group"):
        backing.get(spec(), 256)
    assert shmem.empty.call_count == failed_index + 1
    shmem.free.assert_not_called()
    shmem.release.assert_not_called()
    with pytest.raises(RuntimeError, match="restart the worker group"):
        backing.close()
