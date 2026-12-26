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
"""Exercise public resource callbacks with real CPU collectives and asymmetric exceptions."""

import gc
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from hyper_multicore.runtime import MulticoreModule


class _Workspace:
    """A retryable workspace without device allocations."""

    def __init__(self, fault: str | None) -> None:
        """Select a local fault without consulting other ranks."""
        self.fault = fault
        self.closes = 0

    def lifecycle_signature(self) -> str:
        """Report metadata in the same order on both ranks."""
        if self.fault == "signature":
            raise ValueError("injected signature")
        return "test"

    def can_close(self) -> bool:
        """Fail only one rank's local readiness probe."""
        assert not self.closes, "a released workspace cannot report readiness"
        if self.fault == "readiness":
            raise ValueError("injected readiness")
        return True

    def close(self) -> None:
        """Track duplicate retirement."""
        if self.fault == "close":
            self.fault = None
            raise RuntimeError("injected close")
        self.closes += 1


class _Owner:
    """Track one lease without keeping the module alive."""

    def __init__(self, fault: str | None) -> None:
        """Select a local fault without consulting other ranks."""
        self.fault = fault
        self.releases = 0

    def detach_runtime(self) -> None:
        """Fail only the first release attempt on the selected rank."""
        self.releases += 1
        if self.fault == "release" and self.releases == 1:
            raise RuntimeError("injected release")


class _Client(MulticoreModule):
    """Use only public hooks for binding and recovery."""

    def __init__(self, scope: str, fault: str | None = None) -> None:
        """Keep this client independent from other scopes."""
        super().__init__(resource_specification=scope, resource_scope_key=scope, resource_compatibility_key=scope)
        self.fault = fault
        self.owner = _Owner(fault)

    def resource_signature(self, tensor: torch.Tensor) -> tuple:
        """Inject a failure before binding."""
        if self.fault == "binding":
            raise ValueError("injected binding")
        if self.fault == "serialization":
            return (lambda: None,)
        return super().resource_signature(tensor)

    def create_execution_resources(self, tensor: torch.Tensor, **kwargs: object) -> _Workspace:
        """Return a local test workspace."""
        assert tensor.device.type == "cpu" and kwargs["shared"] == self.resources_shared
        return _Workspace(self.fault)

    def runtime_owner(self, resources: _Workspace) -> _Owner:
        """Reject a new binding after its allocation."""
        assert resources.closes == 0
        if self.fault == "owner":
            raise ValueError("injected owner")
        return self.owner


def _exercise_callbacks(rank, tensor):
    """Every attempt must agree before either rank can proceed."""
    for stage in ("binding", "signature", "readiness", "owner"):
        client = _Client(stage, stage if rank == 1 else None)
        with pytest.raises((ValueError, RuntimeError), match=f"injected {stage}"):
            client.execution_resources(tensor)
            client.close()
        client.fault = None
        if stage in ("signature", "readiness"):
            assert client.bound_resources.closes == 0
            client.bound_resources.fault = None
        else:
            assert client.bound_resources is None
        workspace = client.execution_resources(tensor)
        client.close()
        assert workspace.closes == client.owner.releases == 1


def _exercise_serialization(rank, tensor):
    """Object collectives cannot start if either local signature cannot be encoded."""
    client = _Client("serialization", "serialization" if rank else None)
    with pytest.raises((AttributeError, ValueError), match="pickle"):
        client.execution_resources(tensor)
    assert client.bound_resources is None
    client.fault = None
    client.execution_resources(tensor)
    client.close()


def _exercise_recycle(rank, tensor):
    """An idle probe on an orphan can fail before the next factory is reached."""
    for stage in ("readiness", "signature"):
        orphan = _Client("old", stage if rank == 1 else None)
        workspace = orphan.execution_resources(tensor)
        owner = orphan.owner
        del orphan
        gc.collect()
        candidate = _Client("new")
        with pytest.raises(ValueError, match=f"injected {stage}"):
            candidate.execution_resources(tensor)
        assert workspace.closes == owner.releases == 0
        workspace.fault = None
        candidate.execution_resources(tensor)
        assert workspace.closes == owner.releases == 1
        candidate.close()


def _exercise_retirement(rank, tensor):
    """Reclaim an orphan after a rejected handoff using only the rejected module's close."""
    orphan = _Client("old", "release" if rank == 1 else None)
    workspace = orphan.execution_resources(tensor)
    owner = orphan.owner
    del orphan
    gc.collect()
    candidate = _Client("new", "owner" if rank == 1 else None)
    with pytest.raises(RuntimeError, match="injected release") as failure:
        candidate.execution_resources(tensor)
    assert "injected owner" in str(failure.value.__context__)
    assert workspace.closes == 1 and candidate.bound_resources is None
    candidate.close()
    candidate.close()
    assert owner.releases == 1 + rank
    other = _Client("third")
    other.execution_resources(tensor)
    other.close()


def _exercise_shared_retirement(rank, tensor):
    """The same public call order must work even with different local GC schedules."""
    first, second = _Client("shared"), _Client("shared")
    _Client.share_execution_resources([first, second])
    workspace = first.execution_resources(tensor)
    gc.disable()
    try:
        cycle = [second]
        cycle.append(cycle)
        del second, cycle
        if rank:
            gc.collect()
        first.close()
        assert workspace.closes == first.owner.releases == 0
    finally:
        gc.enable()
        gc.collect()
    other = _Client("other")
    other.execution_resources(tensor)
    assert workspace.closes == first.owner.releases == 1
    other.close()


def _exercise_partial_close(rank, tensor):
    """Only the unsuccessful rank may access its workspace on a retry."""
    client = _Client("retry", "close" if rank else None)
    workspace = client.execution_resources(tensor)
    with pytest.raises(RuntimeError, match="injected close"):
        client.close()
    assert workspace.closes == 1 - rank and client.owner.releases == 0
    if not rank:
        workspace.fault = "signature"
    client.close()
    client.close()
    assert workspace.closes == client.owner.releases == 1


def _worker(rank, url):
    """Exercise independent failures on a single reusable group."""
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        tensor = torch.ones(1)
        _exercise_callbacks(rank, tensor)
        _exercise_serialization(rank, tensor)
        _exercise_recycle(rank, tensor)
        _exercise_retirement(rank, tensor)
        _exercise_shared_retirement(rank, tensor)
        _exercise_partial_close(rank, tensor)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_collective_resource_agreement(tmp_path):
    """One rank's hook failures must never strand the other rank in an exchange."""
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
