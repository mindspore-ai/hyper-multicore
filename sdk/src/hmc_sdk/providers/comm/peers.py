# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Offline rank-relative peer ordering and exclusive channel ownership."""

from collections.abc import Iterable


def rank_order(rank: int, size: int) -> tuple[int, ...]:
    """Visit the local peer first, then wrap around in increasing rank order."""
    if not 0 <= rank < size:
        raise ValueError("Rank outside communication group")
    return tuple((rank + offset) % size for offset in range(size))


class PeerWorkers:
    """Assign remote peers to ordered workers, leaving hardware and task policy to the caller."""

    def __init__(self, rank: int, size: int, workers: tuple[int, ...]) -> None:
        """Give each peer a fixed owner and prefer unused workers for local copies."""
        if not workers or len(set(workers)) != len(workers):
            raise ValueError("Communication workers must be nonempty and distinct")
        peers = rank_order(rank, size)
        self._owners = {peer: workers[offset % len(workers)] for offset, peer in enumerate(peers) if offset}
        busy = set(self._owners.values())
        self._local = tuple(worker for worker in workers if worker not in busy) or workers
        self._workers = workers
        self._rank = rank
        self._size = size

    @property
    def local_workers(self) -> tuple[int, ...]:
        """Return idle workers, or the full pool if every worker owns a peer."""
        return self._local

    def worker(self, peer: int, fragment: int, *, independent_read: bool = False) -> int:
        """Stripe only local copies and reads without an exclusive channel."""
        if not 0 <= peer < self._size:
            raise ValueError("Peer outside communication group")
        if peer == self._rank:
            return self._local[fragment % len(self._local)]
        lanes = len(self._workers) // self._size
        if independent_read and lanes > 1:
            offset = (peer - self._rank) % self._size
            return self._workers[offset + (fragment % lanes) * self._size]
        return self._owners[peer]


def validate_channel_owners(assignments: Iterable[tuple[int, int, int]]) -> None:
    """Require the same worker to post and complete all operations for each (peer, queue)."""
    owners = {}
    for peer, channel, worker in assignments:
        if owners.setdefault((peer, channel), worker) != worker:
            raise ValueError(f"Multiple workers own peer {peer}/QP {channel}")
