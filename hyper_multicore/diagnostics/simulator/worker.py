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
"""Physical worker identity and lookahead semantics of explicit HMC queues."""


def worker(queue: dict) -> tuple[str, int]:
    """Identify a physical worker using the device profiler convention."""
    return queue["kind"], queue["worker"]


def worker_lane(owner: tuple[str, int]) -> tuple[str, int]:
    """Map a physical worker to its resource group and the core index within that group."""
    kind, index = owner
    return ("Cube", index) if kind == "aic" else (f"AIV{index % 2}", index // 2)


class Window:
    """Completed holes do not move the lookahead boundary until the head finishes."""

    def __init__(self, tasks: list[int], depth: int) -> None:
        """Initialize a fresh bitmap in logical queue coordinates."""
        self.tasks = list(tasks)
        self.depth = max(1, depth)
        self.head = 0

    def select(self, pending: dict[int, int]) -> int | None:
        """Select one ready slot, preserving the original slot coordinates."""
        for i in range(self.head, min(len(self.tasks), self.head + self.depth)):
            tid = self.tasks[i]
            if tid is not None and not pending[tid]:
                self.tasks[i] = None
                while self.head < len(self.tasks) and self.tasks[self.head] is None:
                    self.head += 1
                return tid
        return None


def windows(queue: dict) -> tuple[Window, Window, Window]:
    """Match RunWorkerQueue's independent primary, candidate and FIFO priorities."""
    second = queue.get("candidate_tasks", [])
    fifo = queue.get("fifo_candidate_tasks", [])
    first = queue["tasks"][:len(queue["tasks"]) - len(second) - len(fifo)]
    if first + second + fifo != queue["tasks"]:
        raise ValueError("Inconsistent queue boundaries")
    return (Window(first, queue["queue_ready_lookahead"]),
            Window(second, queue.get("candidate_ready_depth", 1)), Window(fifo, 1))
