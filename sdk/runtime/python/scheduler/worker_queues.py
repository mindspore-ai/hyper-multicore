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
"""Compatibility exports for the SDK worker_queues module."""
from ._core.worker_queues import (  # pylint: disable=unused-import
    EXPLICIT_QUEUE_LAYOUT, EXPLICIT_QUEUE_LAYOUTS, FIFO_CANDIDATE_QUEUE_LAYOUT, MAX_READY_LOOKAHEAD,
    PRIORITY_QUEUE_LAYOUT, RESCAN_WINDOW, SPLIT_QUEUE_LAYOUT, WAIT_HEAD, WorkerQueueC,
    install_strided_worker_queues, install_worker_queues, place_vector_candidates, serialize_worker_queues,
    worker_queue_bounds, worker_tasks, QueueView, WorkerTasks, place_queues, strided_views, encode_queues,
    read_queue, CoreSpec,
)

__all__ = [
    "EXPLICIT_QUEUE_LAYOUT", "EXPLICIT_QUEUE_LAYOUTS", "FIFO_CANDIDATE_QUEUE_LAYOUT", "MAX_READY_LOOKAHEAD",
    "PRIORITY_QUEUE_LAYOUT", "RESCAN_WINDOW", "SPLIT_QUEUE_LAYOUT", "WAIT_HEAD", "WorkerQueueC",
    "install_strided_worker_queues", "install_worker_queues", "place_vector_candidates",
    "serialize_worker_queues", "worker_queue_bounds", "worker_tasks",
]
