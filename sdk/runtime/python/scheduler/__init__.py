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
"""Runtime layer: config structs, compute graph, builder, and scheduler."""

from importlib import import_module

_EXPORTS = {
    "ACTIVATION_TASKS": ".config",
    "ATOMIC_ADD_VALUE_LEN": ".config",
    "ComputeGraph": ".graph",
    "DynamicType": ".config",
    "EVENT_INVALID_ID": ".config",
    "EVENT_PAIR_FLAG": ".config",
    "EXPLICIT_QUEUE_LAYOUT": ".worker_queues",
    "EXPLICIT_QUEUE_LAYOUTS": ".worker_queues",
    "FAST_DEPENDENCY_POLL_INTERVAL_US": ".config",
    "INVALID_PROFILE_OWNER_ID": ".config",
    "MAX_READY_LOOKAHEAD": ".worker_queues",
    "MAX_TENSOR_DIMS": ".config",
    "MIN_EVENT_CAPACITY": ".config",
    "OpType": ".graph",
    "OperatorNode": ".graph",
    "READY_CACHE_LINE_BYTES": ".config",
    "RUNTIME_HEADER_BYTES": "._core.runtime",
    "RuntimeConfigC": ".config",
    "SITU_RUNTIME_PROTOCOL_VERSION": ".config",
    "SITU_TASKS": ".config",
    "SPLIT_QUEUE_LAYOUT": ".worker_queues",
    "SplitSpec": ".graph",
    "SwiGluTilingDataC": ".config",
    "TaskAiCoreType": ".config",
    "TaskDescC": ".config",
    "TaskType": ".config",
    "TensorDescC": ".config",
    "TensorEffect": ".graph",
    "TensorSpec": ".graph",
    "align_event_capacity": ".config",
    "allocate_runtime_config": "._core.runtime",
    "build_runtime_config": ".builder",
    "copy_runtime_config": ".runtime",
    "event_pair": ".config",
    "extend_runtime": ".extension",
    "copy_runtime_extension": ".extension",
    "install_strided_worker_queues": ".worker_queues",
    "install_worker_queues": ".worker_queues",
    "place_vector_candidates": ".worker_queues",
    "WAIT_HEAD": ".worker_queues",
    "serialize_worker_queues": ".worker_queues",
    "serialize_runtime_config": ".runtime",
    "validate_runtime_queues": ".runtime",
    "validate_task_bounds": ".runtime",
    "worker_tasks": ".worker_queues",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> object:  # pylint: disable=invalid-name
    """Resolve the stable public surface without importing the whole scheduler."""
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
