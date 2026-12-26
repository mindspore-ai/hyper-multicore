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
"""Unit tests for Multicore runtime configuration limits."""

import subprocess
import sys
import unittest
from pathlib import Path

import hyper_multicore
from hyper_multicore._core_spec import DEFAULT_CORE_SPEC
from hyper_multicore.modules.mega_moe.rank_plan import (
    configure_ready_handshake,
    event_workspace_bytes,
    validate_runtime_config,
)
from hyper_multicore.modules.mega_moe.topology import TaskSplitValue
from hyper_multicore.scheduler.config import (
    ATOMIC_ADD_VALUE_LEN,
    MIN_EVENT_CAPACITY,
    SITU_RUNTIME_PROTOCOL_VERSION,
    TaskType,
    align_event_capacity,
    event_pair,
)
from hyper_multicore.scheduler.runtime import allocate_runtime_config, validate_runtime_queues


class TestRuntimeQueueBounds(unittest.TestCase):
    """Common queue checks operate without a selected component."""

    def test_scheduler_is_independent_of_expert_modules(self) -> None:
        """A fresh scheduler import does not need model components or Torch."""
        script = """
import sys
from hyper_multicore.scheduler.runtime import allocate_runtime_config, validate_runtime_queues
cfg = allocate_runtime_config(1)
validate_runtime_queues(cfg)
assert not any(name.startswith('hyper_multicore.modules.') for name in sys.modules)
assert 'torch' not in sys.modules
"""
        subprocess.run([sys.executable, "-B", "-E", "-S", "-c", script], check=True,
                       cwd=Path(hyper_multicore.__file__).resolve().parent.parent, timeout=30)

    def test_validate_terminal_and_paired_events(self) -> None:
        """Check queued terminal descriptors even when excluded from the graph count."""
        cfg = allocate_runtime_config(2)
        cfg.task_num = 1
        cfg.task_index_num[1] = 1
        cfg.vector_task_indices[0] = 1
        terminal = cfg.all_tasks[1]
        terminal.dependent_event = event_pair(cfg, 3, 0, cfg.event_capacity - 1)
        terminal.trigger_event = cfg.event_capacity - ATOMIC_ADD_VALUE_LEN
        validate_runtime_queues(cfg)
        cfg.all_events[3].second_event += 1
        with self.assertRaisesRegex(ValueError, "task 1 references an event"):
            validate_runtime_queues(cfg)
        cfg.all_events[3].second_event -= 1
        terminal.trigger_event += 1
        with self.assertRaisesRegex(ValueError, "task 1 references an event"):
            validate_runtime_queues(cfg)


class TestTaskSplitValue(unittest.TestCase):
    """Validate scheduler topology before runtime-config serialization."""

    def test_rank_reset_preserves_topology(self) -> None:
        """Reusing topology for another rank cannot reuse its fill offsets."""
        values = TaskSplitValue(ep=2, dispatch_mode="pull", pre_pre_event_num=5, pre_event_num=6,
                                pre_task_num=7, pre_cube_task_num=3, pre_vector_task_num=2, pre_mix_task_num=2)
        values.prepare_rank(1)
        self.assertEqual(values, TaskSplitValue(ep=2, dispatch_mode="pull", rank_id=1))

    def test_accepts_supported_topology(self) -> None:
        """Build derived values for a supported expert partition."""
        values = TaskSplitValue(
            tp=4,
            ep=4,
            seq_size=8192,
            all_expert_num=64,
            top_k=8,
        )

        self.assertEqual(values.single_rank_expert_num, 16)

    def test_accepts_experts_above_former_scratch_limit(self) -> None:
        """Allow topology sizes whose scratch is allocated with the graph."""
        for local_experts in (17, 32, 33, 64, 128, 256):
            with self.subTest(local_experts=local_experts):
                values = TaskSplitValue(ep=2, all_expert_num=2 * local_experts)
                self.assertEqual(values.single_rank_expert_num, local_experts)

    def test_rejects_values_that_break_runtime_arithmetic(self) -> None:
        """Reject zero divisors, uneven partitions, and oversized scratch use."""
        cases = (
            ({"tp": 0}, "tp must be a positive integer"),
            ({"ep": 0}, "ep must be a positive integer"),
            ({"seq_size": 0}, "seq_size must be a positive integer"),
            ({"all_expert_num": 0}, "all_expert_num must be a positive integer"),
            ({"top_k": 0}, "top_k must be a positive integer"),
            ({"all_expert_num": 4, "top_k": 5}, "cannot exceed"),
            ({"ep": 3}, "must be divisible"),
        )
        defaults = {
            "tp": 4,
            "ep": 4,
            "seq_size": 8192,
            "all_expert_num": 32,
            "top_k": 8,
        }

        for overrides, message in cases:
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(ValueError, message),
            ):
                TaskSplitValue(**(defaults | overrides))


class TestValidateRuntimeConfig(unittest.TestCase):
    """Validate generated task descriptors before device execution."""

    def setUp(self) -> None:
        """Create a valid topology and minimal runtime configuration."""
        self.values = TaskSplitValue(
            tp=1,
            ep=2,
            seq_size=128,
            all_expert_num=4,
            top_k=2,
        )
        self.config = allocate_runtime_config(1)
        self.config.num_workers = 2 * DEFAULT_CORE_SPEC.num_cube_cores
        self.config.dynamic_data.dynamic_group_size = self.values.single_rank_expert_num
        self.config.task_num = 1

    def test_accepts_valid_swiglu_task(self) -> None:
        """Accept a task whose split arithmetic stays within grouped-list bounds."""
        task = self.config.all_tasks[0]
        task.task_type = TaskType.TASK_SWI_GLU
        task.task_index = 3
        task.task_split_num = 4

        validate_runtime_config(self.config, self.values, DEFAULT_CORE_SPEC.num_cube_cores)

    def test_rejects_unsafe_task_arithmetic(self) -> None:
        """Reject zero divisors and task indices that can exceed device buffers."""
        cases = (
            (TaskType.TASK_SWI_GLU, 0, 3, "cannot be partitioned"),
            (TaskType.TASK_GROUPED_MATMUL, 0, 47, "expected 48"),
            (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, 0, 3, "cannot be partitioned"),
            (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, 8, 8, "task_index/task_split_num"),
        )
        for task_type, task_index, task_split_num, message in cases:
            with (
                self.subTest(task_type=task_type, task_index=task_index),
                self.assertRaisesRegex(ValueError, message),
            ):
                task = self.config.all_tasks[0]
                task.task_type = task_type
                task.task_index = task_index
                task.task_split_num = task_split_num
                validate_runtime_config(self.config, self.values, DEFAULT_CORE_SPEC.num_cube_cores)


class TestReadyHandshakeConfig(unittest.TestCase):
    """Keep ready state inside the single graph-sized runtime contract."""

    def test_dispatch_mode_and_activation_have_independent_protocol_bits(self) -> None:
        """Pin both handshake offsets and preserve the existing activation flag."""
        for ep in (1, 2):
            for mode in ("push", "pull"):
                with self.subTest(ep=ep, mode=mode):
                    values = TaskSplitValue(ep=ep, all_expert_num=8, dispatch_mode=mode)
                    cfg = allocate_runtime_config(1, num_workers=12)
                    cfg.protocol_version = SITU_RUNTIME_PROTOCOL_VERSION
                    configure_ready_handshake(cfg, values)
                    ready = 1 + 8 + 3 * (8 // ep) + 3
                    completion = ready + ATOMIC_ADD_VALUE_LEN
                    self.assertEqual(cfg.protocol_version, 3 if mode == "pull" else 2)
                    self.assertEqual(cfg.ready_event, ready if ep > 1 else 0)
                    self.assertEqual(cfg.completion_event, completion if mode == "pull" else 0)
                    self.assertEqual(cfg.all_event_num_triggers[ready], 1)
                    self.assertEqual(cfg.all_event_num_triggers[completion], 12)

    def test_ready_event_uses_expanded_counter_capacity(self) -> None:
        """Reserve the ready event and its atomic lanes beyond event 1024."""
        values = TaskSplitValue(tp=1, ep=64, seq_size=128, all_expert_num=1024, top_k=2)
        config = allocate_runtime_config(16, 1104)
        configure_ready_handshake(config, values)
        rebuilt = type(config).from_buffer_copy(bytes(config))
        self.assertEqual(rebuilt.ready_event, values.all_event_num + 3)
        self.assertGreater(rebuilt.ready_event, 1024)
        self.assertEqual(rebuilt.all_event_num_triggers[rebuilt.ready_event], 1)
        self.assertEqual(event_workspace_bytes(64, config.event_capacity), 1104 * 4 + 2 * 65 * 64)
        with self.assertRaisesRegex(ValueError, "event_capacity"):
            configure_ready_handshake(allocate_runtime_config(16), values)

    def test_ready_atomic_tail_crosses_event_alignment_boundary(self) -> None:
        """Include ready's final zero lanes when termination alone fits."""
        values = TaskSplitValue(tp=1, ep=71, seq_size=128, all_expert_num=1065, top_k=2)
        capacity = align_event_capacity(values.all_event_num + 3 + 2 * ATOMIC_ADD_VALUE_LEN)
        config = allocate_runtime_config(16, capacity)
        configure_ready_handshake(config, values)
        self.assertEqual(capacity, 1136)
        self.assertEqual(config.ready_event, 1114)
        self.assertLessEqual(config.ready_event + 2 * ATOMIC_ADD_VALUE_LEN, capacity)

    def test_single_rank_disables_handshake_and_persistent_tail(self) -> None:
        """EP1 needs neither a peer event nor persistent signal storage."""
        values = TaskSplitValue(tp=1, ep=1, seq_size=128, all_expert_num=4, top_k=2)
        config = allocate_runtime_config(16)
        configure_ready_handshake(config, values)
        self.assertEqual(config.ready_event, 0)
        self.assertEqual(event_workspace_bytes(1, MIN_EVENT_CAPACITY), 4096)


if __name__ == "__main__":
    unittest.main()
