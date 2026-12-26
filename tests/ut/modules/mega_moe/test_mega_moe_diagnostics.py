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
"""MegaMoe-owned diagnostic names and expert resolution tests."""

import unittest
from types import SimpleNamespace

import torch

from hyper_multicore.diagnostics.common.graph import DiagnosticSpec, build_graph_metadata
from hyper_multicore.diagnostics.profiler.cycle_trace import _calculate_event_driven_profile_layout
from hyper_multicore.modules.mega_moe.diagnostics import _mega_moe_owner_options
from hyper_multicore.modules.mega_moe.backends.bf16.autograd import _diagnostic_runtime
from hyper_multicore.modules.mega_moe.backends.bf16.forward.graph import build_forward_graph
from hyper_multicore.modules.mega_moe.hot_replica.bf16.pipeline import ReplicaPipeline
from hyper_multicore.modules.mega_moe.topology import TaskSplitValue
from hyper_multicore.scheduler import copy_runtime_extension, extend_runtime
from hyper_multicore.scheduler.config import RuntimeConfigC, TaskDescC, TaskType
from hyper_multicore.scheduler.runtime import allocate_runtime_config
from tests.common.mark_utils import arg_mark


class TestMegaMoeDiagnostics(unittest.TestCase):
    """Keep business-specific diagnostic rules outside generic tool tests."""

    def test_profiler_retains_replica_launch_suffix(self):
        """Preserve both runtime images and the device's extension offset."""
        ordinary = torch.zeros(64, dtype=torch.uint8)
        profiler = ordinary.clone()
        mode = RuntimeConfigC.diagnostic_mode.offset
        profiler[mode] = 1
        pipeline = ReplicaPipeline(SimpleNamespace(device=ordinary.device))
        extended = pipeline.runtime(ordinary, SimpleNamespace(launch=tuple(range(9))))
        self.assertEqual(extended[RuntimeConfigC.extension_offset.offset].item(), 64)
        self.assertEqual(extended[RuntimeConfigC.extension_version.offset].item(), 1)
        self.assertEqual(ordinary.count_nonzero().item(), 0)
        expected = extended.clone()
        expected[mode] = 1
        torch.testing.assert_close(_diagnostic_runtime(profiler, ordinary, extended), expected)
        assert extended[mode].item() == 0
        self.assertIs(_diagnostic_runtime(profiler, ordinary, None), profiler)
        with self.assertRaisesRegex(RuntimeError, "runtime extension offset"):
            _diagnostic_runtime(profiler[:2], ordinary, extended)

    def test_public_runtime_extension_has_one_upload_and_zero_padding(self):
        """The scheduler owns header layout and preserves the component's alignment and payload."""
        runtime = torch.zeros(69, dtype=torch.uint8)
        uploads = []

        def _upload(data, device):
            uploads.append(device)
            return data

        for alignment, offset in ((8, 72), (64, 128)):
            uploads.clear()
            result = extend_runtime(runtime, 5, b"abc", alignment=alignment, upload=_upload)
            self.assertEqual(uploads, [runtime.device])
            self.assertEqual(result[RuntimeConfigC.extension_offset.offset].item(), offset)
            self.assertEqual(result[RuntimeConfigC.extension_version.offset].item(), 5)
            self.assertFalse(result[69:offset].any())
            self.assertEqual(bytes(result[offset:]), b"abc")
            torch.testing.assert_close(copy_runtime_extension(runtime.clone(), runtime, result), result)
        self.assertFalse(runtime.any())
        with self.assertRaises(ValueError):
            extend_runtime(runtime, 1, b"x", alignment=3, upload=_upload)

    def test_replica_intervals_have_record_budget(self):
        """Reserve records for the wait and return events checked by the device trace."""
        config = allocate_runtime_config(16)
        config.num_workers = 48
        config.task_index_num[0] = 1
        layout = _calculate_event_driven_profile_layout(
            config, extra_aic_records_per_task=1, extra_aiv_records_per_worker=2 * (4 + 8),
        )
        self.assertEqual(layout.aiv_required_records, 24)
        self.assertEqual(layout.aic_required_records,
                         _calculate_event_driven_profile_layout(config).aic_required_records + 1)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_mega_moe_uses_graph_names_and_expert_owners(self):
        """Feature: MegaKernel diagnostics.
        Description: Keep MegaMoe display semantics without a second task-matching table.
        Expectation: Mega moe uses graph names and expert owners.
        """
        topology = TaskSplitValue()
        topology.rank_id = 1
        graph = build_forward_graph(topology)
        for operator in graph.topological_sort():
            operator.task_num = 1
        runtime_config = allocate_runtime_config(16)
        runtime_config.task_num = 5

        dispatch = TaskDescC()
        dispatch.task_type = TaskType.TASK_SHMEM_PUT_MEM_SIGNAL
        dispatch.task_split_num = 64
        dispatch.task_index = 4
        runtime_config.all_tasks[0] = dispatch

        gmm1 = TaskDescC()
        gmm1.task_type = TaskType.TASK_GROUPED_MATMUL
        gmm1.task_index = 48
        runtime_config.all_tasks[1] = gmm1

        swiglu = TaskDescC()
        swiglu.task_type = TaskType.TASK_SWI_GLU
        swiglu.task_split_value = 128
        swiglu.task_index = 128
        runtime_config.all_tasks[2] = swiglu

        gmm2 = TaskDescC()
        gmm2.task_type = TaskType.TASK_GROUPED_MATMUL
        gmm2.task_index = 72
        runtime_config.all_tasks[3] = gmm2

        combine = TaskDescC()
        combine.task_type = TaskType.TASK_SHMEM_PUT_MEM_SIGNAL
        combine.task_split_num = 64
        combine.task_index = 4
        runtime_config.all_tasks[4] = combine

        options = _mega_moe_owner_options(topology, num_cube_cores=24)
        original = bytes(runtime_config)
        metadata = build_graph_metadata(graph, runtime_config, DiagnosticSpec("mega_moe", **options))
        self.assertEqual(bytes(runtime_config), original)
        self.assertEqual(
            metadata.task_stage_names,
            {0: "Dispatch", 1: "GMM1", 2: "SwiGLU", 3: "GMM2", 4: "Combine"},
        )
        self.assertEqual(metadata.task_owner_ids[0], 2)
        self.assertEqual(metadata.task_owner_ids[1], 10)
        self.assertEqual(metadata.task_owner_ids[2], 10)
        self.assertEqual(metadata.task_owner_ids[3], 11)
        self.assertEqual(metadata.task_owner_ids[4], 10)
