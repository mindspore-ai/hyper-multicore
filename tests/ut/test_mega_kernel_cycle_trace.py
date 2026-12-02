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
"""Unit tests for MegaKernel cycle-buffer decoding."""

import unittest

from hyper_multicore.diagnostics.profiler.cycle_trace import (
    CORE_HEADER,
    CUBE_SLOT_COUNT,
    GRAPH_STAGE_DESC_BASE,
    INVALID_OWNER_ID,
    PROFILE_RECORD,
    TILE_BLOCK_DESC,
    TASK_TYPE_NAMES,
    _CycleTraceConfig,
    _parse_cycle_buffer,
    _profile_buffer_bytes_for_capacities,
)
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.modules.mega_moe.backends.mxfp8.diagnostics import token_wave_track


_AIC_CAPACITY = 16
_AIV_CAPACITY = 16


def _slot_offset(core_type: int, block_id: int, cube_slot_count: int = CUBE_SLOT_COUNT) -> int:
    aic_stride = CORE_HEADER.size + _AIC_CAPACITY * PROFILE_RECORD.size
    if core_type == 1:
        return block_id * aic_stride
    aiv_stride = CORE_HEADER.size + _AIV_CAPACITY * PROFILE_RECORD.size
    return cube_slot_count * aic_stride + block_id * aiv_stride


def _profile_buffer(
    *,
    core_type: int = 1,
    block_id: int = 0,
    entry_cycle: int = 100,
    dropped_count: int = 0,
    desc_id: int = 0x10002,
    owner_id: int = INVALID_OWNER_ID,
    cube_slot_count: int = CUBE_SLOT_COUNT,
) -> bytearray:
    """Build a synthetic profile buffer with one initialized core slot."""
    buffer = bytearray(
        _profile_buffer_bytes_for_capacities(_AIC_CAPACITY, _AIV_CAPACITY, cube_slot_count)
    )
    offset = _slot_offset(core_type, block_id, cube_slot_count)
    capacity = _AIC_CAPACITY if core_type == 1 else _AIV_CAPACITY
    CORE_HEADER.pack_into(
        buffer,
        offset,
        entry_cycle,
        1,
        dropped_count,
        core_type,
        block_id,
        capacity,
        0,
    )
    PROFILE_RECORD.pack_into(
        buffer,
        offset + CORE_HEADER.size,
        110,
        160,
        desc_id,
        9,
        2,
        owner_id,
    )
    return buffer


def _parse(
    buffer: bytes, *, detailed_task_names: bool = False, aiv_capacity: int = _AIV_CAPACITY,
    cube_slot_count: int = CUBE_SLOT_COUNT,
    wave_capture: bool = False,
    profile_track=None,
) -> dict:
    return _parse_cycle_buffer(
        buffer,
        _CycleTraceConfig(
            rank=3,
            device_id=7,
            cycle_frequency_mhz=50.0,
            detailed_task_names=detailed_task_names,
            kernel_name="MegaMoe",
            owner_label="Expert",
            stage_names={0x10002: "GMM1", GRAPH_STAGE_DESC_BASE: "GMM1"},
            soc_name="Ascend910B3",
            task_stage_names={9: "GMM1"},
            cube_slot_count=cube_slot_count,
            wave_capture=wave_capture,
            profile_track=profile_track,
        ),
        aic_record_capacity=_AIC_CAPACITY,
        aiv_record_capacity=aiv_capacity,
    )


class TestMegaKernelCycleTrace(unittest.TestCase):
    """Validate schema, timing, naming, fallback, and corruption checks."""

    def test_wave_records_expose_submission_and_fix_without_synthetic_task_ids(self):
        submit = _profile_buffer(desc_id=0x10020, owner_id=3)
        fix = _profile_buffer(core_type=2, block_id=5, desc_id=0x10021)
        offset = _slot_offset(2, 5)
        submit[offset:] = fix[offset:]
        trace = _parse(submit, detailed_task_names=True, wave_capture=True, profile_track=token_wave_track)
        events = {event["name"]: event["args"] for event in trace["traceEvents"] if event["ph"] == "X"}
        self.assertEqual(events["GMM1 wave"]["wave_id"], 2)
        self.assertEqual(events["GMM1 wave"]["group_count"], 3)
        self.assertEqual(events["GMM1 wave"]["end_kind"], "submit")
        self.assertNotIn("task_id", events["GMM1 wave"])
        self.assertEqual(events["GMM1 FIX"]["tile_id"], 2)
        self.assertEqual(events["GMM1 FIX"]["end_kind"], "fix_observed")
        names = {event["args"]["name"] for event in trace["traceEvents"] if event["name"] == "thread_name"}
        self.assertEqual(names, {"AIC/0", "AIV1/2"})

    def test_512_row_task_trace_distinguishes_m_blocks(self):
        buffer = _profile_buffer(desc_id=TILE_BLOCK_DESC, owner_id=16)
        CORE_HEADER.pack_into(buffer, 0, 100, 2, 0, 1, 0, _AIC_CAPACITY, 0)
        PROFILE_RECORD.pack_into(buffer, CORE_HEADER.size + PROFILE_RECORD.size,
                                 165, 181, TILE_BLOCK_DESC, 9, 3, 16)
        events = [event for event in _parse(buffer)["traceEvents"] if event["ph"] == "X"]
        self.assertEqual([(event["name"], event["args"]["task_id"], event["args"]["tile_id"],
                           event["args"]["m_block_in_tile"]) for event in events],
                         [("GMM1", 9, 1, 0), ("GMM1", 9, 1, 1)])

    def test_empty_wave_capture_uses_worker_entry_cycle(self):
        buffer = _profile_buffer()
        CORE_HEADER.pack_into(buffer, 0, 100, 0, 0, 1, 0, _AIC_CAPACITY, 0)
        trace = _parse(buffer, wave_capture=True)
        self.assertEqual(trace["megaKernelCycleTrace"]["anchorCycle"], 100)
        self.assertEqual(trace["megaKernelCycleTrace"]["recordCount"], 0)
        self.assertFalse(any(event["ph"] == "X" for event in trace["traceEvents"]))

    def test_parse_converts_cycles_and_preserves_raw_identifiers(self):
        """Convert 50 MHz cycles to microseconds and keep raw record fields."""
        trace = _parse(_profile_buffer())
        event = next(event for event in trace["traceEvents"] if event["ph"] == "X")
        metadata = trace["megaKernelCycleTrace"]

        self.assertEqual(event["name"], "GMM1")
        self.assertEqual(event["ts"], 0.2)
        self.assertEqual(event["dur"], 1.0)
        self.assertEqual(event["args"]["task_id"], 9)
        self.assertEqual(event["args"]["stage_task_index"], 2)
        self.assertEqual(metadata["schemaVersion"], 1)
        self.assertEqual(metadata["recordCount"], 1)
        self.assertEqual(metadata["profileBufferBytes"], len(_profile_buffer()))
        self.assertEqual(metadata["recordCapacityPerCore"], {"AIC": 16, "AIV": 16})

    def test_detailed_name_uses_internal_owner_label(self):
        """Add the configured owner and one-based task number only on request."""
        trace = _parse(_profile_buffer(owner_id=5), detailed_task_names=True)
        event = next(event for event in trace["traceEvents"] if event["ph"] == "X")

        self.assertEqual(event["name"], "Expert5_GMM1_task3")
        self.assertEqual(event["args"]["owner_id"], 5)

    def test_wait_and_trigger_names_include_their_compute_stage(self):
        """Distinguish synchronization records belonging to different compute stages."""
        expected_names = {
            0x10000: "Expert5_GMM1_WaitDependency_task3",
            0x10007: "Expert5_GMM1_TriggerEvent_task3",
        }
        for desc_id, expected_name in expected_names.items():
            with self.subTest(desc_id=desc_id):
                trace = _parse(
                    _profile_buffer(desc_id=desc_id, owner_id=5),
                    detailed_task_names=True,
                )
                event = next(
                    event for event in trace["traceEvents"] if event["ph"] == "X"
                )

                self.assertEqual(event["name"], expected_name)
                self.assertEqual(event["args"]["task_stage"], "GMM1")

    def test_unknown_task_type_uses_generic_fallback(self):
        """Keep a record readable when its task type is not registered."""
        unknown_task_type = 0xFFFF
        self.assertNotIn(unknown_task_type, TASK_TYPE_NAMES)
        trace = _parse(_profile_buffer(desc_id=0x20000 + unknown_task_type))
        event = next(event for event in trace["traceEvents"] if event["ph"] == "X")

        self.assertEqual(event["name"], f"TaskType_{unknown_task_type}")
        self.assertEqual(event["args"]["task_type"], unknown_task_type)

    def test_graph_stage_descriptor_does_not_imply_task_type(self):
        """Preserve graph stage labels and raw IDs without inventing task types."""
        for desc_id, name in (
            (GRAPH_STAGE_DESC_BASE, "GMM1"),
            (GRAPH_STAGE_DESC_BASE + 1, f"DescId_{GRAPH_STAGE_DESC_BASE + 1}"),
        ):
            with self.subTest(desc_id=desc_id):
                trace = _parse(_profile_buffer(desc_id=desc_id))
                event = next(event for event in trace["traceEvents"] if event["ph"] == "X")

                self.assertEqual(event["name"], name)
                self.assertEqual(event["args"]["desc_id"], desc_id)
                self.assertEqual(event["args"]["task_stage"], "GMM1")
                self.assertNotIn("task_type", event["args"])
                self.assertEqual(trace["megaKernelCycleTrace"]["recordCount"], 1)

    def test_registered_mhc_post_task_type_preserves_its_name(self):
        """Decode registered MHC task 107 instead of treating it as unknown."""
        trace = _parse(_profile_buffer(desc_id=0x20000 + 107))
        event = next(event for event in trace["traceEvents"] if event["ph"] == "X")

        self.assertEqual(event["name"], "TaskType_MhcPost")
        self.assertEqual(event["args"]["task_type"], 107)

    def test_get_task_name_does_not_alias_mega_gate(self):
        """Decode GET using its dispatch ID without labeling MegaGate as SHMEM."""
        cases = (
            (TaskType.TASK_SHMEM_GET_MEM, "TaskType_ShmemGetMem"),
            (TaskType.TASK_GATE_SOFTPLUS, f"TaskType_{int(TaskType.TASK_GATE_SOFTPLUS)}"),
        )
        for task_type, expected_name in cases:
            with self.subTest(task_type=task_type):
                trace = _parse(_profile_buffer(desc_id=0x20000 + int(task_type)))
                event = next(event for event in trace["traceEvents"] if event["ph"] == "X")

                self.assertEqual(event["name"], expected_name)
                self.assertEqual(event["args"]["task_type"], int(task_type))

    def test_dropped_count_is_reported_without_overwriting_records(self):
        """Surface Device overflow in metadata and warnings."""
        trace = _parse(_profile_buffer(dropped_count=4))
        metadata = trace["megaKernelCycleTrace"]

        self.assertEqual(metadata["droppedRecordCount"], 4)
        self.assertEqual(metadata["warnings"], ["Device dropped 4 cycle trace records"])

    def test_aiv_slot_uses_its_own_region_and_numeric_thread_id(self):
        """Decode a sparse AIV block with the Host-known dynamic stride."""
        trace = _parse(_profile_buffer(core_type=2, block_id=3))
        event = next(event for event in trace["traceEvents"] if event["ph"] == "X")

        self.assertEqual(event["tid"], 2003)
        self.assertEqual(event["args"]["core_type"], "AIV")
        self.assertEqual(event["args"]["block_id"], 3)

    def test_parser_decodes_last_slot_with_64_vector_workers(self):
        """Decode the final AIV slot after a 32-Cube region."""
        buffer = _profile_buffer(core_type=2, block_id=63, cube_slot_count=32)
        trace = _parse(buffer, cube_slot_count=32)
        event = next(event for event in trace["traceEvents"] if event["ph"] == "X")

        self.assertEqual(event["tid"], 2063)
        self.assertEqual(event["args"]["block_id"], 63)
        self.assertEqual(trace["megaKernelCycleTrace"]["recordCount"], 1)

    def test_parser_rejects_header_identity_mismatch(self):
        """Reject a slot whose header does not match its physical region."""
        buffer = _profile_buffer()
        offset = _slot_offset(1, 0)
        CORE_HEADER.pack_into(
            buffer,
            offset,
            100,
            1,
            0,
            2,
            0,
            _AIC_CAPACITY,
            0,
        )

        with self.assertRaisesRegex(ValueError, "slot identity mismatch"):
            _parse(buffer)

    def test_parser_rejects_buffer_without_records(self):
        """Fail clearly when profiling ran without producing Device records."""
        empty = bytes(
            _profile_buffer_bytes_for_capacities(_AIC_CAPACITY, _AIV_CAPACITY)
        )

        with self.assertRaisesRegex(ValueError, "contains no records"):
            _parse(empty)


if __name__ == "__main__":
    unittest.main()
