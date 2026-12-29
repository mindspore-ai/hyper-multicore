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
"""Verify the MXFP8 wave descriptor and the device's variable-row partition rules."""
import struct
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe.indexed.diagnostics import (
    MxProfileOwnerContext, _capture_token_wave_annotation, _transfer_profile_tiles, resolve_mx_profile_owner,
)
from hyper_multicore.modules.mega_moe.indexed.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.indexed.launch_contract import serialize_mx_launch_metadata
from hyper_multicore.modules.mega_moe.indexed.shared_expert import prepare_shared_tilings
from hyper_multicore.modules.mega_moe.indexed.token_wave import (
    serialize_token_wave_plan, token_wave_profile_records, token_wave_storage_bytes, validate_token_wave_device,
)
from hyper_multicore.modules.mega_moe.schedule import explain_schedule, resolve_compute_split
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.recompute import MegaMoeRecomputeOptions
from hyper_multicore.modules.mega_moe.task_options import MegaMoeTransportPayload, transport_payload
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, EVENT_PAIR_FLAG, TaskType
from tests.common.native_sources import native_source


_WAVE_CONTRACT = '''
#include <fstream>
#include "mx_launch_descriptor.h"
#include "mx_token_wave.h"

using namespace MulticoreMx;
constexpr bool CheckOutOfOrderIssuance() {
  WaveReadyCursor cursor{};
  cursor.Mark(31);
  cursor.Mark(2);
  cursor.Advance();
  if (cursor.head != 0 || !cursor.IsIssued(2) || !cursor.IsIssued(31)) return false;
  cursor.Mark(0);
  cursor.Advance();
  if (cursor.head != 1 || !cursor.IsIssued(1) || !cursor.IsIssued(30)) return false;
  cursor.Mark(0);
  cursor.Advance();
  return cursor.head == 3 && !cursor.IsIssued(0) && cursor.IsIssued(28);
}
static_assert(CheckOutOfOrderIssuance());

constexpr bool CheckFixRingWrap() {
  WaveFixCursor<true> producer{}, consumer{};
  uint32_t words[MX_TOKEN_WAVE_FIX_SLOTS]{};
  uint32_t previous[MX_TOKEN_WAVE_FIX_SLOTS]{};
  for (uint32_t step = 0; step < 96; ++step) {
    const uint32_t slot = step % MX_TOKEN_WAVE_FIX_SLOTS;
    if (producer.slot != slot || consumer.slot != slot || words[slot] != producer.phase) return false;
    if (consumer.Decode(words[slot]) != 0 || consumer.Decode(previous[slot]) != 0) return false;
    // A delayed load of tile 58 must not supply the next flag for tile 61.
    const uint32_t tile = step == 73 ? 58 : step == 77 ? 61 : step;
    words[slot] = producer.Encode(tile + 1);
    if (consumer.Decode(words[slot]) != tile + 1 || words[slot] == producer.phase) return false;
    previous[slot] = words[slot];
    words[slot] = consumer.Release();
    if (words[slot] == producer.phase || consumer.Decode(words[slot]) != 0) return false;
    if (consumer.Decode(producer.Encode(producer.kEnd)) != consumer.kEnd) return false;
    producer.Advance();
    consumer.Advance();
  }
  return true;
}
static_assert(CheckFixRingWrap());
static_assert(WaveFixCursor<false>{}.Release() == 0 && WaveFixCursor<false>::kEnd == UINT32_MAX);
static_assert(WaveFixCursor<false>{}.Decode(62) == 62);
static_assert(!IsTokenWavePlanValid({MX_TOKEN_WAVE_MAGIC, MX_TOKEN_WAVE_VERSION, 512, 256,
                                    WaveFixCursor<true>::kEnd}));

static_assert(ReadyBitmapWords(0) == 0 && ReadyBitmapWords(32) == 1 && ReadyBitmapWords(33) == 2);
static_assert(ReadyBitmapWindow(0x80000000, 1, 31, 24) == 3);
static_assert(ReadyBitmapWindow(0, 0xffffffff, 31, 1) == 0);
static_assert(ReadyBitmapWindow(0xffffffff, 0xffffffff, 8, 24) == 0xffffff);
constexpr auto storage = WaveStorage(307, 7, 32, 8);
static_assert(storage.dispatch_cursors >= storage.ready_bitmaps + 20);
static_assert(storage.dispatch_cursors % 16 == 0 && storage.dispatch_cursor_stride == 16);
static_assert(storage.words - storage.dispatch_cursors == 32 * storage.dispatch_cursor_stride);
static_assert(WaveDispatchCursorCount(64, 24) == 4);
constexpr auto large_storage = WaveStorage(38, 7, 24, 64);
static_assert(large_storage.dispatch_cursors > large_storage.ready_bitmaps + 3);
static_assert(large_storage.dispatch_cursors % 16 == 0 && large_storage.dispatch_cursor_stride == 16);

struct Operand { uint32_t input_position; };
struct TestTask { uint32_t num_inputs, num_outputs; Operand inputs[4], outputs[4]; };
constexpr TestTask valid{1, 1, {{3}}, {{0}}};
constexpr TestTask bad_input{1, 1, {{4}}, {{0}}};
constexpr TestTask bad_output{1, 1, {{0}}, {{4}}};
constexpr TestTask bad_count{5, 1, {{0}}, {{0}}};
static_assert(AreMxTaskOperandsValid(valid, 4));
static_assert(!AreMxTaskOperandsValid(bad_input, 4));
static_assert(!AreMxTaskOperandsValid(bad_output, 4));
static_assert(!AreMxTaskOperandsValid(bad_count, 4));
constexpr TokenWavePlan unsupported{MX_TOKEN_WAVE_MAGIC, MX_TOKEN_WAVE_VERSION, 768, 256};
static_assert(!IsTokenWavePlanValid(unsupported));

int main(int, char **argv) {
  TokenWavePlan plan{};
  std::ifstream descriptor(argv[1], std::ios::binary);
  if (!descriptor.read(reinterpret_cast<char *>(&plan), sizeof(plan))) return 1;
  if (!IsTokenWavePlanValid(plan) || plan.compute_rows != 512 || plan.tile_capacity != 307) return 2;
  if (plan.quant_task == 0 ||
      plan.dw2_task <= plan.quant_task || plan.first_gmm_task <= plan.dw2_task ||
      plan.activation_task <= plan.first_gmm_task || plan.dw1_task <= plan.activation_task ||
      plan.last_gmm_task <= plan.dw1_task) return 3;
  if (sizeof(uint32_t) * WaveStorage(plan.tile_capacity, 7, 32, 8).words != std::stoul(argv[2])) return 4;

  MxLaunchDescriptor launch{};
  std::ifstream indexed_backward(argv[3], std::ios::binary);
  if (!indexed_backward.read(reinterpret_cast<char *>(&launch), sizeof(launch))) return 5;
  constexpr uint32_t backward_tail = MX_PREWEIGHTED_BACKWARD_OPERANDS;
  if (launch.version != MX_INDEXED_BACKWARD_VERSION ||
      launch.wave_buffer != backward_tail + MX_INDEXED_BACKWARD_OPERANDS ||
      MxOperatorOperandCount(launch.buffer_count, launch.wave_buffer) != launch.wave_buffer ||
      launch.buffer_count != launch.wave_buffer + 2 ||
      launch.buffer_bytes[backward_tail] != 0 || launch.buffer_bytes[backward_tail + 1] != 512 ||
      launch.buffer_bytes[backward_tail + 2] != 512) return 6;

  if (BackwardIndexedOperands(MX_INDEXED_BACKWARD_VERSION, true) != 2 ||
      BackwardIndexedOperands(MX_INDEXED_MXFP8_BACKWARD_VERSION, true) != 4 ||
      BackwardIndexedOperands(MX_INDEXED_MXFP8_BACKWARD_VERSION, false) != 5 ||
      BackwardIndexedOperands(MX_INDEXED_BACKWARD_PUSH_VERSION, true) != 2 ||
      BackwardIndexedOperands(MX_INDEXED_BACKWARD_PUSH_VERSION, false) != 4) return 90;
  if (!IsReplayRangeValid(MX_INDEXED_BACKWARD_PUSH_VERSION, 42, 35, false, 0) ||
      !IsReplayRangeValid(MX_INDEXED_MXFP8_BACKWARD_VERSION, 55, 43, true, 1) ||
      IsReplayRangeValid(MX_INDEXED_MXFP8_BACKWARD_VERSION, 54, 43, true, 1) ||
      IsReplayRangeValid(MX_INDEXED_MXFP8_BACKWARD_VERSION, 55, 42, true, 1) ||
      IsReplayRangeValid(MX_INDEXED_MXFP8_BACKWARD_VERSION, 55, UINT32_MAX, true, 1)) return 91;

  // The expert starts at 11. The peer starts 480 rows inside it, so its
  // first GET overlaps two compute tiles and its final PUT is short.
  constexpr RowRange expert{11, 661};
  constexpr RowRange peer{491, 650};
  constexpr auto get = RowPartition(peer, 128, 0);
  constexpr auto put_tail = RowPartition(peer, 128, 1);
  constexpr auto cross = IntersectingPartitions(expert, 512, get);
  constexpr auto last = IntersectingPartitions(expert, 512, put_tail);
  constexpr auto ready = IntersectingPartitions(peer, 128, RowPartition(expert, 512, 1));
  static_assert(get.begin == 491 && get.end == 619);
  static_assert(put_tail.begin == 619 && put_tail.end == 650);
  static_assert(cross.begin == 0 && cross.end == 2);
  static_assert(IntersectingRows(get, RowPartition(expert, 512, 0)) == 32);
  static_assert(IntersectingRows(get, RowPartition(expert, 512, 1)) == 96);
  static_assert(last.begin == 1 && last.end == 2);
  static_assert(ready.begin == 0 && ready.end == 2);
  static_assert(RowPartition(expert, 512, 1).end == 661);
  static_assert(IntersectingPartitions(expert, 512, RowPartition(peer, 128, 2)).end == 0);

  constexpr auto first = ExpertTileIds({0, 153600}, 512, 0);
  constexpr auto empty = ExpertTileIds({153600, 153600}, 512, first.end);
  constexpr auto next = ExpertTileIds({153600, 153601}, 512, empty.end);
  static_assert(first.begin == 0 && first.end == 300);
  static_assert(empty.begin == 300 && empty.end == 300);
  static_assert(next.begin == 300 && next.end == 301);
  static_assert(WaveHeader(0, 1) == 1);
  static_assert(WaveHeader(1, 3) == 7);
  static_assert(WaveHeader(0, UINT32_MAX) == UINT32_MAX);
  constexpr WavePacket wave{3, {0, 254, 17}, 3};
  constexpr auto packet = UnpackWave(PackedWave(wave));
  static_assert(packet.stage == 3 && packet.size == 3);
  static_assert(packet.groups[0] == 0 && packet.groups[1] == 254 && packet.groups[2] == 17);
  static_assert(PackedWave({0, {0, 255}, 2}) == 0);
  static_assert(WaveColumn(0, 1, 24, 32) == 0);
  static_assert(WaveColumn(0, 2, 24, 32) == 16);
  static_assert(WaveColumn(21, 2, 24, 32) == 13);
}
'''


def test_token_wave_descriptor_and_partition(tmp_path):
    """Check token wave descriptor and partition."""
    header = native_source(Path('hyper_multicore/ops/common/mega_moe/contracts/mx_token_wave.h'), tmp_path)
    native_source(Path('hyper_multicore/ops/common/mega_moe/contracts/mx_launch_descriptor.h'), tmp_path)
    source = tmp_path / 'contract.cpp'
    source.write_text(_WAVE_CONTRACT, encoding='utf-8')
    descriptor = tmp_path / 'plan.bin'
    spec = MegaMoeSpec(
        local_num_tokens=3584, hidden_size=7168, intermediate_size=3072, num_experts=56, top_k=6,
        initial_capacity_factor=None, receive_capacity=153607, ep_size=8, ep_group=None, rank_id=0,
        num_cube_cores=32, architecture=3510, precision='mxfp8', dispatch_mode='pull',
        transport_engine='udma', schedule_policy='token_wave', compute_split=512,
    )
    runtime = build_mxfp8_runtime(spec, forward=False)
    assert runtime.config.all_event_num_triggers[runtime.config.completion_event] == 2 * spec.num_cube_cores
    narrow = build_mxfp8_runtime(replace(spec, compute_split=256), forward=False)
    wide_schedule, narrow_schedule = explain_schedule(runtime.config), explain_schedule(narrow.config)
    assert wide_schedule['schedule']['compute_split'] == 512
    assert wide_schedule['plan_sha256'] != narrow_schedule['plan_sha256']
    assert wide_schedule['runtime_sha256'] == narrow_schedule['runtime_sha256']
    stages = wide_schedule['schedule']['template_stages']
    assert stages['dw_down'][0] not in wide_schedule['tasks']
    assert all(queue['kind'] == 'aiv' and queue['worker'] % 2 for queue in wide_schedule['queues'])
    pulls = [task for task in wide_schedule['tasks'].values() if task['type'] == TaskType.TASK_SHMEM_GET_MEM]
    puts = [task for task in wide_schedule['tasks'].values() if task['type'] == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL]
    assert pulls and all(task['completion'] == 'tile_rows' and 'trigger_event' not in task for task in pulls)
    assert puts and all(task['readiness'] == 'last_gmm_tiles' and 'dependent_event' not in task for task in puts)
    plan = runtime.wave_descriptor
    descriptor.write_bytes(plan)
    assert token_wave_profile_records(plan, spec.local_experts, runtime.config, runtime.gmm_descriptors) == {
        'wave': (628, 1228), 'task': (1563, 2149),
    }
    binary = tmp_path / 'contract'
    indexed_backward = tmp_path / 'launch.bin'
    indexed_backward.write_bytes(serialize_mx_launch_metadata(
        [64] * 35 + [0, 512, 512, 76, 1024], rank=0, ep=8, experts=64, hidden=7168, local_tokens=128,
        cube_count=32, runtime_bytes=128, event_bytes=256, wave_buffer=38, direction='backward', indexed_dispatch=True,
    ))
    subprocess.run(['g++', '-std=c++17', '-I', str(header.parent), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary), str(descriptor),
                    str(token_wave_storage_bytes(plan, spec.local_experts, spec.num_cube_cores, spec.ep_size)),
                    str(indexed_backward)], check=True)



@pytest.mark.parametrize(('forward', 'records_per_tile'), [(True, 10), (False, 8)])
def test_wide_gmm_profile_budget_includes_multiple_n_blocks_per_cube(forward, records_per_tile):
    """Check wide gmm profile budget includes multiple n blocks per cube."""
    spec = MegaMoeSpec(
        local_num_tokens=1024, hidden_size=8320, intermediate_size=8256, num_experts=14, top_k=6,
        initial_capacity_factor=None, receive_capacity=6144, ep_size=2, ep_group=None, rank_id=0,
        num_cube_cores=32, architecture=3510, precision='mxfp8', dispatch_mode='pull',
        transport_engine='udma', schedule_policy='token_wave', compute_split=512,
    )
    validate_token_wave_device(spec)
    runtime = build_mxfp8_runtime(spec, forward=forward)
    tiles = struct.unpack_from('<I', runtime.wave_descriptor, 16)[0]
    floors = token_wave_profile_records(runtime.wave_descriptor, spec.local_experts,
                                       runtime.config, runtime.gmm_descriptors)
    assert floors['task'][0] == records_per_tile * tiles + 4 * spec.local_experts


def test_activation_replay_credits_only_the_weight_gradient():
    """Check activation replay credits only the weight gradient."""
    spec = MegaMoeSpec(
        local_num_tokens=4096, hidden_size=7168, intermediate_size=2560, num_experts=56, top_k=6,
        initial_capacity_factor=None, receive_capacity=24576, ep_size=8, ep_group=None, rank_id=0,
        num_cube_cores=32, architecture=3510, precision='mxfp8', dispatch_mode='pull',
        transport_engine='udma', schedule_policy='token_wave', compute_split=256,
        recompute=MegaMoeRecomputeOptions(activation=True),
    )
    runtime = build_mxfp8_runtime(spec, forward=False)
    cfg = runtime.config
    stages = cfg.schedule_info['template_stages']
    restore, count = stages['restore_activation']
    assert struct.unpack_from('<19I', runtime.wave_descriptor)[16] == restore
    assert count == spec.local_experts * spec.num_cube_cores
    assert set(range(restore, restore + count)) <= cfg.template_task_ids
    for expert in range(spec.local_experts):
        offset = expert * spec.num_cube_cores
        begin = restore + offset
        restores = cfg.all_tasks[begin:begin + spec.num_cube_cores]
        event = cfg.all_tasks[restore].trigger_event + expert
        assert {task.dependent_event for task in restores} == {EVENT_INVALID_ID}
        assert {task.trigger_event for task in restores} == {event}
        assert {task.num_outputs for task in restores} == {2}
        assert cfg.all_event_num_triggers[event] == spec.num_cube_cores
        dy = cfg.all_tasks[stages['quant_input'][0] + offset].trigger_event
        da = cfg.all_tasks[stages['da'][0] + offset]
        dw2 = cfg.all_tasks[stages['dw_down'][0] + offset]
        assert da.dependent_event == dy
        pair = cfg.all_events[dw2.dependent_event & ~EVENT_PAIR_FLAG]
        assert dw2.dependent_event & EVENT_PAIR_FLAG
        assert {pair.first_event, pair.second_event} == {dy, event}


@pytest.mark.parametrize('weighted', [False, True])
def test_input_replay_shares_dispatch_owners_and_releases_dw1(weighted):
    """Check input replay shares dispatch owners and releases dw1."""
    spec = MegaMoeSpec(
        local_num_tokens=4096, hidden_size=7168, intermediate_size=2560, num_experts=56, top_k=6,
        initial_capacity_factor=None, receive_capacity=24576, ep_size=8, ep_group=None, rank_id=2,
        num_cube_cores=32, architecture=3510, precision='mxfp8', dispatch_mode='pull',
        transport_engine='udma', udma_dual_qp=True, schedule_policy='token_wave', compute_split=256,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True), prioritize_routed=True,
        apply_probs_before_fc2=weighted,
    )
    runtime = build_mxfp8_runtime(spec, forward=False)
    cfg = runtime.config
    control = build_mxfp8_runtime(replace(spec, prioritize_routed=False), forward=False).config

    def _combine_order(config, queue):
        indices = config.vector_task_indices[queue.begin:queue.end:queue.stride]
        tasks = (config.all_tasks[index] for index in indices)
        return [task.task_index for task in tasks if task.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL]

    for before, after in zip(control.worker_queues[spec.num_cube_cores + 1::2],
                             cfg.worker_queues[spec.num_cube_cores + 1::2]):
        assert _combine_order(control, before) == _combine_order(cfg, after)
    combine = next(task for task in cfg.all_tasks if task.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL)
    assert transport_payload(combine) == (MegaMoeTransportPayload.TOKENS_WITH_PROBABILITY_GRADIENTS
                                          if weighted else MegaMoeTransportPayload.TOKENS)
    terminate = cfg.all_tasks[cfg.task_num]
    assert terminate.dependent_event == combine.trigger_event != terminate.trigger_event
    assert cfg.all_event_num_triggers[combine.trigger_event] == runtime.graph.get_op('combine').task_num
    stages = cfg.schedule_info['template_stages']
    _, _, _, _, _, dispatch, *_, get, quant = struct.unpack_from('<19I', runtime.wave_descriptor)
    assert quant == stages['restore_input_quant'][0]
    fragments = spec.num_experts * (spec.local_num_tokens // spec.dispatch_split)
    assert set(range(get, get + fragments)) <= cfg.template_task_ids
    scalar = MegaMoeTransportPayload.TOKENS_WITH_PROBABILITIES if weighted else MegaMoeTransportPayload.TOKENS
    for original, replay in zip(range(dispatch, dispatch + fragments), range(get, get + fragments)):
        first, second = cfg.all_tasks[original], cfg.all_tasks[replay]
        assert transport_payload(second) == MegaMoeTransportPayload.TOKENS
        assert transport_payload(first) == scalar
        assert first.extra_value_1 == (second.extra_value_1 | scalar)
        assert first.task_index == second.task_index
        assert second.inputs[1].input_position == 13
    base = cfg.all_tasks[get].trigger_event
    for expert in range(spec.local_experts):
        offset = expert * spec.num_cube_cores
        assert cfg.all_event_num_triggers[base + expert] == spec.num_cube_cores
        restore = cfg.all_tasks[quant + offset]
        assert restore.dependent_event == base + expert
        assert restore.num_outputs == 2
        dw1 = cfg.all_tasks[stages['dw_up'][0] + offset]
        assert dw1.trigger_event != combine.trigger_event
        du = cfg.all_tasks[stages['activation_grad'][0] + offset].trigger_event
        assert dw1.dependent_event & EVENT_PAIR_FLAG
        pair = cfg.all_events[dw1.dependent_event & ~EVENT_PAIR_FLAG]
        assert {pair.first_event, pair.second_event} == {du, restore.trigger_event}
        if weighted:
            activation = cfg.all_tasks[stages['restore_activation'][0] + offset]
            dispatch_event = cfg.all_tasks[dispatch + expert * (fragments // spec.num_experts)].trigger_event
            assert activation.dependent_event == dispatch_event
            assert cfg.all_event_num_triggers[dispatch_event] == spec.num_cube_cores
            grad = cfg.all_tasks[stages['activation_grad'][0] + offset]
            assert grad.dependent_event & EVENT_PAIR_FLAG
            pair = cfg.all_events[grad.dependent_event & ~EVENT_PAIR_FLAG]
            da = cfg.all_tasks[stages['da'][0] + offset]
            assert {pair.first_event, pair.second_event} == {da.trigger_event, activation.trigger_event}


@pytest.mark.parametrize('forward', [True, False])
def test_full_shared_priority_partitions_wave_candidates(forward):
    """Check full shared priority partitions wave candidates."""
    spec = MegaMoeSpec(
        local_num_tokens=4096, hidden_size=7168, intermediate_size=2560, num_experts=56, top_k=6,
        initial_capacity_factor=None, receive_capacity=24576, ep_size=8, ep_group=None, rank_id=2,
        num_cube_cores=32, architecture=3510, precision='mxfp8', dispatch_mode='pull',
        transport_engine='udma', udma_dual_qp=True, schedule_policy='token_wave', compute_split=256,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True), prioritize_routed=True,
        shared_intermediate_size=2560, shared_stage_endpoints=('down', 'dx'),
    )
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=True)
    runtime = build_mxfp8_runtime(spec, forward=forward, shared_tilings=tilings)
    cfg = runtime.config
    shared = set()
    shared_tail = set()
    offset = 0
    for op in runtime.graph.topological_sort():
        if op.name.startswith('shared_'):
            group = shared_tail if not forward and op.name in {'shared_dw2', 'shared_dw1'} else shared
            group.update(range(offset, offset + op.task_num))
        offset += op.task_num
    candidates = set()
    cube_tail = set()
    for worker, queue in enumerate(cfg.worker_queues):
        on_cube = worker < spec.num_cube_cores
        indices = cfg.cube_task_indices if on_cube else cfg.vector_task_indices
        split = cfg.worker_queue_splits[worker]
        candidates.update(indices[split:queue.end:queue.stride])
        if on_cube:
            cube_tail.update(indices[queue.begin:split:queue.stride])
    assert candidates == shared
    assert cube_tail == shared_tail
    assert candidates.isdisjoint(cfg.template_task_ids)
    if not forward:
        graph = runtime.graph
        da, dw2 = graph.get_op('shared_da'), graph.get_op('shared_dw2')
        assert da.predecessors == dw2.predecessors == [graph.get_op('shared_quant_dy')]
        assert graph.get_op('shared_swiglu_grad_quant').predecessors == [da]
        dx, dw1 = graph.get_op('shared_dx'), graph.get_op('shared_dw1')
        assert dx.predecessors == dw1.predecessors == [graph.get_op('shared_swiglu_grad_quant')]


@pytest.mark.parametrize(('partial', 'backward_dtype'), [('bfloat16', 'bf16'), ('float32', 'mxfp8')])
def test_indexed_push_wave_composes_shared_replay_and_epilogue(partial, backward_dtype):
    """Check indexed push wave composes shared replay and epilogue."""
    spec = MegaMoeSpec(
        local_num_tokens=4096, hidden_size=2304, intermediate_size=2560, num_experts=64, top_k=6,
        initial_capacity_factor=1.25, receive_capacity=30720, ep_size=8, ep_group=None, rank_id=2,
        num_cube_cores=32, architecture=3510, precision='mxfp8', dispatch_mode='push',
        transport_engine='udma', udma_dual_qp=True, schedule_policy='token_wave', compute_split=256,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True), prioritize_routed=True,
        shared_intermediate_size=2304, shared_stage_endpoints=('down', 'dx'), fuse_token_permute=True,
        fuse_token_unpermute=True, fuse_backward_epilogue=True, apply_probs_before_fc2=True,
        forward_dispatch_dtype='mxfp8', backward_dispatch_dtype=backward_dtype, partial_weight_grad_dtype=partial,
    )
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=True)
    forward = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    assert 'quant_input' not in forward.config.schedule_info['template_stages']
    assert forward.config.completion_event == 0 and forward.combine_event > 0
    native_puts = [task for task in explain_schedule(forward.config)['tasks'].values()
                   if task['type'] == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL]
    assert any(task.get('completion') == 'remote_tile_rows' for task in native_puts)
    assert any(task.get('readiness') == 'last_gmm_tiles' for task in native_puts)

    backward = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    config = backward.config
    tasks = {}
    start = 0
    for op in backward.graph.topological_sort():
        tasks[op.name] = config.all_tasks[start]
        start += op.task_num
    replay = tasks['restore_input_dispatch']
    receive_slot = replay.outputs[0].input_position
    assert replay.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL and replay.extra_value_0 == 1
    assert receive_slot != tasks['dispatch'].outputs[0].input_position
    assert receive_slot == tasks['restore_input_quant'].inputs[0].input_position
    assert tasks['restore_input_quant'].dependent_event == replay.trigger_event + spec.rank_id * spec.local_experts
    assert config.all_event_num_triggers[tasks['restore_activation'].dependent_event] == 1
    if backward_dtype == 'mxfp8':
        quant = tasks['quant_dy']
        assert backward.source_quant_event
        assert config.all_event_num_triggers[backward.source_quant_event] == spec.num_cube_cores - 1
        assert tasks['da'].dependent_event == quant.dependent_event == tasks['restore_activation'].dependent_event
        assert quant.num_outputs == 2
        pair = config.all_events[tasks['dw2'].dependent_event & ~EVENT_PAIR_FLAG]
        assert {pair.first_event, pair.second_event} == {quant.trigger_event, tasks['restore_activation'].trigger_event}
    assert tasks['backward_restore_dx'].dependent_event & EVENT_PAIR_FLAG
    for lane in range(spec.num_cube_cores):
        worker = spec.num_cube_cores + 2 * lane
        queue = config.worker_queues[worker]
        tail_end = config.worker_queue_splits[worker]
        tail = config.vector_task_indices[queue.begin:tail_end:queue.stride]
        restores = [config.all_tasks[tid].task_index for tid in tail
                    if config.all_tasks[tid].task_type == TaskType.TASK_MX_RESTORE_DX]
        assert restores == [lane]
    if partial == 'bfloat16':
        assert tasks['dw1'].trigger_event == tasks['backward_write_dw1'].dependent_event
    else:
        assert tasks['dw1'].trigger_event == EVENT_INVALID_ID


def test_push_wave_trace_uses_destination_expert_and_only_labels_local_tiles():
    """Check push wave trace uses destination expert and only labels local tiles."""
    spec = SimpleNamespace(rank_id=1, local_experts=2, num_experts=4, hidden_size=64,
                           local_num_tokens=256, compute_split=256, dispatch_mode='push')
    context = MxProfileOwnerContext(spec)
    replay = SimpleNamespace(name='restore_input_dispatch')
    remote = SimpleNamespace(task_split_num=8, task_index=0)
    local = SimpleNamespace(task_split_num=8, task_index=4)
    assert resolve_mx_profile_owner(replay, remote, context) == 0
    assert resolve_mx_profile_owner(replay, local, context) == 2
    routes = ([0] * 4, [8192, 0, 8192, 0], 128, 'push')
    tiles = ((0, 0), (256, 1))
    assert not _transfer_profile_tiles({'stage_task_index': 0}, routes, spec, tiles)
    assert _transfer_profile_tiles({'stage_task_index': 4}, routes, spec, tiles) == (0,)


@pytest.mark.parametrize(('ep', 'cores', 'rank'), [(8, 32, 2), (64, 24, 63)])
def test_token_wave_dispatch_matches_filtered_worker_queues(ep, cores, rank):
    """Check token wave dispatch matches filtered worker queues."""
    scheduler = MegaMoeSchedulerOptions(policy='token_wave')
    tuning = MegaMoeTuningOptions(dispatch_mode='pull', dispatch_split=256, scheduler=scheduler)
    spec = MegaMoeSpec(
        local_num_tokens=512, hidden_size=6144, intermediate_size=2048, num_experts=ep * 7, top_k=8,
        initial_capacity_factor=None, receive_capacity=8192, ep_size=ep, ep_group=None, rank_id=rank,
        num_cube_cores=cores, architecture=3510, precision='mxfp8', dispatch_mode='pull',
        transport_engine='udma', udma_dual_qp=True, pair_peer_puts=False,
        schedule_policy=scheduler.policy, compute_split=resolve_compute_split(tuning, scheduler, 'staged'),
        dispatch_split=tuning.dispatch_split,
    )
    validate_token_wave_device(spec)
    limits = [i % 3 for i in range(spec.num_experts)]
    fragments = spec.local_num_tokens // spec.dispatch_split
    fragments_per_peer = spec.local_experts * fragments
    for forward in (True, False):
        runtime = build_mxfp8_runtime(spec, forward=forward)
        cfg = runtime.config
        plan = explain_schedule(cfg)
        assert len(plan['queues']) == spec.num_cube_cores
        owners = {}
        descriptor = runtime.wave_descriptor
        start = struct.unpack_from('<6I', descriptor)[5]
        header_bytes = struct.calcsize('<19I')
        queue_words = spec.local_experts + 2
        runs_pos = header_bytes + 4 * cores * queue_words
        runs = list(struct.iter_unpack('<3I', descriptor[runs_pos:]))
        for queue in plan['queues']:
            lane = queue['worker'] // 2
            dispatch_end, *route_offsets = struct.unpack_from(f'<{queue_words}I', descriptor,
                                                               header_bytes + lane * queue_words * 4)
            original = cfg.worker_queues[cores + queue['worker']]
            split = (dispatch_end - original.begin) // original.stride
            expected = []
            for i, task_id in enumerate(queue['tasks']):
                task = cfg.all_tasks[task_id]
                assert (i < split) == (task.task_type == TaskType.TASK_SHMEM_GET_MEM)
                if task.task_type == TaskType.TASK_SHMEM_GET_MEM:
                    peer = task.task_index // fragments_per_peer
                    if peer != spec.rank_id:
                        assert owners.setdefault(peer, queue['worker']) == queue['worker']
                    route, slot = divmod(task.task_index, fragments)
                    if slot < limits[route]:
                        expected.append(task_id)
            actual = []
            for begin, end in zip(route_offsets, route_offsets[1:]):
                active = [(slot, index, start + route * fragments + slot)
                          for index, (route, first, step) in enumerate(runs[begin:end])
                          for slot in range(first, limits[route], step)]
                actual.extend(task_id for _, _, task_id in sorted(active))
            assert actual == expected
        assert owners.keys() == set(range(ep)) - {rank}
        assert len(set(owners.values())) == min(cores, ep - 1)


def _trace_packet_scratch(descriptor, expert_count, architecture, direction):
    """Encode the same synthetic producer packets in the two physical scratch layouts."""
    capacity = struct.unpack_from('<5I', descriptor)[4]
    scratch = bytearray(token_wave_storage_bytes(descriptor, expert_count, 32, 8, architecture=architecture))
    packet_words = (0, 0, 0, 0x80000201, 1, 2, 0, 6)
    if direction == 'backward':
        packet_words += (2, 0, 0, 9)
    packet_words += (0, 0, 0, 0xFFFFFFFF)
    first_word = 1 + expert_count + capacity * 5
    if architecture == 2201:
        first_word = (first_word + 3) // 4 * 4
    for word, value in enumerate(packet_words, first_word):
        index = word // 8 * 32 + word % 8 if architecture == 2201 else word
        struct.pack_into('<I', scratch, 4 * index, value)
    return scratch


@pytest.mark.parametrize(('split', 'direction', 'first', 'last', 'quant'), [
    (256, 'forward', 'Up', 'Down', 'QuantX'),
    (512, 'backward', 'Da', 'Dx', 'QuantDy'),
])
@pytest.mark.parametrize('architecture', (2201, 3510))
def test_detailed_trace_links_tiles_across_task_and_wave(split, direction, first, last, quant, architecture):
    """Match exact Wave membership and a transfer spanning two Tiles after an empty expert."""
    expert_count = 2
    spec = SimpleNamespace(local_experts=expert_count, rank_id=2, local_num_tokens=1024, num_cube_cores=32,
                           hidden_size=64, compute_split=split, architecture=architecture)
    descriptor = serialize_token_wave_plan(receive_capacity=split + 80, local_experts=expert_count,
                                           compute_split=split, stage_tasks=(0, 1, 2, 3))
    scratch = _trace_packet_scratch(descriptor, expert_count, architecture, direction)
    group_list = torch.tensor([0, split + 80])
    offsets = torch.tensor([0, (split - 32) * spec.hidden_size])
    sizes = torch.tensor([0, 64 * spec.hidden_size])
    routes = {stage: (offsets, sizes, 128, 'pull') for stage in ('Dispatch', 'Combine')}

    def _event(name, stage, **args):
        return {'ph': 'X', 'name': name, 'args': {'task_stage': stage, **args}}

    for wave in (False, True):
        entries = [_event('Expert5_Dispatch_task9', 'Dispatch', stage_task_index=8),
                   _event(f'Expert5_{quant}_task1', quant, stage_task_index=0, task_id=1),
                   _event('Expert5_Combine_task9', 'Combine', stage_task_index=8)]
        if wave:
            entries.extend([
                _event(f'{first} wave', first, wave_id=0),
                _event(f'{first} FIX', first, tile_id=1, end_kind='fix_observed'),
                _event(f'{last} wave', last, wave_id=1),
            ])
            expected = [f'{first}_wave0_tile_0_tile_1', f'{first}_wave0_FIX_task2_tile_1',
                        f'{last}_wave1_tile_0_tile_1']
            if direction == 'backward':
                entries.append(_event('Dw2', 'Dw2', schedule_index=2, task_template_id=100, block_id=3))
                expected.append('Expert5_Dw2_task36')
        else:
            entries.extend(_event(f'Expert5_{first}_task2', first, tile_id=1,
                                 m_block_in_tile=split // 256 - 1, n_block=column) for column in (0, 32))
            expected = [f'Expert5_{first}_task2_tile_1', f'Expert5_{first}_task2_n_32_tile_1']
        annotate = _capture_token_wave_annotation(
            'wave' if wave else 'task', spec=spec, quant_stages=(quant,), wave_stages=(first, last),
            descriptor=descriptor, scratch=torch.frombuffer(scratch, dtype=torch.uint8),
            group_list=group_list, routes=routes, resolve_task_index=lambda task_id: 33,
        )
        short = [{**item, 'args': dict(item['args'])} for item in entries]
        annotate({'traceEvents': short, 'megaKernelCycleTrace': {'detailedTaskNames': False}})
        annotate({'traceEvents': entries, 'megaKernelCycleTrace': {'detailedTaskNames': True}})
        assert [item['args'] for item in short] == [item['args'] for item in entries]
        assert entries[1]['args']['stage_task_index'] == 33 and entries[1]['args']['tile_id'] == 0
        assert [item['name'] for item in entries] == [
            'Expert5_Dispatch_task9_tile_0_tile_1', f'Expert5_{quant}_task1_tile_0',
            'Expert5_Combine_task9_tile_0_tile_1', *expected,
        ]
        if wave:
            fix = entries[4]['args']
            assert (fix['wave_id'], fix['tile_ids']) == (0, [1])
            assert 'task_number' not in fix
            if direction == 'backward':
                dw = entries[-1]['args']
                assert (dw['task_id'], dw['owner_id'], dw['task_number']) == (135, 5, 36)
                assert 'wave_id' not in dw and 'tile_ids' not in dw
