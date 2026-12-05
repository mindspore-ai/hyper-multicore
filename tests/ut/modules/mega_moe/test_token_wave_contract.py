"""Verify the MXFP8 wave descriptor and the device's variable-row partition rules."""
import subprocess
from dataclasses import replace
from pathlib import Path

from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.launch_contract import serialize_mx_launch_metadata
from hyper_multicore.modules.mega_moe.backends.mxfp8.token_wave import (
    token_wave_profile_records, token_wave_storage_bytes,
)
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.schedule import explain_schedule
from hyper_multicore.scheduler.config import TaskType
from tests.common.native_sources import native_source


def test_token_wave_descriptor_and_partition(tmp_path):
    header = native_source(Path('hyper_multicore/ops/common/mega_moe/contracts/mx_token_wave.h'), tmp_path)
    native_source(Path('hyper_multicore/ops/common/mega_moe/contracts/mx_launch_descriptor.h'), tmp_path)
    source = tmp_path / 'contract.cpp'
    source.write_text('''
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

static_assert(ReadyBitmapWords(0) == 0 && ReadyBitmapWords(32) == 1 && ReadyBitmapWords(33) == 2);
static_assert(ReadyBitmapWindow(0x80000000, 1, 31, 24) == 3);
static_assert(ReadyBitmapWindow(0, 0xffffffff, 31, 1) == 0);
static_assert(ReadyBitmapWindow(0xffffffff, 0xffffffff, 8, 24) == 0xffffff);
constexpr auto storage = WaveStorage(307, 7, 32);
static_assert(storage.words - storage.ready_bitmaps == 20);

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
  if (sizeof(uint32_t) * WaveStorage(plan.tile_capacity, 7, 32).words != std::stoul(argv[2])) return 4;

  MxLaunchDescriptor launch{};
  std::ifstream indexed_backward(argv[3], std::ios::binary);
  if (!indexed_backward.read(reinterpret_cast<char *>(&launch), sizeof(launch))) return 5;
  constexpr uint32_t backward_tail = MX_PREWEIGHTED_BACKWARD_OPERANDS;
  if (launch.version != MX_INDEXED_BACKWARD_VERSION || launch.wave_buffer != 0 ||
      launch.buffer_count != backward_tail + MX_INDEXED_BACKWARD_OPERANDS ||
      launch.buffer_bytes[backward_tail] != 0 || launch.buffer_bytes[backward_tail + 1] != 512 ||
      launch.buffer_bytes[backward_tail + 2] != 512) return 6;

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
''', encoding='utf-8')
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
    assert token_wave_profile_records(plan, spec.local_experts) == {
        'wave': (628, 1228), 'task': (1242, 1228),
    }
    binary = tmp_path / 'contract'
    indexed_backward = tmp_path / 'launch.bin'
    indexed_backward.write_bytes(serialize_mx_launch_metadata(
        [64] * 35 + [0, 512, 512], rank=0, ep=8, experts=64, hidden=7168, local_tokens=128,
        cube_count=32, runtime_bytes=128, event_bytes=256, direction='backward', indexed_dispatch=True,
    ))
    subprocess.run(['g++', '-std=c++17', '-I', str(header.parent), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary), str(descriptor),
                    str(token_wave_storage_bytes(plan, spec.local_experts, spec.num_cube_cores)),
                    str(indexed_backward)], check=True)
