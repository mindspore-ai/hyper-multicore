// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once

#include "common/mega_moe/indexed_route_record.h"
#include "common/mega_moe/contracts/mx_token_wave.h"
#include "common/mega_moe/adapters/arch_traits.h"
#if HMC_INDEXED_ARCH == 22
#include "common/mega_moe/adapters/arch22/indexed_rows.h"
#else
#include "common/mega_moe/adapters/arch35/indexed_rows.h"
#endif

namespace MulticoreMx {
using RowTransfer = MulticoreRuntime::IndexedArch::IndexedRows;

__aicore__ inline void CheckIndexedSlice(const MulticoreMoE::TransferSlice &slice) {
  if (slice.engine != kIndexedEngine || slice.source < 0 || slice.destination < 0 ||
      slice.first % slice.hidden || slice.count % slice.hidden ||
      slice.source % slice.hidden || slice.destination % slice.hidden) AscendC::Trap();
}

__aicore__ inline GM_ADDR IndexedReceivedProbabilities(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                                        const __gm__ MxLaunchDescriptor *launch,
                                                        uint64_t first, uint32_t rows) {
  using MulticoreRuntime::GetMegaMoeTransportPayload;
  using MulticoreRuntime::MegaMoeTransportPayload;
  using MulticoreRuntime::ProbabilityLayout;
  using MulticoreRuntime::ProbabilityPlane;
  if (task.num_outputs != 2 || GetMegaMoeTransportPayload(task) != MegaMoeTransportPayload::TOKENS_WITH_PROBABILITIES)
    AscendC::Trap();
  const auto &aux = task.outputs[1];
  const uint64_t stride = aux.dim[1];
  if (first + rows > stride ||
      (ProbabilityLayout::RECEIVED * stride + first + rows) * sizeof(float) > launch->buffer_bytes[aux.input_position])
    AscendC::Trap();
  return ProbabilityPlane(inputs[aux.input_position], stride, ProbabilityLayout::RECEIVED) + first * sizeof(float);
}

__aicore__ inline void WriteIndexedProbabilities(GM_ADDR destination, AscendC::LocalTensor<uint32_t> records,
                                                 uint32_t rows, AscendC::TPipe &pipe) {
  using AscendC::DataCopyPad;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::SetFlag;
  using AscendC::TBuf;
  using AscendC::TPosition;
  using AscendC::WaitFlag;
  TBuf<TPosition::VECCALC> probability_buffer;
  pipe.InitBuffer(probability_buffer, (rows + 7) / 8 * 8 * sizeof(uint32_t));
  auto probabilities = probability_buffer.Get<uint32_t>();
  for (uint32_t row = 0; row < rows; ++row) {
    probabilities.SetValue(row, records.GetValue(kIndexedRecordWords * row + 1));
  }
  GlobalTensor<uint32_t> output;
  output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(destination));
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  DataCopyPad(output, probabilities, {1, rows * static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0});
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

struct WavePushCredit {
  __gm__ int32_t *counters;
  uint32_t compute_rows;
};

__aicore__ inline void CreditIndexedPushRows(WavePushCredit credit, WaveDestination expert,
                                             uint64_t row, uint32_t rows, int32_t peer) {
  const uint64_t end = row + rows;
  for (; row < end;) {
    const uint32_t tile = (row - expert.row_begin) / credit.compute_rows;
    const uint64_t next = expert.row_begin + static_cast<uint64_t>(tile + 1) * credit.compute_rows;
    const uint64_t limit = next < end ? next : end;
    plane::signal_add(credit.counters + expert.tile_begin + tile, limit - row, peer);
    row = limit;
  }
}

// All indexed transfers use the same row format. The replay block is independent
// of the dY tail so either payload can remain BF16.
struct IndexedScales {
  uint32_t source;
  uint32_t received;
  uint32_t packed;

  __aicore__ inline bool Valid(const __gm__ MxLaunchDescriptor *launch, uint32_t input,
                              uint64_t end_row) const {
    return launch->buffer_bytes[input] / 32 <= launch->buffer_bytes[source] &&
           end_row * (launch->hidden / 32) <= launch->buffer_bytes[received];
  }
};

__aicore__ inline IndexedScales DispatchScales(const __gm__ MxLaunchDescriptor *launch, uint32_t operands,
                                             bool replay) {
  if (replay) {
    const auto slot = launch->replay_slot;
    if (!slot) return {};
    return {slot + REPLAY_SOURCE_SCALE, slot + REPLAY_RECEIVED_SCALE, slot + REPLAY_PACKED_SCALE};
  }
  if (launch->version == MX_INDEXED_MXFP8_PUSH_VERSION) return {operands - 1, MX_FORWARD_RECEIVED_SCALE, 0};
  if (!IsQuantizedBackward(launch->version)) return {};
  return {operands - 1, MX_BACKWARD_RECEIVED_SCALE, PackedPullScaleSlot(launch)};
}

__aicore__ inline void ValidateIndexedPushBounds(const __gm__ MxLaunchDescriptor *launch, uint32_t base,
    uint64_t layout_bytes, uint64_t record_limit, uint64_t source_end, uint64_t target_end,
    uint32_t record_bytes, uint32_t row_bytes, uint32_t scale_bytes, uint32_t output_slot,
    uint32_t source_slot, IndexedScales slots, uint32_t worker,
    uint32_t probability_bytes, bool local, bool replay, bool quantized) {
  if (quantized && !local) {
    const uint32_t probability_scratch = launch->cube_count * probability_bytes;
    const uint32_t scale_tile = kDispatchTileRows * scale_bytes;
    if (scale_bytes % sizeof(uint16_t) ||
        launch->buffer_bytes[base + 1] < probability_scratch + launch->cube_count * scale_tile) AscendC::Trap();
  }
  if (layout_bytes > launch->buffer_bytes[base] || source_end * record_bytes > record_limit ||
      target_end * row_bytes > launch->buffer_bytes[output_slot] ||
      (!local && !replay && (worker / 2 + 1) * probability_bytes > launch->buffer_bytes[base + 1]) ||
      (quantized && (!slots.Valid(launch, source_slot, target_end) ||
          (!replay && static_cast<uint64_t>(launch->local_tokens) * row_bytes > launch->buffer_bytes[source_slot])))) {
    AscendC::Trap();
  }
}

#if HMC_INDEXED_ARCH == 22
__aicore__ inline void CheckJointPush(bool quantized, bool dual_qp, uint32_t bytes, uint32_t hidden) {
  if (quantized || dual_qp || bytes % 32 || bytes != hidden * 2) AscendC::Trap();
}
#endif

__aicore__ inline void ExecuteIndexedPushTile(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
    const __gm__ MxLaunchDescriptor *launch, const WavePushCredit &credit, const WaveDestination &destination,
    uint64_t source_row, uint64_t destination_row, uint32_t rows, uint32_t base,
    uint32_t output_slot, uint32_t scale_slot,
    GM_ADDR input, GM_ADDR input_scale, GM_ADDR scratch, uint32_t row_bytes, uint32_t scale_bytes,
    uint32_t worker, uint32_t probability_scratch_bytes, uint32_t scale_tile_bytes,
    uint32_t peer, bool local, bool replay, bool quantized, bool dual_qp, bool tiled) {
  using AscendC::DataCopyPad;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::SetFlag;
  using AscendC::TBuf;
  using AscendC::TPipe;
  using AscendC::TPosition;
  using AscendC::WaitFlag;
  constexpr uint32_t record_bytes = kIndexedRecordWords * sizeof(uint32_t);
  GM_ADDR remote_probs = nullptr;
  TPipe pipe;
  TBuf<TPosition::VECCALC> index_buffer;
  pipe.InitBuffer(index_buffer, (rows + 3) / 4 * 4 * record_bytes);
  auto records = index_buffer.Get<uint32_t>();
  GlobalTensor<uint32_t> index;
  index.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[base] + source_row * record_bytes));
  DataCopyPad(records, index, {1, rows * record_bytes, 0, 0, 0}, {false, 0, 0, 0});
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  auto data = inputs[output_slot] + destination_row * row_bytes;
  auto scale = quantized ? inputs[scale_slot] + destination_row * scale_bytes : nullptr;
  const auto packed_storage = quantized && !local
      ? inputs[base + 1] + probability_scratch_bytes + (worker / 2) * scale_tile_bytes : nullptr;
  const bool source_weight = HMC_INDEXED_ARCH == 22 &&
      UseJointSourceWeight(launch->version, launch->joint_stride, launch->hidden);
  if (source_weight && !IsForwardPush(launch->version) && !replay) {
#if HMC_INDEXED_ARCH == 22
    CheckJointPush(quantized, dual_qp, row_bytes, launch->hidden);
    PushWeightedRows(MappedAddress(data, peer, local), input, records, rows, launch->hidden, pipe);
#endif
  } else {
    RowTransfer::Push(data, input, scale, input_scale, packed_storage, records, rows, row_bytes,
                      scale_bytes, peer, local, quantized, dual_qp, pipe);
  }
  if (!replay && !source_weight) {
    auto probs = IndexedReceivedProbabilities(task, inputs, launch, destination_row, rows);
    WriteIndexedProbabilities(local ? probs : scratch, records, rows, pipe);
    if (!local) remote_probs = probs;
  }
  pipe.Destroy();
  if (remote_probs != nullptr) {
    plane::put_complete<uint8_t>(remote_probs, scratch, rows * sizeof(uint32_t), peer, kIndexedEngine);
  }
  // A Tile can advance as soon as its part of this transfer is visible.
  if (tiled) CreditIndexedPushRows(credit, destination, destination_row, rows, peer);
}

__aicore__ inline uint32_t IndexedPushTileRows(bool forward, bool quantized, bool local) {
  // Remote BF16 forward uses a larger window without scale scratch.
  return forward && !quantized && !local ? 512 : kDispatchTileRows;
}

__aicore__ static __attribute__((noinline)) bool RunIndexedPush(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                      GM_ADDR descriptor, GM_ADDR events,
                                      const __gm__ MxLaunchDescriptor *launch, uint32_t worker,
                                      WavePushCredit credit = {}) {
  using AscendC::DataCopyPad;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::SetFlag;
  using AscendC::TBuf;
  using AscendC::TPipe;
  using AscendC::TPosition;
  using AscendC::Trap;
  using AscendC::WaitFlag;
  using MulticoreRuntime::UsesDualQp;
  const auto route = MulticoreMoE::ResolveTransferRoute(task, descriptor);
  const auto slice = MulticoreMoE::ResolveTransfer(task, inputs, route);
  const bool first = task.task_index % route.fragments == 0;
  // All fragments for this source and expert target one credit counter. The
  // first carries the empty credits; every populated fragment still waits for its own PUTs.
  const uint32_t empty = first && slice.valid_tiles < static_cast<uint64_t>(route.fragments)
      ? route.fragments - slice.valid_tiles : 0;
  const bool forward = IsForwardPush(launch->version);
  const bool replay = !forward && task.extra_value_0 == MX_INDEXED_INPUT_REPLAY;
  if (slice.count > 0) {
    CheckIndexedSlice(slice);
    const bool local = route.peer == plane::my_pe();
    const bool dual_qp = UsesDualQp(task);
    const uint32_t operands = MxOperatorOperandCount(launch->buffer_count, launch->wave_buffer);
    const auto slots = DispatchScales(launch, operands, replay);
    const bool quantized = slots.received != 0;
    const uint32_t base = operands - (forward ? ForwardIndexedOperands(launch->version) :
        MX_INDEXED_BACKWARD_PUSH_OPERANDS + (IsQuantizedBackward(launch->version) ? MX_QUANT_X_ROW_OPERANDS : 0));
    const uint32_t row_bytes = slice.hidden * (quantized ? 1 : sizeof(bfloat16_t));
    const uint32_t scale_bytes = slice.hidden / 32;
    const uint32_t source_slot = task.inputs[1].input_position;
    const uint32_t output_slot = task.outputs[0].input_position;
    const uint64_t source_row = (slice.source + slice.first) / slice.hidden;
    const uint64_t target_row = (slice.destination + slice.first) / slice.hidden;
    const uint32_t count = slice.count / slice.hidden;
    const bool tiled = credit.counters != nullptr && !replay;
    const uint64_t layout_bytes = credit.counters == nullptr ? 0 : route.experts * sizeof(WaveDestination);
    const uint64_t record_limit = launch->buffer_bytes[base] - layout_bytes;
    constexpr uint32_t record_bytes = kIndexedRecordWords * sizeof(uint32_t);
    const uint32_t tile_rows = IndexedPushTileRows(forward, quantized, local);
    const uint32_t probability_bytes = tile_rows * sizeof(uint32_t);
    ValidateIndexedPushBounds(launch, base, layout_bytes, record_limit, source_row + count, target_row + count,
        record_bytes, row_bytes, scale_bytes, output_slot, source_slot, slots, worker,
        probability_bytes, local, replay, quantized);
    WaveDestination destination{};
    if (tiled) {
      const auto layout = reinterpret_cast<const __gm__ WaveDestination *>(inputs[base] + record_limit);
      const auto expert = layout + task.task_index / route.fragments;
      destination = {expert->row_begin, expert->tile_begin};
    }
    auto scratch = inputs[base + 1] + (worker / 2) * probability_bytes;
    const auto input = inputs[source_slot];
    const auto input_scale = quantized ? inputs[slots.source] : nullptr;
    const uint32_t scale_tile_bytes = kDispatchTileRows * scale_bytes;
    const uint32_t probability_scratch_bytes = launch->cube_count * probability_bytes;
    // Keep scratch strides independent of the last chunk and the transfer split.
    const bool compact = MulticoreRuntime::GetShmemTaskPartition(task) ==
                         MulticoreRuntime::ShmemTaskPartition::RUNTIME_ROWS;
    const uint32_t chunk = compact && task.task_split_value < tile_rows ? task.task_split_value : tile_rows;
    for (uint32_t offset = 0; offset < count; offset += chunk) {
      const uint32_t rows = count - offset < chunk ? count - offset : chunk;
      const uint64_t destination_row = target_row + offset;
      ExecuteIndexedPushTile(task, inputs, launch, credit, destination, source_row + offset,
          destination_row, rows, base, output_slot, slots.received, input, input_scale, scratch, row_bytes,
          scale_bytes, worker, probability_scratch_bytes, scale_tile_bytes, route.peer,
          local, replay, quantized, dual_qp, tiled);
    }
  }
  // Token Wave derives main Dispatch's expert readiness from completed Tiles.
  if (credit.counters != nullptr && !replay) return slice.count > 0;
  const uint32_t credits = empty + (slice.count > 0);
  if (credits != 0) {
    plane::signal(reinterpret_cast<__gm__ int32_t *>(events) + task.trigger_event,
                  credits, plane::SignalOp::Add, route.peer);
  }
  return slice.count > 0;
}

__aicore__ inline void SaveIndexedForwardRoute(AscendC::LocalTensor<uint32_t> records,
    AscendC::LocalTensor<uint32_t> probabilities, AscendC::TBuf<AscendC::TPosition::VECCALC> &token_buffer,
    GM_ADDR *inputs, GM_ADDR probability_plane,
    bool save_route, uint32_t base, uint64_t target_row, uint32_t offset, uint32_t rows) {
  using AscendC::DataCopyExtParams;
  using AscendC::DataCopyPad;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::LocalTensor;
  using AscendC::SetFlag;
  using AscendC::WaitFlag;
  GlobalTensor<uint32_t> received_probabilities;
  for (uint32_t row = 0; row < rows; ++row) {
    probabilities.SetValue(row, records.GetValue(kIndexedRecordWords * row + 1));
  }
  received_probabilities.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(probability_plane) + offset);
  GlobalTensor<uint32_t> saved_tokens, saved_probabilities;
  LocalTensor<uint32_t> token_ids;
  if (save_route) {
    token_ids = token_buffer.Get<uint32_t>();
    for (uint32_t row = 0; row < rows; ++row) token_ids.SetValue(row, records.GetValue(kIndexedRecordWords * row));
    saved_tokens.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[base + 3]) + target_row + offset);
    saved_probabilities.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[base + 4]) + target_row + offset);
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  const DataCopyExtParams write{1, rows * static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0};
  DataCopyPad(received_probabilities, probabilities, write);
  if (save_route) {
    DataCopyPad(saved_tokens, token_ids, write);
    DataCopyPad(saved_probabilities, probabilities, write);
  }
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__aicore__ inline void ValidateIndexedPullBounds(const MulticoreRuntime::TaskDesc &task,
    const __gm__ MxLaunchDescriptor *launch, uint64_t source_end, uint64_t target_end, uint64_t directory_bytes,
    uint32_t total_routes, uint32_t base, uint32_t row_bytes, uint32_t scale_bytes,
    uint32_t source_scale_slot, uint32_t packed_scale_slot, uint32_t ep, bool quantized, bool scale_tail) {
  if (source_end > total_routes ||
      static_cast<uint64_t>(launch->local_tokens) * row_bytes > launch->buffer_bytes[task.inputs[1].input_position] ||
      target_end * row_bytes > launch->buffer_bytes[task.outputs[0].input_position] ||
      directory_bytes + 3 * ep * sizeof(uint32_t) > launch->buffer_bytes[base + 1])
    AscendC::Trap();
  if (quantized && (target_end * scale_bytes > launch->buffer_bytes[MX_FORWARD_RECEIVED_SCALE] ||
                    static_cast<uint64_t>(launch->local_tokens) * scale_bytes >
                        launch->buffer_bytes[source_scale_slot])) AscendC::Trap();
  if (scale_tail && source_end * scale_bytes > launch->buffer_bytes[packed_scale_slot]) AscendC::Trap();
  const uint64_t end_bytes = target_end * sizeof(uint32_t);
  if (launch->buffer_bytes[base + 3] != 0 &&
       (end_bytes > launch->buffer_bytes[base + 3] || end_bytes > launch->buffer_bytes[base + 4]))
    AscendC::Trap();
}

__aicore__ inline __attribute__((noinline)) void RunIndexedDispatch(
    const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs, const MulticoreMoE::TransferSlice &slice,
    const __gm__ MxLaunchDescriptor *launch, uint32_t worker, bool &prefetched, const DispatchIndexTrace &trace) {
  using AscendC::DataCopyExtParams;
  using AscendC::DataCopyPad;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::LocalTensor;
  using AscendC::SetFlag;
  using AscendC::TBuf;
  using AscendC::TPipe;
  using AscendC::TPosition;
  using AscendC::Trap;
  using AscendC::WaitFlag;
  const uint32_t ep = launch->ep;
  if (slice.count == 0) return;
  CheckIndexedSlice(slice);
  const uint32_t total_rows = slice.count / slice.hidden;
  const bool quantized = launch->version == MX_INDEXED_MXFP8_DISPATCH_VERSION;
  const uint32_t row_bytes = slice.hidden * (quantized ? 1 : sizeof(bfloat16_t));
  const uint32_t scale_bytes = slice.hidden / 32;
  const uint32_t operands = MxOperatorOperandCount(launch->buffer_count, launch->wave_buffer);
  const uint32_t source_scale_slot = operands - 1;
  const uint32_t scale_tail = PackedPullScaleOperands(launch);
  const uint32_t packed_scale_slot = PackedPullScaleSlot(launch);
  const uint32_t base = operands - MX_INDEXED_DISPATCH_OPERANDS -
                        (quantized ? MX_QUANT_X_ROW_OPERANDS + scale_tail : 0);
  const uint32_t total_routes = launch->buffer_bytes[base] / sizeof(int32_t);
  const uint64_t source_row = (slice.source + slice.first) / slice.hidden;
  const uint64_t target_row = (slice.destination + slice.first) / slice.hidden;
  constexpr uint32_t kRecordBytes = kIndexedRecordWords * sizeof(uint32_t);
  const uint64_t sort_bytes = IndexedSortWords(total_routes) * sizeof(uint32_t);
  const uint64_t directory_bytes = sort_bytes + IndexedAlignedRoutes(total_routes) * kRecordBytes;
  ValidateIndexedPullBounds(task, launch, source_row + total_rows, target_row + total_rows, directory_bytes,
                            total_routes, base, row_bytes, scale_bytes, source_scale_slot, packed_scale_slot,
                            ep, quantized, scale_tail != 0);
  auto record_base = inputs[base + 1] + sort_bytes;
  const bool local = slice.peer == plane::my_pe();
  const bool dual_qp = MulticoreRuntime::UsesDualQp(task);
  const auto fetch = RowTransfer::Records(record_base, inputs[base + 1] + directory_bytes, inputs[base + 2],
      launch->buffer_bytes[base + 2], launch, source_row, target_row, total_rows, total_routes, slice.peer,
      local, worker, prefetched, trace);
  const bool save_route = launch->buffer_bytes[base + 3] != 0;
  const auto probability_plane = IndexedReceivedProbabilities(task, inputs, launch, target_row, total_rows);
  const auto output_base = inputs[task.outputs[0].input_position] + target_row * row_bytes;
  const auto input = inputs[task.inputs[1].input_position];
  for (uint32_t offset = 0; offset < total_rows; offset += kDispatchTileRows) {
    const uint32_t remaining = total_rows - offset;
    const uint32_t rows = remaining < kDispatchTileRows ? remaining : kDispatchTileRows;
    TPipe pipe;
    TBuf<TPosition::VECCALC> record_buffer, probability_buffer, token_buffer;
    pipe.InitBuffer(record_buffer, kDispatchTileRows * kIndexedRecordWords * sizeof(uint32_t));
    pipe.InitBuffer(probability_buffer, kDispatchTileRows * sizeof(uint32_t));
    if (save_route) pipe.InitBuffer(token_buffer, kDispatchTileRows * sizeof(uint32_t));
    auto records = record_buffer.Get<uint32_t>();
    auto probabilities = probability_buffer.Get<uint32_t>();
    GlobalTensor<uint32_t> fetched;
    fetched.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(fetch + offset * kRecordBytes));
    DataCopyPad(records, fetched, {1, rows * kIndexedRecordWords * static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0},
                {false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    auto output = output_base + static_cast<uint64_t>(offset) * row_bytes;
    auto output_scale = quantized ? inputs[MX_FORWARD_RECEIVED_SCALE] + (target_row + offset) * scale_bytes : nullptr;
    const auto input_scale = quantized ? inputs[source_scale_slot] : nullptr;
    const auto packed = quantized && !local ? inputs[packed_scale_slot] + (source_row + offset) * scale_bytes : nullptr;
    RowTransfer::Pull<kIndexedRecordWords>(output, input, output_scale, input_scale, packed, records, rows,
        row_bytes, scale_bytes, slice.hidden, slice.peer, local, quantized, dual_qp, pipe);

    SaveIndexedForwardRoute(records, probabilities, token_buffer, inputs, probability_plane,
                            save_route, base, target_row, offset, rows);
  }
}

__aicore__ inline bool ValidateIndexedBackwardBounds(const __gm__ MxLaunchDescriptor *launch, uint64_t source_end,
    uint64_t target_end, uint32_t output_slot, uint32_t index_slot, uint32_t source_slot,
    uint32_t row_bytes, uint32_t scale_bytes, IndexedScales slots, bool quantized, bool replay) {
  const uint64_t source_bytes = static_cast<uint64_t>(launch->local_tokens) * row_bytes;
  if (target_end * sizeof(uint32_t) > launch->buffer_bytes[index_slot] ||
      target_end * row_bytes > launch->buffer_bytes[output_slot] ||
      (!(replay && quantized) && source_bytes > launch->buffer_bytes[source_slot]) ||
      (quantized && !slots.Valid(launch, source_slot, target_end))) {
    AscendC::Trap();
    return false;
  }
  if (quantized && launch->ep > 1 && source_end * scale_bytes > launch->buffer_bytes[slots.packed])
    AscendC::Trap();
  return true;
}

__aicore__ inline __attribute__((noinline)) void RunIndexedBackwardGet(
    const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs, const MulticoreMoE::TransferSlice &slice,
    const __gm__ MxLaunchDescriptor *launch, bool input_replay) {
  using AscendC::DataCopyExtParams;
  using AscendC::DataCopyPad;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::SetFlag;
  using AscendC::TBuf;
  using AscendC::TPipe;
  using AscendC::TPosition;
  using AscendC::Trap;
  using AscendC::WaitFlag;
  if (slice.count == 0) return;
  CheckIndexedSlice(slice);
  const uint32_t total_rows = slice.count / slice.hidden;
  const uint32_t operands = MxOperatorOperandCount(launch->buffer_count, launch->wave_buffer);
  const auto slots = DispatchScales(launch, operands, input_replay);
  const bool quantized = slots.received != 0;
  const uint32_t row_bytes = slice.hidden * (quantized ? 1 : sizeof(bfloat16_t));
  const uint32_t scale_bytes = slice.hidden / 32;
  const uint64_t source_row = (slice.source + slice.first) / slice.hidden;
  const uint64_t target_row = (slice.destination + slice.first) / slice.hidden;
  const uint32_t scale_tail = PackedPullScaleOperands(launch);
  // The last two routing operands are always the saved token IDs and probabilities.
  const uint32_t tail = BackwardIndexedOperands(launch->version, launch->replay_slot != 0);
  const uint32_t index_slot = operands - tail - scale_tail + (launch->replay_slot == 0);
  const uint32_t source_slot = input_replay && !quantized ? index_slot - 1 : task.inputs[1].input_position;
  if (!ValidateIndexedBackwardBounds(launch, source_row + total_rows, target_row + total_rows,
      task.outputs[0].input_position, index_slot, source_slot, row_bytes, scale_bytes, slots,
      quantized, input_replay)) {
    return;
  }
  const uint32_t probability_slot = index_slot + 1;
  GM_ADDR received_base = nullptr;
  if (!input_replay) {
    if ((target_row + total_rows) * sizeof(uint32_t) > launch->buffer_bytes[probability_slot]) AscendC::Trap();
    received_base = IndexedReceivedProbabilities(task, inputs, launch, target_row, total_rows);
  }
  const auto input = inputs[source_slot];
  const auto output_base = inputs[task.outputs[0].input_position] + target_row * row_bytes;
  const bool local = slice.peer == plane::my_pe();
  const bool dual_qp = MulticoreRuntime::UsesDualQp(task);
  for (uint32_t offset = 0; offset < total_rows; offset += kDispatchTileRows) {
    const uint32_t remaining = total_rows - offset;
    const uint32_t rows = remaining < kDispatchTileRows ? remaining : kDispatchTileRows;
    TPipe pipe;
    TBuf<TPosition::VECCALC> index_buffer;
    pipe.InitBuffer(index_buffer, kDispatchTileRows * sizeof(uint32_t));
    auto route_words = index_buffer.Get<uint32_t>();
    GlobalTensor<uint32_t> saved_tokens;
    saved_tokens.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[index_slot]) + target_row + offset);
    const DataCopyExtParams copy{1, rows * static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0};
    DataCopyPad(route_words, saved_tokens, copy, {false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    auto output = output_base + static_cast<uint64_t>(offset) * row_bytes;
    auto output_scale = quantized ? inputs[slots.received] + (target_row + offset) * scale_bytes : nullptr;
    const auto input_scale = quantized ? inputs[slots.source] : nullptr;
    const auto packed = quantized && !local ? inputs[slots.packed] + (source_row + offset) * scale_bytes : nullptr;
    RowTransfer::Pull<1>(output, input, output_scale, input_scale, packed, route_words, rows,
        row_bytes, scale_bytes, slice.hidden, slice.peer, local, quantized, dual_qp, pipe);

    if (!input_replay) {
      // dY and its probabilities publish the same Dispatch completion credit.
      GlobalTensor<uint32_t> saved, received;
      saved.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[probability_slot]) + target_row + offset);
      received.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(received_base) + offset);
      DataCopyPad(route_words, saved, copy, {false, 0, 0, 0});
      SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
      DataCopyPad(received, route_words, copy);
      SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
  }
}
}  // namespace MulticoreMx
