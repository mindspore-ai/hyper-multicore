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
#include "common/mega_moe/indexed_local_push.h"
#include "common/mega_moe/contracts/mx_token_wave.h"
#include "data_plane/dual_qp_rma.h"
#include "data_plane/udma_gather.h"
#include "runtime/cycle_trace_recorder.h"
#include "simt_api/asc_simt.h"

namespace MulticoreMx {
namespace plane = hyper_multicore::shmem::data_plane;

struct DispatchIndexTrace {
  MulticoreRuntime::CycleTraceRecorder *recorder;
  uint32_t task_id;
  uint32_t stage_task_index;
  uint32_t owner_id;
};

__aicore__ inline void CheckIndexedSlice(const MulticoreMoE::TransferSlice &slice) {
  if (slice.source < 0 || slice.destination < 0 ||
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

__aicore__ inline void PrefetchDispatchRecords(
    GM_ADDR staging, GM_ADDR records, const __gm__ uint32_t *directory, uint32_t routes,
    uint64_t staging_bytes, int32_t rank, uint32_t ep, uint32_t lane, uint32_t lanes,
    const DispatchIndexTrace &trace) {
  constexpr uint32_t kIndexPrefetch = 0x1000c;
  constexpr uint32_t kRecordBytes = kIndexedRecordWords * sizeof(uint32_t);
  using MulticoreRuntime::CycleTraceRecorder;
  const uint64_t start = trace.recorder ? CycleTraceRecorder::Stamp() : 0;
  plane::UdmaByteRequest batch[2];
  uint32_t pending = 0;
  // Match the fixed transport owners. A lane can cover several remote peers.
  for (uint32_t relative = lane ? lane : lanes; relative < ep; relative += lanes) {
    const int32_t peer = (rank + relative) % ep;
    const uint32_t begin = directory[2 * peer];
    const uint32_t count = directory[2 * peer + 1];
    if (!count) continue;
    const uint32_t offset = directory[2 * ep + peer];
    if (static_cast<uint64_t>(begin) + count > routes ||
        (static_cast<uint64_t>(offset) + count) * kRecordBytes > staging_bytes) AscendC::Trap();
    batch[pending++] = {staging + static_cast<uint64_t>(offset) * kRecordBytes,
                        records + static_cast<uint64_t>(begin) * kRecordBytes,
                        static_cast<uint64_t>(count) * kRecordBytes, peer};
    if (pending == 2) {
      plane::get_peer_pair_complete(batch);
      pending = 0;
    }
  }
  if (pending) {
    const auto &request = batch[0];
    plane::get_udma<uint8_t>(request.destination, request.source, request.bytes, request.peer, 0);
  }
  if (trace.recorder) {
    // The GET has already completed and the enclosing Dispatch record flushes this entry.
    trace.recorder->RecordSparse(kIndexPrefetch, trace.task_id, trace.stage_task_index, trace.owner_id,
                                 start, CycleTraceRecorder::Stamp());
  }
}

template <typename T>
__aicore__ inline uint32_t LocalIndexedColumns(uint32_t width) {
  constexpr uint32_t kLocalColumns = 65536 / sizeof(T);
  return width < kLocalColumns ? width : kLocalColumns;
}

template <typename T>
__aicore__ inline uint32_t AlignedIndexedColumns(uint32_t columns) {
  constexpr uint32_t kElementsPerBlock = 32 / sizeof(T);
  return (columns + kElementsPerBlock - 1) / kElementsPerBlock * kElementsPerBlock;
}

template <uint32_t RecordWords, typename T>
__aicore__ inline void CopyLocalIndexedRows(GM_ADDR output, GM_ADDR input, AscendC::LocalTensor<uint32_t> records,
                                           uint32_t rows, uint32_t hidden, AscendC::LocalTensor<T> buf) {
  using AscendC::DataCopy;
  using AscendC::DataCopyExtParams;
  using AscendC::DataCopyPad;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::PipeBarrier;
  using AscendC::SetFlag;
  using AscendC::TEventID;
  using AscendC::WaitFlag;
  const uint32_t columns = LocalIndexedColumns<T>(hidden);
  const uint32_t aligned_columns = AlignedIndexedColumns<T>(columns);
  GlobalTensor<T> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output));
  for (uint32_t column = 0; column < hidden; column += columns) {
    const uint32_t width = hidden - column < columns ? hidden - column : columns;
    const DataCopyExtParams copy{1, width * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (uint32_t row = 0; row < rows; ++row) {
      auto event = static_cast<TEventID>(row % 2);
      WaitFlag<HardEvent::MTE3_MTE2>(event);
      const uint64_t source_row = records.GetValue(RecordWords * row);
      if constexpr (sizeof(T) == 1) {
        DataCopyPad(buf[(row % 2) * aligned_columns], src[source_row * hidden + column], copy,
                    {false, 0, 0, 0});
      } else {
        DataCopy(buf[(row % 2) * aligned_columns], src[source_row * hidden + column], width);
      }
      SetFlag<HardEvent::MTE2_MTE3>(event);
      if (row) {
        auto previous = static_cast<TEventID>((row - 1) % 2);
        WaitFlag<HardEvent::MTE2_MTE3>(previous);
        auto previous_dst = dst[static_cast<uint64_t>(row - 1) * hidden + column];
        const auto previous_buf = buf[((row - 1) % 2) * aligned_columns];
        if constexpr (sizeof(T) == 1) DataCopyPad(previous_dst, previous_buf, copy);
        else DataCopy(previous_dst, previous_buf, width);
        SetFlag<HardEvent::MTE3_MTE2>(previous);
      }
    }
    const uint32_t tail = rows - 1;
    auto event = static_cast<TEventID>(tail % 2);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
    if constexpr (sizeof(T) == 1)
      DataCopyPad(dst[static_cast<uint64_t>(tail) * hidden + column], buf[(tail % 2) * aligned_columns], copy);
    else
      DataCopy(dst[static_cast<uint64_t>(tail) * hidden + column], buf[(tail % 2) * aligned_columns], width);
    SetFlag<HardEvent::MTE3_MTE2>(event);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
  }
  PipeBarrier<PIPE_ALL>();
}

template <uint32_t RecordWords>
__aicore__ inline void ReadLocalIndexedRows(GM_ADDR output, GM_ADDR input, AscendC::LocalTensor<uint32_t> records,
                                            uint32_t rows, uint32_t hidden, AscendC::TPipe &pipe) {
  using AscendC::TBuf;
  using AscendC::TPosition;
  TBuf<TPosition::VECCALC> staging;
  const uint32_t columns = LocalIndexedColumns<bfloat16_t>(hidden);
  pipe.InitBuffer(staging, 2 * AlignedIndexedColumns<bfloat16_t>(columns) * sizeof(bfloat16_t));
  CopyLocalIndexedRows<RecordWords>(output, input, records, rows, hidden, staging.Get<bfloat16_t>());
}

template <uint32_t RecordWords>
struct IndexedRows {
  GM_ADDR output;
  GM_ADDR input;
  AscendC::LocalTensor<uint32_t> records;
  uint32_t row_bytes;

  __aicore__ inline plane::UdmaSpan operator()(uint32_t row, uint32_t limit) const {
    const uint32_t token = records.GetValue(RecordWords * row);
    uint32_t next = row + 1;
    while (next < limit && records.GetValue(RecordWords * next) == token + next - row) ++next;
    return {output + static_cast<uint64_t>(row) * row_bytes,
            input + static_cast<uint64_t>(token) * row_bytes, (next - row) * row_bytes, next};
  }
};

template <uint32_t RecordWords>
__aicore__ inline void GetIndexedMxRows(const IndexedRows<RecordWords> &data, GM_ADDR output_scale,
                                       GM_ADDR packed_scale, uint32_t scale_bytes, uint32_t rows,
                                       int32_t peer, bool dual_qp, AscendC::TPipe &pipe) {
  const plane::UdmaSpan scales{output_scale, packed_scale, rows * scale_bytes, rows};
  plane::gather_udma_complete(rows, data.row_bytes, peer, dual_qp, pipe, data, &scales);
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

__simt_vf__ __launch_bounds__(128) inline void PackIndexedScales(
    __gm__ uint16_t *packed, const __gm__ uint16_t *scale, const __ubuf__ uint32_t *records,
    uint32_t rows, uint32_t words) {
  for (uint32_t row = threadIdx.x / 32; row < rows; row += 4) {
    const uint32_t token = records[row * kIndexedRecordWords];
    for (uint32_t word = threadIdx.x % 32; word < words; word += 32)
      packed[row * words + word] = scale[static_cast<uint64_t>(token) * words + word];
  }
  asc_threadfence();
}

__simt_vf__ __launch_bounds__(128) inline void PackIndexedScalesAndProbs(
    __gm__ uint16_t *packed, const __gm__ uint16_t *scale, __gm__ uint32_t *probs_out,
    const __ubuf__ uint32_t *records, uint32_t rows, uint32_t words) {
  for (uint32_t row = threadIdx.x / 32; row < rows; row += 4) {
    const uint32_t token = records[row * kIndexedRecordWords];
    if (probs_out != nullptr && (threadIdx.x % 32) == 0) {
      probs_out[row] = records[row * kIndexedRecordWords + 1];
    }
    for (uint32_t word = threadIdx.x % 32; word < words; word += 32)
      packed[row * words + word] = scale[static_cast<uint64_t>(token) * words + word];
  }
  asc_threadfence();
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

__aicore__ inline void MoveIndexedPushRows(GM_ADDR data, GM_ADDR input, GM_ADDR scale, GM_ADDR input_scale,
    GM_ADDR packed_storage, AscendC::LocalTensor<uint32_t> records, uint32_t rows, uint32_t row_bytes,
    uint32_t scale_bytes, uint32_t peer, bool local, bool quantized, bool dual_qp,
    AscendC::TPipe &pipe, uint32_t qp_base) {
  using AscendC::HardEvent;
  using AscendC::SetFlag;
  using AscendC::TBuf;
  using AscendC::TPosition;
  using AscendC::WaitFlag;
  if (local) {
    TBuf<TPosition::VECCALC> stage;
    pipe.InitBuffer(stage, 2 * AlignedIndexedColumns<uint8_t>(LocalIndexedColumns<uint8_t>(row_bytes)));
    auto buf = stage.Get<uint8_t>();
    CopyLocalIndexedRows<kIndexedRecordWords>(data, input, records, rows, row_bytes, buf);
    if (quantized) CopyLocalIndexedRows<kIndexedRecordWords>(scale, input_scale, records, rows, scale_bytes, buf);
  } else if (quantized) {
    auto packed = packed_storage;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    asc_vf_call<PackIndexedScales>(dim3(128), reinterpret_cast<__gm__ uint16_t *>(packed),
        reinterpret_cast<__gm__ const uint16_t *>(input_scale),
        reinterpret_cast<__ubuf__ const uint32_t *>(records.GetPhyAddr()), rows, scale_bytes / 2U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const plane::UdmaSpan scales{scale, packed, rows * scale_bytes, rows};
    plane::gather_udma_complete<false>(rows, row_bytes, peer, dual_qp, pipe,
        IndexedRows<kIndexedRecordWords>{data, input, records, row_bytes}, &scales, nullptr, qp_base);
  } else {
    const IndexedRows<kIndexedRecordWords> span{data, input, records, row_bytes};
    plane::put_indexed_rows_complete(rows, peer, dual_qp, pipe, span, qp_base);
  }
}

__aicore__ inline void ExecuteIndexedPushTile(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
    const __gm__ MxLaunchDescriptor *launch, const WavePushCredit &credit, const WaveDestination &destination,
    uint64_t source_row, uint64_t destination_row, uint32_t rows, uint32_t base,
    uint32_t output_slot, uint32_t scale_slot,
    GM_ADDR input, GM_ADDR input_scale, GM_ADDR scratch, uint32_t row_bytes, uint32_t scale_bytes,
    uint32_t worker, uint32_t probability_scratch_bytes, uint32_t scale_tile_bytes,
    uint32_t peer, bool local, bool replay, bool quantized, bool dual_qp, bool tiled,
    bool batch_local, uint32_t qp_base) {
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
  if (batch_local) {
    GatherLocalMx(data, input, scale, input_scale, records, rows, row_bytes, pipe);
    AscendC::PipeBarrier<PIPE_ALL>();
  } else {
    MoveIndexedPushRows(data, input, scale, input_scale, packed_storage, records, rows, row_bytes,
                        scale_bytes, peer, local, quantized, dual_qp, pipe, qp_base);
  }
  if (!replay) {
    auto probs = IndexedReceivedProbabilities(task, inputs, launch, destination_row, rows);
    WriteIndexedProbabilities(local ? probs : scratch, records, rows, pipe);
    if (!local) remote_probs = probs;
  }
  pipe.Destroy();
  if (remote_probs != nullptr) {
    plane::put_udma<uint8_t>(remote_probs, scratch, rows * sizeof(uint32_t), peer, qp_base);
  }
  // A Tile can advance as soon as its part of this transfer is visible.
  if (tiled) CreditIndexedPushRows(credit, destination, destination_row, rows, peer);
}

__aicore__ inline uint32_t IndexedPushTileRows(bool forward, bool quantized, bool local) {
  // Remote BF16 forward uses a larger window without scale scratch.
  return forward && !quantized && !local ? 512 : kDispatchTileRows;
}

__aicore__ inline uint32_t IndexedQpBase(const MulticoreMoE::TransferRoute &route,
                                        const __gm__ MxLaunchDescriptor *launch, WavePushCredit credit,
                                        uint32_t worker, bool forward, bool local, bool dual_qp) {
  // EP == Cube count: odd worker 2*d+1 owns peer (my_pe+d) mod EP.
  // The opposite worker uses QPs 6/7, after token QPs 0/1 and replica QPs 2..5.
  uint32_t qp_base = 0;
  if (!forward && !local && credit.counters == nullptr && route.ep > 1 && route.ep % 2 == 0 &&
      route.ep == launch->cube_count && dual_qp && (worker & 1U) && plane::udma_qp_count() == 8) {
    const uint32_t distance = (route.peer + launch->cube_count - plane::my_pe()) % launch->cube_count;
    if (worker / 2 == (distance + route.ep / 2) % route.ep) {
      qp_base = 6;
    }
  }
  return qp_base;
}

__aicore__ inline bool BatchLocalRows(const __gm__ MxLaunchDescriptor *launch, bool forward, bool local,
                                     bool quantized, uint32_t row_bytes) {
  const uint32_t mode = forward ? MX_BATCH_LOCAL_FORWARD : MX_BATCH_LOCAL_BACKWARD;
  return local && (launch->route_mask & mode) && quantized && row_bytes == launch->hidden
      && launch->replica_operands > 0 && LocalMxBatchSize(row_bytes) && !launch->wave_buffer;
}

__aicore__ inline void CompleteIndexedBatch(int32_t peer, uint32_t qp_base, bool used_qp1) {
  aclshmemx_udma_qp_quiet(peer, qp_base);
  if (used_qp1) aclshmemx_udma_qp_quiet(peer, qp_base + 1);
}

// The two staging banks are disjoint. Retire the previous post before publishing another one,
// and retire the last post before destroying the pipe or releasing the consumer credit.
__aicore__ inline void DispatchRemoteQuantized(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
    const __gm__ MxLaunchDescriptor *launch, uint32_t worker, int32_t peer, uint32_t qp_base, bool dual_qp, bool replay,
    uint64_t source_row, uint64_t target_row, uint32_t count, uint32_t base, uint32_t output_slot, uint32_t scale_slot,
    GM_ADDR input, GM_ADDR input_scale, uint32_t row_bytes, uint32_t scale_bytes) {
  using AscendC::DataCopyPad;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::SetFlag;
  using AscendC::TBuf;
  using AscendC::TPipe;
  using AscendC::TPosition;
  using AscendC::WaitFlag;
  constexpr uint32_t record_bytes = kIndexedRecordWords * sizeof(uint32_t);
  constexpr uint32_t tile_rows = kDispatchTileRows;
  constexpr uint32_t probability_bytes = tile_rows * sizeof(uint32_t);
  const uint32_t scale_tile_bytes = kDispatchTileRows * scale_bytes;
  const uint32_t probability_scratch_bytes = launch->cube_count * probability_bytes;
  constexpr uint32_t kWqeBytes = 64;
  const uint64_t bank_bytes = static_cast<uint64_t>(probability_scratch_bytes) +
      static_cast<uint64_t>(launch->cube_count) * scale_tile_bytes;
  const bool double_bank = launch->buffer_bytes[base + 1] >= 2ULL * bank_bytes;
  TPipe pipe;
  TBuf<TPosition::VECCALC> index_buffer, wqe_buffer;
  pipe.InitBuffer(index_buffer, (kDispatchTileRows + 3) / 4 * 4 * record_bytes);
  pipe.InitBuffer(wqe_buffer, (kDispatchTileRows + 8) * kWqeBytes);
  auto records = index_buffer.Get<uint32_t>();
  auto wqe_scratch = reinterpret_cast<__ubuf__ uint8_t *>(wqe_buffer.Get<uint8_t>().GetPhyAddr());
  bool in_flight = false;
  bool used_qp1 = false;
  uint32_t bank = 0;
  for (uint32_t offset = 0; offset < count; offset += tile_rows) {
    const uint32_t rows = count - offset < tile_rows ? count - offset : tile_rows;
    const uint64_t destination_row = target_row + offset;
    if (offset > 0) {
      SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
      WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    }
    GlobalTensor<uint32_t> index;
    index.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[base] + (source_row + offset) * record_bytes));
    DataCopyPad(records, index, {1, rows * record_bytes, 0, 0, 0}, {false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    GM_ADDR bank_base = inputs[base + 1] + bank * bank_bytes;
    GM_ADDR prob_buf = !replay ? bank_base + (worker / 2) * probability_bytes : nullptr;
    GM_ADDR scale_buf = bank_base + probability_scratch_bytes + (worker / 2) * scale_tile_bytes;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    asc_vf_call<PackIndexedScalesAndProbs>(dim3(128), reinterpret_cast<__gm__ uint16_t *>(scale_buf),
        reinterpret_cast<__gm__ const uint16_t *>(input_scale),
        reinterpret_cast<__gm__ uint32_t *>(prob_buf),
        reinterpret_cast<__ubuf__ const uint32_t *>(records.GetPhyAddr()), rows, scale_bytes / 2U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (in_flight) {
      CompleteIndexedBatch(peer, qp_base, used_qp1);
      in_flight = false;
      used_qp1 = false;
    }
    auto data_dst = inputs[output_slot] + destination_row * row_bytes;
    auto scale_dst = inputs[scale_slot] + destination_row * scale_bytes;
    const plane::UdmaSpan scales_span{scale_dst, scale_buf, rows * scale_bytes, rows};
    plane::UdmaSpan probs_span{};
    if (!replay) {
      auto remote_probs = IndexedReceivedProbabilities(task, inputs, launch, destination_row, rows);
      probs_span = {remote_probs, prob_buf, rows * static_cast<uint32_t>(sizeof(uint32_t)), rows};
    }
    used_qp1 = plane::gather_udma_post<false>(rows, row_bytes, peer, dual_qp, wqe_scratch,
        IndexedRows<kIndexedRecordWords>{data_dst, input, records, row_bytes},
        &scales_span, !replay ? &probs_span : nullptr, qp_base);
    in_flight = true;
    if (double_bank) {
      bank ^= 1U;
    } else {
      CompleteIndexedBatch(peer, qp_base, used_qp1);
      in_flight = false;
      used_qp1 = false;
    }
  }
  if (in_flight) {
    CompleteIndexedBatch(peer, qp_base, used_qp1);
  }
  pipe.Destroy();
}

__aicore__ inline void DispatchIndexedSlice(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
    const __gm__ MxLaunchDescriptor *launch, uint32_t worker, WavePushCredit credit,
    const MulticoreMoE::TransferRoute &route, const MulticoreMoE::TransferSlice &slice, bool forward, bool replay) {
  using MulticoreRuntime::UsesDualQp;
  CheckIndexedSlice(slice);
  const bool local = route.peer == plane::my_pe();
  const bool dual_qp = UsesDualQp(task);
  const uint32_t qp_base = IndexedQpBase(route, launch, credit, worker, forward, local, dual_qp);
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
  if (!local && quantized && !tiled) {
    DispatchRemoteQuantized(task, inputs, launch, worker, route.peer, qp_base, dual_qp, replay, source_row, target_row,
                            count, base, output_slot, slots.received, input, input_scale, row_bytes, scale_bytes);
    return;
  }
  const bool batch_local = BatchLocalRows(launch, forward, local, quantized, row_bytes);
  for (uint32_t offset = 0; offset < count; offset += tile_rows) {
    const uint32_t rows = count - offset < tile_rows ? count - offset : tile_rows;
    const uint64_t destination_row = target_row + offset;
    ExecuteIndexedPushTile(task, inputs, launch, credit, destination, source_row + offset,
        destination_row, rows, base, output_slot, slots.received, input, input_scale, scratch, row_bytes,
        scale_bytes, worker, probability_scratch_bytes, scale_tile_bytes, route.peer,
        local, replay, quantized, dual_qp, tiled, batch_local, qp_base);
  }
}

__aicore__ static __attribute__((noinline)) bool RunIndexedPush(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                      GM_ADDR descriptor, GM_ADDR events,
                                      const __gm__ MxLaunchDescriptor *launch, uint32_t worker,
                                      WavePushCredit credit = {}) {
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
    DispatchIndexedSlice(task, inputs, launch, worker, credit, route, slice, forward, replay);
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

template<uint32_t RecordWords>
__aicore__ inline void MoveIndexedPullRows(GM_ADDR output, GM_ADDR input, GM_ADDR output_scale, GM_ADDR input_scale,
    GM_ADDR packed, AscendC::LocalTensor<uint32_t> records, uint32_t rows, uint32_t row_bytes,
    uint32_t scale_bytes, uint32_t hidden, uint32_t peer, bool local, bool quantized, bool dual_qp,
    AscendC::TPipe &pipe) {
  if (quantized) {
    if (local) {
      AscendC::TBuf<AscendC::TPosition::VECCALC> staging;
      pipe.InitBuffer(staging, 2 * AlignedIndexedColumns<uint8_t>(LocalIndexedColumns<uint8_t>(row_bytes)));
      auto scratch = staging.Get<uint8_t>();
      CopyLocalIndexedRows<RecordWords>(output, input, records, rows, row_bytes, scratch);
      CopyLocalIndexedRows<RecordWords>(output_scale, input_scale, records, rows, scale_bytes, scratch);
    } else {
      GetIndexedMxRows(IndexedRows<RecordWords>{output, input, records, row_bytes}, output_scale,
                       packed, scale_bytes, rows, peer, dual_qp, pipe);
    }
  } else if (local) {
    ReadLocalIndexedRows<RecordWords>(output, input, records, rows, hidden, pipe);
  } else {
    plane::gather_udma_complete(rows, row_bytes, peer, dual_qp, pipe,
                                IndexedRows<RecordWords>{output, input, records, row_bytes});
  }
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
  const uint32_t lanes = ep < launch->cube_count ? ep : launch->cube_count;
  ValidateIndexedPullBounds(task, launch, source_row + total_rows, target_row + total_rows, directory_bytes,
                            total_routes, base, row_bytes, scale_bytes, source_scale_slot, packed_scale_slot,
                            ep, quantized, scale_tail != 0);
  auto record_base = inputs[base + 1] + sort_bytes;
  const bool local = slice.peer == plane::my_pe();
  const bool dual_qp = MulticoreRuntime::UsesDualQp(task);
  auto fetch = record_base + source_row * kRecordBytes;
  if (!local) {
    const auto directory = reinterpret_cast<__gm__ const uint32_t *>(inputs[base + 1] + directory_bytes);
    if (!prefetched) {
      PrefetchDispatchRecords(inputs[base + 2], record_base, directory, total_routes,
                              launch->buffer_bytes[base + 2], launch->rank, ep, worker / 2, lanes, trace);
      prefetched = true;
    }
    const uint32_t begin = directory[2 * slice.peer];
    const uint32_t count = directory[2 * slice.peer + 1];
    if (source_row < begin || source_row + total_rows > static_cast<uint64_t>(begin) + count) AscendC::Trap();
    fetch = inputs[base + 2] + (directory[2 * ep + slice.peer] + source_row - begin) * kRecordBytes;
  }
  const bool save_route = launch->buffer_bytes[base + 3] != 0;
  const uint64_t end_bytes = (target_row + total_rows) * sizeof(uint32_t);
  if (save_route && (end_bytes > launch->buffer_bytes[base + 3] || end_bytes > launch->buffer_bytes[base + 4]))
    AscendC::Trap();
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
    MoveIndexedPullRows<kIndexedRecordWords>(output, input, output_scale, input_scale, packed, records, rows,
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
  const uint32_t base = operands - BackwardIndexedOperands(launch->version) - scale_tail;
  const uint32_t source_slot = input_replay && !quantized ? base : task.inputs[1].input_position;
  const uint32_t index_slot = base + 1;
  if (!ValidateIndexedBackwardBounds(launch, source_row + total_rows, target_row + total_rows,
      task.outputs[0].input_position, index_slot, source_slot, row_bytes, scale_bytes, slots,
      quantized, input_replay)) {
    return;
  }
  const uint32_t probability_slot = base + 2;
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
    MoveIndexedPullRows<1>(output, input, output_scale, input_scale, packed, route_words, rows,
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
