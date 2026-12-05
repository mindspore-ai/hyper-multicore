// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#pragma once

#include "common/mega_moe/indexed_route_record.h"
#include "data_plane/udma_gather.h"
#include "runtime/cycle_trace_recorder.h"

namespace MulticoreMx {
namespace plane = hyper_multicore::shmem::data_plane;

struct IndexedDispatchState {
  int32_t peer = -1;
  uint32_t source_begin = 0;
  uint32_t source_end = 0;
  GM_ADDR staging = nullptr;
};

struct DispatchIndexTrace {
  MulticoreRuntime::CycleTraceRecorder *recorder;
  uint32_t task_id;
  uint32_t stage_task_index;
  uint32_t owner_id;
};

__aicore__ inline void CheckIndexedSlice(const MulticoreMoE::TransferSlice &slice) {
  if (slice.source < 0 || slice.destination < 0 || slice.count > kDispatchTileRows * slice.hidden ||
      slice.first % slice.hidden || slice.count % slice.hidden ||
      slice.source % slice.hidden || slice.destination % slice.hidden) AscendC::Trap();
}

__aicore__ inline GM_ADDR IndexedReceivedProbabilities(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                                        const __gm__ MxLaunchDescriptor *launch,
                                                        uint64_t first, uint32_t rows) {
  using namespace MulticoreRuntime;
  if (task.num_outputs != 2 || GetMegaMoeTransportPayload(task) != MegaMoeTransportPayload::TOKENS_WITH_PROBABILITIES)
    AscendC::Trap();
  const auto &aux = task.outputs[1];
  const uint64_t stride = aux.dim[1];
  if (first + rows > stride ||
      (ProbabilityLayout::RECEIVED * stride + first + rows) * sizeof(float) > launch->buffer_bytes[aux.input_position])
    AscendC::Trap();
  return ProbabilityPlane(inputs[aux.input_position], stride, ProbabilityLayout::RECEIVED) + first * sizeof(float);
}

__aicore__ inline void FetchDispatchRecords(GM_ADDR dst, GM_ADDR src, uint32_t rows, int32_t peer,
                                            const DispatchIndexTrace &trace) {
  constexpr uint32_t kIndexPrefetch = 0x1000c;
  using MulticoreRuntime::CycleTraceRecorder;
  const uint64_t start = trace.recorder ? CycleTraceRecorder::Stamp() : 0;
  plane::get_udma<uint32_t>(dst, src, rows * kIndexedRecordWords, peer, 0);
  if (trace.recorder) {
    // The GET has already completed and the enclosing Dispatch record flushes this entry.
    trace.recorder->RecordSparse(kIndexPrefetch, trace.task_id, trace.stage_task_index, trace.owner_id,
                                 start, CycleTraceRecorder::Stamp());
  }
}

template <uint32_t RecordWords>
__aicore__ inline void ReadLocalIndexedRows(GM_ADDR output, GM_ADDR input, AscendC::LocalTensor<uint32_t> records,
                                            uint32_t rows, uint32_t hidden, AscendC::TPipe &pipe) {
  using namespace AscendC;
  TBuf<TPosition::VECCALC> staging;
  pipe.InitBuffer(staging, 2 * hidden * sizeof(bfloat16_t));
  auto buf = staging.Get<bfloat16_t>();
  GlobalTensor<bfloat16_t> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
  for (uint32_t row = 0; row < rows; ++row) {
    auto event = static_cast<TEventID>(row % 2);
    WaitFlag<HardEvent::MTE3_MTE2>(event);
    DataCopy(buf[(row % 2) * hidden], src[static_cast<uint64_t>(records.GetValue(RecordWords * row)) * hidden], hidden);
    SetFlag<HardEvent::MTE2_MTE3>(event);
    if (row) {
      auto previous = static_cast<TEventID>((row - 1) % 2);
      WaitFlag<HardEvent::MTE2_MTE3>(previous);
      DataCopy(dst[static_cast<uint64_t>(row - 1) * hidden], buf[((row - 1) % 2) * hidden], hidden);
      SetFlag<HardEvent::MTE3_MTE2>(previous);
    }
  }
  const uint32_t tail = rows - 1;
  auto event = static_cast<TEventID>(tail % 2);
  WaitFlag<HardEvent::MTE2_MTE3>(event);
  DataCopy(dst[static_cast<uint64_t>(tail) * hidden], buf[(tail % 2) * hidden], hidden);
  SetFlag<HardEvent::MTE3_MTE2>(event);
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
  PipeBarrier<PIPE_ALL>();
}

template <uint32_t RecordWords>
struct IndexedRows {
  GM_ADDR output;
  GM_ADDR input;
  AscendC::LocalTensor<uint32_t> records;
  uint32_t row_bytes;

  __aicore__ inline plane::UdmaGetSpan operator()(uint32_t row, uint32_t limit) const {
    const uint32_t token = records.GetValue(RecordWords * row);
    uint32_t next = row + 1;
    while (next < limit && records.GetValue(RecordWords * next) == token + next - row) ++next;
    return {output + static_cast<uint64_t>(row) * row_bytes,
            input + static_cast<uint64_t>(token) * row_bytes, (next - row) * row_bytes, next};
  }
};

__aicore__ inline void RunIndexedDispatch(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                          GM_ADDR descriptor, const __gm__ MxLaunchDescriptor *launch,
                                          uint32_t worker, IndexedDispatchState &state,
                                          const DispatchIndexTrace &trace) {
  using namespace AscendC;
  const auto route = MulticoreMoE::ResolveTransferRoute(task, descriptor);
  const auto slice = MulticoreMoE::ResolveTransfer(task, inputs, route);
  if (slice.count == 0) return;
  CheckIndexedSlice(slice);
  const uint32_t rows = slice.count / slice.hidden;
  const uint32_t row_bytes = slice.hidden * sizeof(bfloat16_t);
  const uint32_t base = launch->buffer_count - MX_INDEXED_DISPATCH_OPERANDS;
  const uint32_t total_routes = launch->buffer_bytes[base] / sizeof(int32_t);
  const uint64_t source_row = (slice.source + slice.first) / slice.hidden;
  const uint64_t target_row = (slice.destination + slice.first) / slice.hidden;
  constexpr uint32_t kRecordBytes = kIndexedRecordWords * sizeof(uint32_t);
  const uint64_t sort_bytes = IndexedSortWords(total_routes) * sizeof(uint32_t);
  const uint64_t directory_bytes = sort_bytes + IndexedAlignedRoutes(total_routes) * kRecordBytes;
  if (source_row + rows > total_routes ||
      static_cast<uint64_t>(launch->local_tokens) * row_bytes > launch->buffer_bytes[task.inputs[1].input_position] ||
      (target_row + rows) * row_bytes > launch->buffer_bytes[task.outputs[0].input_position] ||
      directory_bytes + (2 * route.ep + launch->cube_count) * sizeof(uint32_t) > launch->buffer_bytes[base + 1])
    AscendC::Trap();
  auto record_base = inputs[base + 1] + sort_bytes;
  const bool local = slice.peer == plane::my_pe();
  const bool dual_qp = MulticoreRuntime::UsesDualQp(task);
  auto fetch = record_base + source_row * kRecordBytes;
  if (!local) {
    if (state.peer != slice.peer) {
      const auto directory = reinterpret_cast<__gm__ const uint32_t *>(
          inputs[base + 1] + directory_bytes);
      const uint32_t begin = directory[2 * slice.peer];
      const uint32_t count = directory[2 * slice.peer + 1];
      const uint32_t offset = directory[2 * route.ep + worker / 2];
      if (static_cast<uint64_t>(begin) + count > total_routes || !count ||
          (static_cast<uint64_t>(offset) + count) * kRecordBytes > launch->buffer_bytes[base + 2]) {
        AscendC::Trap();
        return;
      }
      state.staging = inputs[base + 2] + offset * kRecordBytes;
      FetchDispatchRecords(state.staging, record_base + begin * kRecordBytes, count, slice.peer, trace);
      state.source_begin = begin;
      state.source_end = begin + count;
      state.peer = slice.peer;
    }
    if (source_row < state.source_begin || source_row + rows > state.source_end) AscendC::Trap();
    fetch = state.staging + (source_row - state.source_begin) * kRecordBytes;
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> record_buffer, probability_buffer, token_buffer;
  pipe.InitBuffer(record_buffer, kDispatchTileRows * kIndexedRecordWords * sizeof(uint32_t));
  pipe.InitBuffer(probability_buffer, kDispatchTileRows * sizeof(uint32_t));
  const bool save_route = launch->buffer_bytes[base + 3] != 0;
  if (save_route) pipe.InitBuffer(token_buffer, kDispatchTileRows * sizeof(uint32_t));
  auto records = record_buffer.Get<uint32_t>();
  auto probabilities = probability_buffer.Get<uint32_t>();
  GlobalTensor<uint32_t> fetched, received_probabilities;
  fetched.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(fetch));
  DataCopyPad(records, fetched, {1, rows * kIndexedRecordWords * static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0},
              {false, 0, 0, 0});
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

  auto output = inputs[task.outputs[0].input_position] + target_row * row_bytes;
  auto input = inputs[task.inputs[1].input_position];
  if (local) {
    ReadLocalIndexedRows<kIndexedRecordWords>(output, input, records, rows, slice.hidden, pipe);
  } else {
    plane::gather_udma_complete(rows, slice.peer, dual_qp, pipe,
                                IndexedRows<kIndexedRecordWords>{output, input, records, row_bytes});
  }

  for (uint32_t row = 0; row < rows; ++row) {
    probabilities.SetValue(row, records.GetValue(kIndexedRecordWords * row + 1));
  }
  const auto probability_plane = IndexedReceivedProbabilities(task, inputs, launch, target_row, rows);
  received_probabilities.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(probability_plane));
  GlobalTensor<uint32_t> saved_tokens, saved_probabilities;
  LocalTensor<uint32_t> token_ids;
  if (save_route) {
    const uint64_t end_bytes = (target_row + rows) * sizeof(uint32_t);
    if (end_bytes > launch->buffer_bytes[base + 3] || end_bytes > launch->buffer_bytes[base + 4]) AscendC::Trap();
    token_ids = token_buffer.Get<uint32_t>();
    for (uint32_t row = 0; row < rows; ++row) token_ids.SetValue(row, records.GetValue(kIndexedRecordWords * row));
    saved_tokens.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[base + 3]) + target_row);
    saved_probabilities.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[base + 4]) + target_row);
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

__aicore__ inline void RunIndexedBackwardGet(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                             GM_ADDR descriptor, const __gm__ MxLaunchDescriptor *launch,
                                             bool input_replay) {
  using namespace AscendC;
  const auto route = MulticoreMoE::ResolveTransferRoute(task, descriptor);
  const auto slice = MulticoreMoE::ResolveTransfer(task, inputs, route);
  if (slice.count == 0) return;
  CheckIndexedSlice(slice);
  const uint32_t rows = slice.count / slice.hidden;
  const uint32_t row_bytes = slice.hidden * sizeof(bfloat16_t);
  const uint64_t target_row = (slice.destination + slice.first) / slice.hidden;
  const uint32_t base = launch->buffer_count - MX_INDEXED_BACKWARD_OPERANDS;
  const uint32_t source_slot = input_replay ? base : task.inputs[1].input_position;
  const uint32_t index_slot = base + 1;
  if ((target_row + rows) * sizeof(uint32_t) > launch->buffer_bytes[index_slot] ||
      (target_row + rows) * row_bytes > launch->buffer_bytes[task.outputs[0].input_position] ||
      static_cast<uint64_t>(launch->local_tokens) * row_bytes > launch->buffer_bytes[source_slot]) {
    AscendC::Trap();
    return;
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> index_buffer;
  pipe.InitBuffer(index_buffer, kDispatchTileRows * sizeof(uint32_t));
  auto route_words = index_buffer.Get<uint32_t>();
  GlobalTensor<uint32_t> saved_tokens;
  saved_tokens.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[index_slot]) + target_row);
  const DataCopyExtParams copy{1, rows * static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0};
  DataCopyPad(route_words, saved_tokens, copy, {false, 0, 0, 0});
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  auto output = inputs[task.outputs[0].input_position] + target_row * row_bytes;
  auto input = inputs[source_slot];
  if (slice.peer == plane::my_pe()) {
    ReadLocalIndexedRows<1>(output, input, route_words, rows, slice.hidden, pipe);
  } else {
    plane::gather_udma_complete(rows, slice.peer, MulticoreRuntime::UsesDualQp(task), pipe,
                                IndexedRows<1>{output, input, route_words, row_bytes});
  }
  if (!input_replay) {
    // dY and its probabilities publish the same Dispatch completion credit.
    const uint32_t probability_slot = base + 2;
    if ((target_row + rows) * sizeof(uint32_t) > launch->buffer_bytes[probability_slot]) AscendC::Trap();
    auto received_base = IndexedReceivedProbabilities(task, inputs, launch, target_row, rows);
    GlobalTensor<uint32_t> saved, received;
    saved.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[probability_slot]) + target_row);
    received.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(received_base));
    DataCopyPad(route_words, saved, copy, {false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopyPad(received, route_words, copy);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
}
}  // namespace MulticoreMx
