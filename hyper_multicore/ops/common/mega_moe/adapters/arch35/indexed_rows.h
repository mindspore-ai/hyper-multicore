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

#include "common/mega_moe/indexed_row_copy.h"
#include "data_plane/dual_qp_rma.h"
#include "data_plane/udma_gather.h"
#include "simt_api/asc_simt.h"

namespace MulticoreMx {
constexpr auto kIndexedEngine = plane::TransferEngine::Udma;

template <uint32_t RecordWords>
struct IndexedRows {
  GM_ADDR output;
  GM_ADDR input;
  AscendC::LocalTensor<uint32_t> records;
  uint32_t row_bytes = 0;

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

struct IndexedRowTransfer {
  __aicore__ static inline void Push(GM_ADDR data, GM_ADDR input, GM_ADDR scale, GM_ADDR input_scale,
      GM_ADDR packed_storage, AscendC::LocalTensor<uint32_t> records, uint32_t rows, uint32_t row_bytes,
      uint32_t scale_bytes, uint32_t peer, bool local, bool quantized, bool dual_qp, AscendC::TPipe &pipe) {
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
          IndexedRows<kIndexedRecordWords>{data, input, records, row_bytes}, &scales);
    } else {
      const IndexedRows<kIndexedRecordWords> span{data, input, records, row_bytes};
      plane::put_indexed_rows_complete(rows, peer, dual_qp, pipe, span);
    }
  }

  template<uint32_t RecordWords>
  __aicore__ static inline void Pull(GM_ADDR output, GM_ADDR input, GM_ADDR output_scale, GM_ADDR input_scale,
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

  __aicore__ static inline void PrefetchDispatchRecords(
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

  // Relocating experts breaks the one-interval-per-peer invariant of the
  // logical records. Each physical slice owns a disjoint receive range.
  __aicore__ static inline GM_ADDR FetchReplicaRecords(GM_ADDR storage, GM_ADDR remote, uint64_t bytes,
                                                 uint64_t target, uint32_t count, uint32_t peer) {
    constexpr uint32_t kRecordBytes = kIndexedRecordWords * sizeof(uint32_t);
    if ((target + count) * kRecordBytes > bytes) AscendC::Trap();
    auto staging = storage + target * kRecordBytes;
    plane::get_udma<uint8_t>(staging, remote, static_cast<uint64_t>(count) * kRecordBytes, peer, 0);
    return staging;
  }

  __aicore__ static inline GM_ADDR Records(GM_ADDR record_base, GM_ADDR ranges, GM_ADDR staging, uint64_t bytes,
      const __gm__ MxLaunchDescriptor *launch, uint64_t source_row, uint64_t target_row, uint32_t total_rows,
      uint32_t total_routes, uint32_t peer, bool local, uint32_t worker, bool &prefetched,
      const DispatchIndexTrace &trace) {
    const auto ep = launch->ep;
    const uint32_t lanes = ep < launch->cube_count ? ep : launch->cube_count;
    constexpr uint32_t kRecordBytes = kIndexedRecordWords * sizeof(uint32_t);
    auto fetch = record_base + source_row * kRecordBytes;
    if (!local && launch->replica_operands) {
      fetch = FetchReplicaRecords(staging, fetch, bytes,
                                  target_row, total_rows, peer);
    } else if (!local) {
      const auto directory = reinterpret_cast<__gm__ const uint32_t *>(ranges);
      if (!prefetched) {
        PrefetchDispatchRecords(staging, record_base, directory, total_routes,
                                bytes, launch->rank, ep, worker / 2, lanes, trace);
        prefetched = true;
      }
      const uint32_t begin = directory[2 * peer];
      const uint32_t count = directory[2 * peer + 1];
      if (source_row < begin || source_row + total_rows > static_cast<uint64_t>(begin) + count) AscendC::Trap();
      fetch = staging + (directory[2 * ep + peer] + source_row - begin) * kRecordBytes;
    }
    return fetch;
  }
};
}  // namespace MulticoreMx
