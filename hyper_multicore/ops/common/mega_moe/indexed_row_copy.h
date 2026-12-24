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
#include "data_plane/rma.h"
#include "runtime/cycle_trace_recorder.h"

namespace MulticoreMx {
namespace plane = hyper_multicore::shmem::data_plane;

struct DispatchIndexTrace {
  MulticoreRuntime::CycleTraceRecorder *recorder;
  uint32_t task_id;
  uint32_t stage_task_index;
  uint32_t owner_id;
};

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

}  // namespace MulticoreMx
