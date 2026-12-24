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

namespace MulticoreMx {
constexpr auto kIndexedEngine = plane::TransferEngine::Mte;

__aicore__ inline GM_ADDR MappedAddress(GM_ADDR ptr, uint32_t peer, bool local) {
  if (local) return ptr;
  auto mapped = reinterpret_cast<GM_ADDR>(plane::remote_ptr(ptr, peer));
  if (!mapped) AscendC::Trap();
  return mapped;
}

}  // namespace MulticoreMx

namespace MulticoreRuntime::Arch22 {
// The same double buffer reads a mapped source on Pull or writes a mapped
// destination on Push. Credits and saved replay indices belong to the caller.
struct MappedRows {
  template <bool Pull, uint32_t RecordWords>
  __aicore__ static inline void Copy(GM_ADDR output, GM_ADDR input, AscendC::LocalTensor<uint32_t> records,
                                     uint32_t rows, uint32_t hidden, uint32_t peer, bool local, AscendC::TPipe &pipe) {
    if (!rows) return;
    if (!hidden || hidden % 16) AscendC::Trap();
    if constexpr (Pull) {
      input = MulticoreMx::MappedAddress(input, peer, local);
    } else {
      output = MulticoreMx::MappedAddress(output, peer, local);
    }
    MulticoreMx::ReadLocalIndexedRows<RecordWords>(output, input, records, rows, hidden, pipe);
  }
};
}  // namespace MulticoreRuntime::Arch22

namespace MulticoreMx {
struct IndexedRowTransfer {
  __aicore__ static inline void Push(GM_ADDR data, GM_ADDR input, GM_ADDR, GM_ADDR,
      GM_ADDR, AscendC::LocalTensor<uint32_t> records, uint32_t rows, uint32_t row_bytes,
      uint32_t, uint32_t peer, bool local, bool quantized, bool dual_qp, AscendC::TPipe &pipe) {
    if (quantized || dual_qp || row_bytes % 32) AscendC::Trap();
    MulticoreRuntime::Arch22::MappedRows::Copy<false, kIndexedRecordWords>(
        data, input, records, rows, row_bytes / sizeof(bfloat16_t), peer, local, pipe);
  }

  template <uint32_t RecordWords>
  __aicore__ static inline void Pull(GM_ADDR output, GM_ADDR input, GM_ADDR, GM_ADDR,
      GM_ADDR, AscendC::LocalTensor<uint32_t> records, uint32_t rows, uint32_t row_bytes,
      uint32_t, uint32_t hidden, uint32_t peer, bool local, bool quantized, bool dual_qp,
      AscendC::TPipe &pipe) {
    if (quantized || dual_qp || row_bytes % 32 || row_bytes != hidden * sizeof(bfloat16_t)) AscendC::Trap();
    MulticoreRuntime::Arch22::MappedRows::Copy<true, RecordWords>(
        output, input, records, rows, hidden, peer, local, pipe);
  }

  __aicore__ static inline GM_ADDR Records(GM_ADDR records, GM_ADDR, GM_ADDR, uint64_t,
      const __gm__ MxLaunchDescriptor *, uint64_t source_row, uint64_t, uint32_t, uint32_t,
      uint32_t peer, bool local, uint32_t, bool &, const DispatchIndexTrace &) {
    return MappedAddress(records + source_row * kIndexedRecordWords * sizeof(uint32_t), peer, local);
  }
};
}  // namespace MulticoreMx
