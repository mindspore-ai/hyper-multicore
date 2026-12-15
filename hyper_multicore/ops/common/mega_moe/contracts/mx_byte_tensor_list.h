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
#ifndef HYPER_MULTICORE_MX_BYTE_TENSOR_LIST_H_
#define HYPER_MULTICORE_MX_BYTE_TENSOR_LIST_H_
#include <cstdint>
#include "mx_launch_descriptor.h"

#ifdef __NPU_ARCH__
#define MX_BYTE_LIST_INLINE __aicore__ inline
#else
#define MX_BYTE_LIST_INLINE inline
#endif
namespace MulticoreMx {
MX_BYTE_LIST_INLINE bool IsMxByteListHeaderValid(uint64_t pointer_offset, uint32_t count) {
  // Each folded UINT8 vector contributes one rank word and one byte-length word.
  return count > 0 && count <= MX_BUFFER_LIMIT && pointer_offset == sizeof(uint64_t) * (1 + 2 * count);
}

MX_BYTE_LIST_INLINE bool IsMxByteVectorShapeValid(uint64_t rank_word, uint64_t bytes, uint64_t expected_bytes) {
  // The upper rank-word bits are CANN descriptor metadata, not the list length.
  // CANN folds the physical storage extent for pooled contiguous views.
  // The launch descriptor remains the exact logical bound used by each task.
  return (rank_word & 0xffffffffULL) == 1 && bytes >= expected_bytes;
}
}  // namespace MulticoreMx
#undef MX_BYTE_LIST_INLINE
#endif
