/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef HYPER_MEGA_KDA_HEAD_IO_H
#define HYPER_MEGA_KDA_HEAD_IO_H

#include "kernel_operator.h"

namespace MegaKdaHeadIO {

using namespace AscendC;  // NOLINT(build/namespaces)

__aicore__ inline float LoadExpALog(__gm__ float *source, uint32_t head, LocalTensor<float> tile) {
  GlobalTensor<float> global;
  global.SetGlobalBuffer(source + head, 1);
  DataCopyExtParams copy{1, sizeof(float), 0, 0, 0};
  DataCopyPadExtParams<float> pad{true, 0, 7, 0.0f};
  DataCopyPad(tile, global, copy, pad);
  PipeBarrier<PIPE_ALL>();
  Exp(tile, tile, 8);
  PipeBarrier<PIPE_V>();
  return tile.GetValue(0);
}

// Gather one column from [rows, heads] into a fixed-width local row layout.
__aicore__ inline void LoadHeadColumn(__gm__ bfloat16_t *source, uint32_t rowStride,
                                      uint32_t rows, LocalTensor<bfloat16_t> padded,
                                      LocalTensor<float> work, LocalTensor<float> values) {
  GlobalTensor<bfloat16_t> global;
  global.SetGlobalBuffer(source, (rows - 1U) * rowStride + 1U);
  DataCopyExtParams copy{static_cast<uint16_t>(rows), sizeof(bfloat16_t),
                         static_cast<uint32_t>((rowStride - 1U) * sizeof(bfloat16_t)), 0, 0};
  DataCopyPadExtParams<bfloat16_t> padding{true, 0, 15, static_cast<bfloat16_t>(0)};
  DataCopyPad(padded, global, copy, padding);
  PipeBarrier<PIPE_ALL>();
  Cast(work, padded, RoundMode::CAST_NONE, rows * 16U);
  PipeBarrier<PIPE_V>();
  WholeReduceSum(values, work, 16, static_cast<int32_t>(rows), 1, 1, 2);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void CopyBf16Tiles(GlobalTensor<bfloat16_t> &output,
                                     GlobalTensor<bfloat16_t> &input, uint32_t elements) {
  constexpr uint32_t tileElements = 4096U;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, tileElements * sizeof(bfloat16_t));
  LocalTensor<bfloat16_t> tile = buffer.Get<bfloat16_t>();
  for (uint32_t offset = 0; offset < elements; offset += tileElements) {
    const uint32_t count = (elements - offset < tileElements) ? (elements - offset) : tileElements;
    if ((count & 15U) == 0U) {
      DataCopy(tile, input[offset], count);
      PipeBarrier<PIPE_ALL>();
      DataCopy(output[offset], tile, count);
    } else {
      DataCopyExtParams copy{1, count * static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0};
      DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
      DataCopyPad(tile, input[offset], copy, pad);
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(output[offset], tile, copy);
    }
    PipeBarrier<PIPE_ALL>();
  }
  pipe.Destroy();
}

}  // namespace MegaKdaHeadIO

#endif  // HYPER_MEGA_KDA_HEAD_IO_H
