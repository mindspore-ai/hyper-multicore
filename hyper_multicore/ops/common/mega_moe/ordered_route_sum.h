// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace hyper_multicore::moe_route {
// The map is indexed by original source position. Accumulating in slot order
// reproduces MoonEP's FP32 reduction before the single BF16 rounding.
__global__ __aicore__ void HMC_UTILITY(OrderedRouteSum)(
    GM_ADDR result, GM_ADDR rows, GM_ADDR map, uint32_t tokens, uint32_t width, uint32_t stride, uint32_t choices) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr uint32_t kGroup = 8;
  constexpr uint32_t kIds = 512;
  const uint32_t map_rows = kIds / choices;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
  // Maximal width 5120 uses 122 KiB for one row group, the sum and a cast temporary.
  pipe.InitBuffer(storage, kIds * sizeof(int32_t) + width * (kGroup * sizeof(bfloat16_t) + 2 * sizeof(float)));
  auto ids = storage.Get<int32_t>();
  auto data = storage.Get<bfloat16_t>()[2 * kIds];
  auto sum = storage.Get<float>()[kIds + kGroup * width / 2];
  auto partial = sum[width];
  AscendC::GlobalTensor<int32_t> source_index;
  AscendC::GlobalTensor<bfloat16_t> input, output;
  source_index.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(map));
  input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rows));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(result));
  const uint64_t core = AscendC::GetBlockIdx(), workers = AscendC::GetBlockNum();
  const uint32_t end = (core + 1) * tokens / workers;
  for (uint32_t base = core * tokens / workers; base < end; base += map_rows) {
    const uint32_t live = end - base < map_rows ? end - base : map_rows;
    const AscendC::DataCopyExtParams copy{1, live * choices * 4, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(ids, source_index[base * choices], copy, pad);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < live; ++i) {
      // Only the local input tile rolls over. Carry the FP32 accumulator
      // across tiles, rounding once after the last router choice.
      for (uint32_t start = 0; start < choices; start += kGroup) {
        const uint32_t count = choices - start < kGroup ? choices - start : kGroup;
        for (uint32_t j = 0; j < count; ++j) {
          const uint32_t row = ids.GetValue(i * choices + start + j);
          if (row >= tokens * choices) {
            AscendC::Trap();
            return;
          }
          AscendC::DataCopy(data[j * width], input[row * stride], width);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        if (!start) AscendC::Cast(sum, data, AscendC::RoundMode::CAST_NONE, width);
        for (uint32_t j = start == 0 ? 1 : 0; j < count; ++j) {
          AscendC::Cast(partial, data[j * width], AscendC::RoundMode::CAST_NONE, width);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Add(sum, sum, partial, width);
          AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
      }
      AscendC::Adds(sum, sum, 0.0f, width);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Cast(data, sum, AscendC::RoundMode::CAST_RINT, width);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopy(output[(base + i) * stride], data, width);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }
}
}  // namespace hyper_multicore::moe_route
