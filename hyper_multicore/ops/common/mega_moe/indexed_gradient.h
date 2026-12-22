// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace MulticoreMx {
constexpr uint32_t kGradChunk = 2048;

// Each call owns a disjoint contiguous segment. Keep BF16 rounding before Add.
template <class Output>
__aicore__ inline void TransformGradient(GM_ADDR source, GM_ADDR destination,
                                         GM_ADDR other, uint64_t begin, uint64_t end,
                                         uint64_t stride = kGradChunk) {
  using AscendC::Add;
  using AscendC::Cast;
  using AscendC::DataCopyExtParams;
  using AscendC::DataCopyPad;
  using AscendC::DataCopyPadExtParams;
  using AscendC::GlobalTensor;
  using AscendC::IsSameType;
  using AscendC::PipeBarrier;
  using AscendC::QuePosition;
  using AscendC::RoundMode;
  using AscendC::TBuf;
  using AscendC::TPipe;
  using AscendC::TPosition;
  using AscendC::TQue;
  if (begin >= end) return;
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> source_queue, other_queue;
  TQue<QuePosition::VECOUT, 1> result_queue;
  TBuf<TPosition::VECCALC> input_fp32, other_fp32;
  pipe.InitBuffer(source_queue, 1, kGradChunk * sizeof(bfloat16_t));
  pipe.InitBuffer(other_queue, 1, kGradChunk * sizeof(Output));
  pipe.InitBuffer(result_queue, 1, kGradChunk * sizeof(Output));
  pipe.InitBuffer(input_fp32, kGradChunk * sizeof(float));
  if constexpr (IsSameType<Output, bfloat16_t>::value) pipe.InitBuffer(other_fp32, kGradChunk * sizeof(float));
  GlobalTensor<bfloat16_t> src;
  GlobalTensor<Output> dst, addend;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(source));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ Output *>(destination));
  addend.SetGlobalBuffer(reinterpret_cast<__gm__ Output *>(other));
  DataCopyPadExtParams<bfloat16_t> source_pad{false, 0, 0, 0};
  DataCopyPadExtParams<Output> output_pad{false, 0, 0, 0};
  for (uint64_t offset = begin; offset < end; offset += stride) {
    const uint32_t count = end - offset < kGradChunk ? end - offset : kGradChunk;
    DataCopyExtParams source_copy{1, static_cast<uint32_t>(count * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyExtParams output_copy{1, static_cast<uint32_t>(count * sizeof(Output)), 0, 0, 0};
    auto local = source_queue.AllocTensor<bfloat16_t>();
    DataCopyPad(local, src[offset], source_copy, source_pad);
    source_queue.EnQue(local);
    auto result = result_queue.AllocTensor<Output>();
    local = source_queue.DeQue<bfloat16_t>();
    if constexpr (IsSameType<Output, float>::value) {
      Cast(result, local, RoundMode::CAST_NONE, count);
      if (other != nullptr) {
        auto rhs = other_queue.AllocTensor<float>();
        DataCopyPad(rhs, addend[offset], output_copy, output_pad);
        other_queue.EnQue(rhs);
        rhs = other_queue.DeQue<float>();
        PipeBarrier<PIPE_V>();
        Add(result, rhs, result, count);
        other_queue.FreeTensor(rhs);
      }
    } else {
      auto rhs = other_queue.AllocTensor<Output>();
      DataCopyPad(rhs, addend[offset], output_copy, output_pad);
      other_queue.EnQue(rhs);
      rhs = other_queue.DeQue<Output>();
      auto lhs_float = input_fp32.Get<float>();
      auto rhs_float = other_fp32.Get<float>();
      Cast(lhs_float, local, RoundMode::CAST_NONE, count);
      Cast(rhs_float, rhs, RoundMode::CAST_NONE, count);
      PipeBarrier<PIPE_V>();
      Add(lhs_float, lhs_float, rhs_float, count);
      PipeBarrier<PIPE_V>();
      Cast(result, lhs_float, RoundMode::CAST_RINT, count);
      other_queue.FreeTensor(rhs);
    }
    source_queue.FreeTensor(local);
    result_queue.EnQue(result);
    result = result_queue.DeQue<Output>();
    DataCopyPad(dst[offset], result, output_copy);
    result_queue.FreeTensor(result);
  }
  PipeBarrier<PIPE_ALL>();
}

}  // namespace MulticoreMx
