// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "swi_glu/swi_glu_bf16.hpp"
// The indexed entry disables compiler-inserted synchronization.
#define HMC_INDEXED_SWIGLU_EXPLICIT_SYNC
#include "swi_glu_grad/swi_glu_grad_bf16.hpp"
#undef HMC_INDEXED_SWIGLU_EXPLICIT_SYNC
#include "common/mega_moe/routing_probabilities.h"

namespace MulticoreRuntime::Arch22 {
// Keep the vendor's activation arithmetic (including the BF16 rounding before
// router weighting). Only the GM row selection belongs to the indexed engine.
template <class Kernel, bool Backward>
class SwiGluTile : private Kernel {
 public:
  __aicore__ inline void Run(GM_ADDR source, GM_ADDR gradient, GM_ADDR output, GM_ADDR saved,
                              uint32_t rows, uint32_t width) {
    if (!rows) return;
    if (!width || width % 16) AscendC::Trap();
    // The gradient needs five double-buffered BF16 queues and five FP32
    // temporaries. 4096 elements occupy 160 KiB in the largest configuration.
    constexpr uint32_t kTile = 4096;
    this->beta = -1.0f;
    this->InitUbBuffer(kTile);
    AscendC::GlobalTensor<bfloat16_t> x, dy, result, original;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(source));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    if constexpr (Backward) dy.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gradient));
    if (saved) original.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(saved));
    for (uint32_t first = 0; first < rows * width;) {
      const uint32_t col = first % width;
      const uint32_t count = width - col < kTile ? width - col : kTile;
      const uint32_t available = rows - first / width;
      const uint32_t tileRows = width > kTile ? 1 : kTile / width;
      const uint32_t height = tileRows < available ? tileRows : available;
      const uint32_t begin = 2 * first - col;
      const AscendC::DataCopyParams split{static_cast<uint16_t>(height), static_cast<uint16_t>(count / 16),
          static_cast<uint16_t>(height == 1 ? 0 : width / 16), 0};
      auto a = this->inQueueA.template AllocTensor<bfloat16_t>();
      auto b = this->inQueueB.template AllocTensor<bfloat16_t>();
      AscendC::DataCopy(a, x[begin], split);
      AscendC::DataCopy(b, x[begin + width], split);
      this->inQueueA.EnQue(a);
      this->inQueueB.EnQue(b);
      const uint32_t n = height * count;
      if constexpr (Backward) {
        auto g = this->inQueueL.template AllocTensor<bfloat16_t>();
        AscendC::DataCopy(g, dy[first], n);
        this->inQueueL.EnQue(g);
      }
      this->Compute(n);
      if constexpr (Backward) {
        const AscendC::DataCopyParams scatter{split.blockCount, split.blockLen, 0, split.srcStride};
        auto m = this->outQueueM.template DeQue<bfloat16_t>();
        auto v = this->outQueueN.template DeQue<bfloat16_t>();
        AscendC::DataCopy(result[begin], m, scatter);
        AscendC::DataCopy(result[begin + width], v, scatter);
        this->outQueueM.FreeTensor(m);
        this->outQueueN.FreeTensor(v);
      } else {
        auto y = this->outQueueC.template DeQue<bfloat16_t>();
        AscendC::DataCopy(result[first], y, n);
        if (saved) AscendC::DataCopy(original[first], y, n);
        this->outQueueC.FreeTensor(y);
      }
      first += n;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }
};

using SwiGluForward = SwiGluTile<SwigluVectorBF16<bfloat16_t, float, bfloat16_t, 2>, false>;
using SwiGluBackward = SwiGluTile<SwiGluGradBF16<bfloat16_t, float, bfloat16_t, 2>, true>;

// The scheduler passes the active row slice. A backward task may consume
// the incoming dY in place only after the scheduler has released that input.
struct SwiGlu {
  GM_ADDR input;
  GM_ADDR gradient;
  GM_ADDR output;
  GM_ADDR saved;
  GM_ADDR probabilities;
  GM_ADDR gradProbabilities;

  template <bool Backward>
  __aicore__ inline void Run(uint32_t rows, uint32_t width) const {
    if (rows == 0) return;
    Check<Backward>(width);
    constexpr uint32_t kRows = 64;
    for (uint64_t row = 0; row < rows; row += kRows) {
      const uint32_t count = rows - row > kRows ? kRows : rows - row;
      const uint64_t offset = row * width * sizeof(bfloat16_t);
      if constexpr (!Backward) {
        SwiGluForward forward;
        forward.Run(input + 2 * offset, nullptr, output + offset, saved ? saved + offset : nullptr, count, width);
      }
      if (probabilities) {
        RoutingProbabilityTile<bfloat16_t> weight;
        const uint64_t start = row * sizeof(float);
        if constexpr (Backward) {
          weight.Backward(gradient + offset, saved + offset, probabilities + start,
                          gradProbabilities + start, count, width);
        } else {
          weight.Forward(output + offset, probabilities + start, count, width);
        }
      }
      if constexpr (Backward) {
        SwiGluBackward backward;
        backward.Run(input + 2 * offset, gradient + offset, output + 2 * offset, nullptr, count, width);
      }
    }
  }

 private:
  template <bool Backward>
  __aicore__ inline void Check(uint32_t width) const {
    if (!width || width % 16 || !input || !output) AscendC::Trap();
    if constexpr (Backward) {
      if (!gradient || (probabilities && (!saved || !gradProbabilities))) AscendC::Trap();
    }
  }
};
}  // namespace MulticoreRuntime::Arch22

namespace MulticoreMx {
template <typename T>
__aicore__ inline T IndexedMin(T a, T b) { return a < b ? a : b; }
enum class MxQuantAxes : uint32_t { DUAL, ROW, COLUMN };

struct IndexedActivation {
  GM_ADDR source;
  GM_ADDR gradient;
  GM_ADDR output;
  GM_ADDR probability;
  GM_ADDR origin;
  GM_ADDR grad_probability;
  uint32_t width;

  __aicore__ inline void Apply(uint64_t start, uint32_t rows) const {
    const uint64_t bytes = start * width * sizeof(bfloat16_t);
    const uint64_t pos = start * sizeof(float);
    const MulticoreRuntime::Arch22::SwiGlu op{
        source + 2 * bytes, gradient ? gradient + bytes : nullptr, output + (gradient ? 2 : 1) * bytes,
        origin ? origin + bytes : nullptr, probability ? probability + pos : nullptr,
        grad_probability ? grad_probability + pos : nullptr};
    if (gradient) op.Run<true>(rows, width);
    else op.Run<false>(rows, width);
  }
};
}  // namespace MulticoreMx
