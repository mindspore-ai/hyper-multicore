// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "swi_glu_bf16.hpp"
#include "bf16_grad_worker.h"
#include "common/mega_moe/routing_probabilities.h"

namespace MulticoreMx {
template <class T>
__aicore__ inline T IndexedMin(T a, T b) { return a < b ? a : b; }

// Use the same CANN vector calculation and BF16 rounding as the ordinary
// expert. Only the tile range and addresses come from the indexed graph.
class IndexedSwiGlu : public SwigluVectorBF16<bfloat16_t, float, bfloat16_t, 2> {
 public:
  __aicore__ inline void Run(GM_ADDR source, GM_ADDR output, GM_ADDR saved, uint32_t rows, uint32_t width) {
    constexpr uint32_t tile = 4096;
    beta = -1.0f;
    InitUbBuffer(tile);
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(source));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    AscendC::GlobalTensor<bfloat16_t> origin;
    if (saved) origin.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(saved));
    for (uint32_t first = 0; first < rows * width;) {
      const uint32_t col = first % width;
      const uint32_t height = width <= tile ? IndexedMin(tile / width, rows - first / width) : 1;
      const uint32_t length = IndexedMin(tile, width - col);
      const uint32_t begin = 2 * first - col;
      const AscendC::DataCopyParams split{static_cast<uint16_t>(height), static_cast<uint16_t>(length / 16),
          static_cast<uint16_t>(height == 1 ? 0 : width / 16), 0};
      auto gate = inQueueA.AllocTensor<bfloat16_t>();
      auto up = inQueueB.AllocTensor<bfloat16_t>();
      AscendC::DataCopy(gate, aGm[begin], split);
      AscendC::DataCopy(up, aGm[begin + width], split);
      inQueueA.EnQue(gate);
      inQueueB.EnQue(up);
      const uint32_t elements = length * height;
      Compute(elements);
      auto result = outQueueC.DeQue<bfloat16_t>();
      AscendC::DataCopy(cGm[first], result, elements);
      if (saved) AscendC::DataCopy(origin[first], result, elements);
      outQueueC.FreeTensor(result);
      first += elements;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }
};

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
    auto x = source + 2 * bytes;
    auto result = output + (gradient ? 2 : 1) * bytes;
    auto saved = probability ? origin + bytes : nullptr;
    if (!gradient) {
      IndexedSwiGlu activation;
      activation.Run(x, result, saved, rows, width);
    }
    if (probability) {
      auto probs = probability + start * sizeof(float);
      MulticoreRuntime::RoutingProbabilityTile<bfloat16_t> weighting;
      if (gradient) {
        weighting.Backward(gradient + bytes, saved, probs, grad_probability + start * sizeof(float), rows, width);
      } else {
        weighting.Forward(result, probs, rows, width);
      }
    }
    if (gradient) MulticoreBf16::ExecuteSwiGluGrad(gradient + bytes, x, result, rows, width);
  }
};

__aicore__ static __attribute__((noinline)) void ExecuteIndexedActivation(
    const IndexedActivation &op, const MxQuantDescriptor &r, GM_ADDR groups,
    int64_t begin, int64_t count, uint64_t capacity) {
  const auto offsets = reinterpret_cast<const __gm__ int64_t *>(groups);
  const int64_t start = r.expert_index ? offsets[r.expert_index - 1] : 0;
  const int64_t end = offsets[r.expert_index];
  if (count == -1 && begin == 0) count = end - start;
  if (r.clamp_limit != 0 || start < 0 || end < start || static_cast<uint64_t>(end) > capacity ||
      begin < 0 || count < 0 || begin > end - start || count > end - start - begin) AscendC::Trap();
  const int64_t first = count * r.worker_index / r.worker_count;
  const int64_t last = count * (r.worker_index + 1) / r.worker_count;
  for (int64_t i = first; i < last; i += 16) {
    op.Apply(start + begin + i, static_cast<uint32_t>(last - i > 16 ? 16 : last - i));
  }
}
}  // namespace MulticoreMx
