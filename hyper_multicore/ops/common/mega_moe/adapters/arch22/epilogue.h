// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "../../indexed_gradient.h"
#include "../arch_traits.h"

namespace MulticoreRuntime::Arch22 {
// The format supplies a map in the required addition order. Tile H only.
// Use the logical interval, since an AIV can execute several restore tasks.
struct Epilogue {
  struct Range {
    uint32_t tokens, width, choices, first, length, span;
  };

  __aicore__ static inline void Restore(GM_ADDR rows, GM_ADDR mapping, GM_ADDR shared, GM_ADDR output,
                                        const Range &range, GM_ADDR probability = nullptr) {
    if (!range.length) return;
    Check(range);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> arena;
    const bool segmented = range.span > 1 && range.span % range.choices != 0;
    const uint32_t accumulators = segmented ? 3 : 2;
    pipe.InitBuffer(arena, kTile * (kGroup * sizeof(bfloat16_t) + accumulators * sizeof(float)));
    AscendC::GlobalTensor<bfloat16_t> input, result, other;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rows));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    if (shared) other.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(shared));
    const auto ids = reinterpret_cast<const __gm__ int32_t *>(mapping);
    auto gather = arena.Get<bfloat16_t>();
    auto sum = arena.Get<float>()[kGroup * kTile / 2];
    auto tmp = sum[kTile];
    for (uint64_t i = range.first; i < range.first + range.length; ++i) {
      for (uint32_t col = 0; col < range.width; col += kTile) {
        const uint32_t n = range.width - col < kTile ? range.width - col : kTile;
        const uint64_t start = i * range.width + col;
        for (uint32_t k = 0; k < range.choices; k += kGroup) {
          const uint32_t count = range.choices - k < kGroup ? range.choices - k : kGroup;
          for (uint32_t j = 0; j < count; ++j) {
            const uint64_t row = ids[i * range.choices + k + j];
            if (row >= static_cast<uint64_t>(range.tokens) * range.choices) AscendC::Trap();
            AscendC::DataCopy(gather[j * n], input[row * range.width + col], n);
          }
          AscendC::PipeBarrier<PIPE_ALL>();
          Accumulate(probability, gather, sum, tmp, range, i, k, count, n, segmented);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
        // dX rounds to BF16 before the shared expert's contribution is added.
        AscendC::Cast(gather, sum, AscendC::RoundMode::CAST_RINT, n);
        if (shared) {
          AscendC::DataCopy(gather[kTile], other[start], n);
          AscendC::PipeBarrier<PIPE_ALL>();
          AscendC::Cast(sum, gather, AscendC::RoundMode::CAST_NONE, n);
          Add(sum, tmp, gather[kTile], n);
          AscendC::Cast(gather, sum, AscendC::RoundMode::CAST_RINT, n);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(result[start], gather, n);
        AscendC::PipeBarrier<PIPE_ALL>();
      }
    }
    pipe.Destroy();
  }

 private:
  static constexpr uint32_t kTile = 4096;
  static constexpr uint32_t kGroup = 8;

  __aicore__ static inline void Accumulate(GM_ADDR probability, AscendC::LocalTensor<bfloat16_t> gather,
      AscendC::LocalTensor<float> sum, AscendC::LocalTensor<float> tmp, const Range &range, uint64_t token,
      uint32_t slot, uint32_t count, uint32_t n, bool segmented) {
    if (probability) {
      WeightedSum(probability, gather, sum, tmp, token * range.choices + slot, slot, count, n);
    } else if (segmented) {
      SegmentedSum(gather, sum, tmp, range, token, slot, count, n);
    } else {
      if (!slot) AscendC::Cast(sum, gather, AscendC::RoundMode::CAST_NONE, n);
      for (uint32_t j = slot == 0 ? 1 : 0; j < count; ++j) Add(sum, tmp, gather[j * n], n);
    }
  }

  // Segment boundaries refer to the flattened logical [tokens, K] order,
  // independent of the task's first token, the H tile and the gather groups.
  __aicore__ static inline void SegmentedSum(AscendC::LocalTensor<bfloat16_t> gather,
      AscendC::LocalTensor<float> sum, AscendC::LocalTensor<float> tmp, const Range &range,
      uint64_t token, uint32_t slot, uint32_t count, uint32_t n) {
    const uint32_t head = range.span - (token * range.choices) % range.span;
    auto partial = tmp[kTile];
    for (uint32_t j = 0; j < count; ++j) {
      const uint32_t k = slot + j;
      const bool first = k < head;
      const uint32_t offset = first ? k : (k - head) % range.span;
      auto acc = first ? sum : partial;
      if (offset == 0) {
        AscendC::Cast(acc, gather[j * n], AscendC::RoundMode::CAST_NONE, n);
        AscendC::PipeBarrier<PIPE_V>();
      } else {
        Add(acc, tmp, gather[j * n], n);
      }
      if (!first && (offset + 1 == range.span || k + 1 == range.choices)) {
        AscendC::Add(sum, sum, partial, n);
        AscendC::PipeBarrier<PIPE_V>();
      }
    }
  }

  __aicore__ static inline void WeightedSum(GM_ADDR probability, AscendC::LocalTensor<bfloat16_t> gather,
      AscendC::LocalTensor<float> sum, AscendC::LocalTensor<float> tmp, uint64_t first, uint32_t slot,
      uint32_t count, uint32_t n) {
    const auto p = reinterpret_cast<const __gm__ float *>(probability);
    for (uint32_t j = 0; j < count; ++j) {
      auto v = (slot || j) ? tmp : sum;
      AscendC::Cast(v, gather[j * n], AscendC::RoundMode::CAST_NONE, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Muls(v, v, static_cast<float>(p[first + j]), n);
      AscendC::PipeBarrier<PIPE_V>();
      if (slot || j) AscendC::Add(sum, sum, tmp, n);
      AscendC::PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ static inline void Check(const Range &range) {
    if (range.width == 0 || range.width % 16 || !range.choices || range.first > range.tokens ||
        range.length > range.tokens - range.first) AscendC::Trap();
  }

  __aicore__ static inline void Add(AscendC::LocalTensor<float> sum, AscendC::LocalTensor<float> tmp,
                                    AscendC::LocalTensor<bfloat16_t> x, uint32_t n) {
    AscendC::Cast(tmp, x, AscendC::RoundMode::CAST_NONE, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(sum, sum, tmp, n);
    AscendC::PipeBarrier<PIPE_V>();
  }
};
}  // namespace MulticoreRuntime::Arch22

namespace MulticoreMx {
using DenseRestore = MulticoreRuntime::Compute<MulticoreRuntime::IndexedArch, MulticoreRuntime::Bf16Traits>::Restore;

struct TokenUnpermuteBlocks {
  int64_t factor, count;
};

__aicore__ inline TokenUnpermuteBlocks TileTokenUnpermute(
    int64_t rows, int64_t, int64_t, int64_t workers, bool) {
  const int64_t factor = (rows + workers - 1) / workers;
  return {factor, (rows + factor - 1) / factor};
}

__aicore__ inline void UnpermuteTokensExpertOrder(GM_ADDR input, GM_ADDR map, GM_ADDR output,
    uint32_t rows, uint32_t width, uint32_t choices, uint32_t, uint32_t first, uint32_t length, uint32_t span) {
  DenseRestore::Restore(input, map, nullptr, output, {rows, width, choices, first, length, span});
}

__aicore__ inline void UnpermuteTokens(GM_ADDR input, GM_ADDR map, GM_ADDR output, uint32_t rows,
    uint32_t width, uint32_t choices, uint32_t, const TokenUnpermuteBlocks &blocks) {
  const uint32_t first = AscendC::GetBlockIdx() * blocks.factor;
  const uint32_t length = rows - first < blocks.factor ? rows - first : blocks.factor;
  DenseRestore::Restore(input, map, nullptr, output, {rows, width, choices, first, length, 0});
}

template <class Task>
__aicore__ inline void RestoreTokenGradient(const Task &task, GM_ADDR *buffers,
                                            const __gm__ MxLaunchDescriptor *launch) {
  const auto part = PartitionGradient<uint32_t>(task, launch);
  const auto width = static_cast<uint32_t>(launch->hidden);
  DenseRestore::Restore(buffers[task.inputs[0].input_position], buffers[task.inputs[1].input_position],
                        SharedGradient(task, buffers), buffers[task.outputs[0].input_position],
                        {part.rows, width, task.task_split_value, part.first, part.length, launch->reduction_span});
}
}  // namespace MulticoreMx
