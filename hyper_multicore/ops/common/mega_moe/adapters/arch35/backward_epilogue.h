// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once
#include "kernel_operator.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"

// This is the task-local tiling of the locked CANN PermuteGrad provider.
struct MoeTokenPermuteGradTilingData {
  int64_t hidden_size, top_k, num_out_tokens;
  int64_t hidden_splited_length, hidden_splited_num, hidden_splited_remain;
  int64_t tokens_core_length, tokens_core_remain;
  int64_t tokens_splited_length, tokens_splited_num, tokens_splited_remain;
  int64_t buffer_num;
};
#include "moe_token_permute_grad.h"
#ifdef HMC_MX_INDEXED_BACKWARD
#include "token_unpermute.h"
#include "token_gradient.h"
#endif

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

__aicore__ inline void RestoreSlotOrder(GM_ADDR input, GM_ADDR mapping, GM_ADDR output, uint64_t hidden,
                                       uint64_t top_k, uint64_t routes, uint64_t worker,
                                       uint64_t chunk, uint64_t remainder) {
  const uint64_t hidden_tile = hidden < 4096 ? hidden : 4096;
  MoeTokenPermuteGradTilingData tiling{
      static_cast<int64_t>(hidden), static_cast<int64_t>(top_k), static_cast<int64_t>(routes),
      static_cast<int64_t>(hidden_tile), static_cast<int64_t>(hidden / hidden_tile),
      static_cast<int64_t>(hidden % hidden_tile), static_cast<int64_t>(chunk),
      static_cast<int64_t>(remainder), 32, static_cast<int64_t>(chunk / 32), static_cast<int64_t>(chunk % 32), 1};
  {
    KernelMoeTokenUnpermute<bfloat16_t, int32_t, bfloat16_t, false> provider;
    provider.Init(input, mapping, nullptr, output, &tiling, static_cast<int64_t>(worker));
    provider.Process();
    AscendC::PipeBarrier<PIPE_ALL>();
  }
}

#ifdef HMC_MX_INDEXED_BACKWARD
// True when the output already includes any shared contribution.
template <class Task>
__aicore__ inline bool GatherGradient(const Task &task, GM_ADDR *buffers, GM_ADDR input, uint32_t mapping,
                                     uint32_t output, Restore::TokenRange range, bool full) {
  if (full) {
    Restore::Gather<false, true>(input, buffers[mapping], nullptr, buffers[output], range);
    return false;
  }
  if (task.num_inputs == 3) {
    Restore::Gather<true>(input, buffers[mapping], buffers[task.inputs[2].input_position], buffers[output], range);
  } else {
    Restore::Gather<false>(input, buffers[mapping], nullptr, buffers[output], range);
  }
  return true;
}
#endif

template <class Task>
__aicore__ inline void RestoreTokenGradient(const Task &task, GM_ADDR *buffers,
                                            const __gm__ MxLaunchDescriptor *launch) {
  const auto mapping = task.inputs[1].input_position;
  const auto output = task.outputs[0].input_position;
  const uint64_t hidden = launch->hidden, top_k = task.task_split_value;
  const uint64_t routes = launch->buffer_bytes[mapping] / sizeof(int32_t);
  if (top_k == 0 || routes % top_k != 0 ||
      launch->buffer_bytes[output] != routes / top_k * hidden * sizeof(bfloat16_t)) AscendC::Trap();
  const uint64_t rows = routes / top_k, worker = task.task_index, workers = task.task_split_num;
  const uint64_t chunk = rows / workers, remainder = rows % workers;
  const uint64_t length = chunk + (worker < remainder);
  if (length == 0) return;
  const uint64_t first = worker * chunk + (worker < remainder ? worker : remainder);
  auto input = buffers[task.inputs[0].input_position];
  if (launch->reduction_span) {
#ifdef HMC_MX_INDEXED_BACKWARD
    // Restore tasks can run on any AIV. Partition by logical task, never by physical core.
    UnpermuteTokensExpertOrder(input, buffers[mapping], buffers[output], rows, hidden, top_k,
                              launch->unpermute_ub_bytes, first, length, launch->reduction_span);
#else
    AscendC::Trap();
#endif
  } else {
#ifdef HMC_MX_INDEXED_BACKWARD
    const bool full = launch->magic == INDEXED_BF16_MAGIC && top_k <= kFullLoadTopK;
    if ((full || IsIndexedPush(launch->version)) && Restore::Supports(hidden, top_k, routes)) {
      const Restore::TokenRange range{static_cast<uint32_t>(hidden), static_cast<uint32_t>(top_k),
          static_cast<uint32_t>(routes), static_cast<uint32_t>(first), static_cast<uint32_t>(length)};
      if (GatherGradient(task, buffers, input, mapping, output, range, full)) return;
    } else {
#endif
      RestoreSlotOrder(input, buffers[mapping], buffers[output], hidden, top_k, routes, worker, chunk, remainder);
#ifdef HMC_MX_INDEXED_BACKWARD
    }
#endif
  }
  if (task.num_inputs == 3) {
    const uint64_t begin = first * hidden;
    TransformGradient<bfloat16_t>(buffers[output], buffers[output], buffers[task.inputs[2].input_position],
                                 begin, begin + length * hidden);
  }
}
}  // namespace MulticoreMx
