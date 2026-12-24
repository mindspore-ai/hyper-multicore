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

#include "common/mega_moe/indexed_gradient.h"

namespace MulticoreMx {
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
