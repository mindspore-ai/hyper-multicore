// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once
#include "kernel_operator.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_restore_rows.h"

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

// Double-buffered BF16 residual add (FP32 accumulate, RINT round) keeping exact rounding order.
__aicore__ inline uint64_t ResidualTileElements(uint64_t remaining, uint64_t tile) {
  return remaining < tile ? remaining : tile;
}

__aicore__ inline __attribute__((noinline)) void AddResidualBf16InPlace(
    GM_ADDR output, GM_ADDR other, uint64_t begin, uint64_t end, uint32_t ub_bytes) {
  using AscendC::Add;
  using AscendC::Cast;
  using AscendC::DataCopyExtParams;
  using AscendC::DataCopyPad;
  using AscendC::DataCopyPadExtParams;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::PipeBarrier;
  using AscendC::RoundMode;
  using AscendC::SetFlag;
  using AscendC::TBuf;
  using AscendC::TEventID;
  using AscendC::TPipe;
  using AscendC::TPosition;
  using AscendC::WaitFlag;
  if (begin >= end) return;
  constexpr uint64_t kAlign = 32;
  // 2 banks * (2 bf16 inputs + 2 fp32 intermediates + 1 bf16 output = 14 B/elem) = 28 B/elem.
  const uint64_t max_tile = ResidualTileElements((static_cast<uint64_t>(ub_bytes) / 28 / kAlign) * kAlign, 6144);
  if (max_tile == 0) AscendC::Trap();
  const uint64_t elems = end - begin;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf_a0, buf_a1, buf_b0, buf_b1, buf_fa0, buf_fa1, buf_fb0, buf_fb1, buf_o0, buf_o1;
  pipe.InitBuffer(buf_a0, max_tile * sizeof(bfloat16_t));
  pipe.InitBuffer(buf_a1, max_tile * sizeof(bfloat16_t));
  pipe.InitBuffer(buf_b0, max_tile * sizeof(bfloat16_t));
  pipe.InitBuffer(buf_b1, max_tile * sizeof(bfloat16_t));
  pipe.InitBuffer(buf_fa0, max_tile * sizeof(float));
  pipe.InitBuffer(buf_fa1, max_tile * sizeof(float));
  pipe.InitBuffer(buf_fb0, max_tile * sizeof(float));
  pipe.InitBuffer(buf_fb1, max_tile * sizeof(float));
  pipe.InitBuffer(buf_o0, max_tile * sizeof(bfloat16_t));
  pipe.InitBuffer(buf_o1, max_tile * sizeof(bfloat16_t));
  GlobalTensor<bfloat16_t> out_gm, oth_gm;
  out_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output) + begin);
  oth_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(other) + begin);
  DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
  const uint64_t tiles = (elems + max_tile - 1) / max_tile;
  // Pre-issue MTE2 for tile 0 so MTE2(t+1), V(t), and MTE3(t-1) genuinely overlap.
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
  {
    const uint64_t n0 = ResidualTileElements(elems, max_tile);
    const DataCopyExtParams cp0{1, static_cast<uint32_t>(n0 * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPad(buf_a0.Get<bfloat16_t>(), out_gm[0], cp0, pad);
    DataCopyPad(buf_b0.Get<bfloat16_t>(), oth_gm[0], cp0, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  }
  for (uint64_t t = 0; t < tiles; ++t) {
    const uint64_t off = t * max_tile;
    const uint64_t n = ResidualTileElements(elems - off, max_tile);
    const DataCopyExtParams cp{1, static_cast<uint32_t>(n * sizeof(bfloat16_t)), 0, 0, 0};
    const bool odd = (t & 1) != 0;
    const TEventID ev = odd ? EVENT_ID1 : EVENT_ID0;
    if (t + 1 < tiles) {
      const uint64_t next_off = (t + 1) * max_tile;
      const uint64_t next_n = ResidualTileElements(elems - next_off, max_tile);
      const DataCopyExtParams next_cp{1, static_cast<uint32_t>(next_n * sizeof(bfloat16_t)), 0, 0, 0};
      const bool next_odd = ((t + 1) & 1) != 0;
      const TEventID next_ev = next_odd ? EVENT_ID1 : EVENT_ID0;
      WaitFlag<HardEvent::MTE3_MTE2>(next_ev);
      DataCopyPad((next_odd ? buf_a1 : buf_a0).Get<bfloat16_t>(), out_gm[next_off], next_cp, pad);
      DataCopyPad((next_odd ? buf_b1 : buf_b0).Get<bfloat16_t>(), oth_gm[next_off], next_cp, pad);
      SetFlag<HardEvent::MTE2_V>(next_ev);
    }
    auto a_ub = (odd ? buf_a1 : buf_a0).Get<bfloat16_t>();
    auto b_ub = (odd ? buf_b1 : buf_b0).Get<bfloat16_t>();
    auto fa_ub = (odd ? buf_fa1 : buf_fa0).Get<float>();
    auto fb_ub = (odd ? buf_fb1 : buf_fb0).Get<float>();
    auto o_ub = (odd ? buf_o1 : buf_o0).Get<bfloat16_t>();
    WaitFlag<HardEvent::MTE2_V>(ev);
    Cast(fa_ub, a_ub, RoundMode::CAST_NONE, n);
    Cast(fb_ub, b_ub, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Add(fa_ub, fa_ub, fb_ub, n);
    PipeBarrier<PIPE_V>();
    Cast(o_ub, fa_ub, RoundMode::CAST_RINT, n);
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopyPad(out_gm[off], o_ub, cp);
    SetFlag<HardEvent::MTE3_MTE2>(ev);
  }
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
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

#if defined(HMC_MX_INDEXED_BACKWARD) && defined(HMC_MX_ORDERED_SHARED_GATHER)
template <class Task>
__aicore__ inline bool CanRestoreSharedGradient(const Task &task, GM_ADDR *buffers,
                                               const __gm__ MxLaunchDescriptor *launch, uint64_t rows) {
  const uint32_t mapping = task.inputs[1].input_position;
  return launch->version == MX_INDEXED_MXFP8_BACKWARD_PUSH_VERSION && task.num_inputs == 3 &&
         launch->buffer_bytes[mapping] % sizeof(int32_t) == 0 &&
         Restore::CanGatherOrderedShared(launch, buffers, rows, task.task_split_value, task.inputs[0].input_position,
                                         mapping, task.inputs[2].input_position, task.outputs[0].input_position);
}
#endif

__aicore__ inline uint64_t RestoredRows(uint64_t routes, uint64_t top_k, uint64_t hidden, uint64_t output_bytes) {
  if (top_k == 0 || routes % top_k != 0 || output_bytes != routes / top_k * hidden * sizeof(bfloat16_t)) {
    AscendC::Trap();
    return 0;
  }
  return routes / top_k;
}

template <class Task>
__aicore__ inline void RestoreTokenGradient(const Task &task, GM_ADDR *buffers,
                                            const __gm__ MxLaunchDescriptor *launch) {
  const auto mapping = task.inputs[1].input_position;
  const auto output = task.outputs[0].input_position;
  const uint64_t hidden = launch->hidden, top_k = task.task_split_value;
  const uint64_t routes = launch->buffer_bytes[mapping] / sizeof(int32_t);
  const uint64_t rows = RestoredRows(routes, top_k, hidden, launch->buffer_bytes[output]);
  const uint64_t worker = task.task_index, workers = task.task_split_num;
  // RestoreDx stores descriptors per active lane in extra_value_1. Flat queues use one.
  const uint32_t multiplicity = task.extra_value_1;
  if (!multiplicity || workers % multiplicity || worker >= workers) {
    AscendC::Trap();
    return;
  }
  const auto part = PartitionRestoreRows(rows, worker, workers, multiplicity);
  const uint64_t first = part.first, length = part.length;
  if (length == 0) return;
  auto input = buffers[task.inputs[0].input_position];
  if (launch->reduction_span) {
#ifdef HMC_MX_INDEXED_BACKWARD
#ifdef HMC_MX_ORDERED_SHARED_GATHER
    // The original pair dependency already covers both Combine and SharedDx.
    if (CanRestoreSharedGradient(task, buffers, launch, rows)) {
      const Restore::TokenRange range{static_cast<uint32_t>(hidden), static_cast<uint32_t>(top_k),
          static_cast<uint32_t>(routes), static_cast<uint32_t>(first), static_cast<uint32_t>(length)};
      Restore::Gather<true, true>(input, buffers[mapping], buffers[task.inputs[2].input_position],
                                  buffers[output], range);
      return;
    }
#endif
    // Restore tasks can run on any AIV. Partition by logical task, never by physical core.
    UnpermuteTokensExpertOrder(input, buffers[mapping], buffers[output], rows, hidden, top_k,
                               launch->unpermute_ub_bytes, first, length, launch->reduction_span);
    if (task.num_inputs == 3) {
      const uint64_t begin = first * hidden;
      AddResidualBf16InPlace(buffers[output], buffers[task.inputs[2].input_position],
                             begin, begin + length * hidden, launch->unpermute_ub_bytes);
    }
    return;
#else
    AscendC::Trap();
#endif
  } else {
#ifdef HMC_MX_INDEXED_BACKWARD
  if (IsIndexedPush(launch->version) && Restore::Supports(hidden, top_k, routes)) {
    const Restore::TokenRange span{static_cast<uint32_t>(hidden), static_cast<uint32_t>(top_k),
        static_cast<uint32_t>(routes), static_cast<uint32_t>(first), static_cast<uint32_t>(length)};
    if (task.num_inputs == 3) {
      Restore::Gather<true>(input, buffers[mapping], buffers[task.inputs[2].input_position], buffers[output], span);
    } else {
      Restore::Gather<false>(input, buffers[mapping], nullptr, buffers[output], span);
    }
    return;
  }
#endif

    RestoreSlotOrder(input, buffers[mapping], buffers[output], hidden, top_k, routes, worker,
                     rows / workers, rows % workers);
  }
  if (task.num_inputs == 3) {
    const uint64_t begin = first * hidden;
    TransformGradient<bfloat16_t>(buffers[output], buffers[output], buffers[task.inputs[2].input_position],
                                 begin, begin + length * hidden);
  }
}
}  // namespace MulticoreMx
