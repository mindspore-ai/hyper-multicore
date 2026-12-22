// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/mega_kda/kda950_outer_bwd.h"

namespace MulticoreKda950 {
namespace RegDetail {

// The stateful ABI uses FP32 history. Match the four separate products and
// additions and the BF16 preactivation used by MlpCausalConv1dBwd.
template <bool BWD>
__simd_vf__ inline void StateConvVf(
    __ubuf__ float *x, __ubuf__ float *w, __ubuf__ float *dy, __ubuf__ float *out,
    __ubuf__ float *dw, uint16_t rows, uint16_t extended) {
  constexpr uint32_t D = 128U;
  MaskReg m = CreateMask<float, MaskPattern::ALL>();
  MaskReg mb = CreateMask<bfloat16_t, MaskPattern::ALL>();
  for (uint16_t side = 0; side < 2U; ++side) {
    const uint32_t c = side * 64U;
    RegTensor<float> w0, w1, w2, w3, x0, x1, x2, x3, dw0, dw1, dw2, dw3, one, zero;
    LoadAlign(w0, w + c);
    LoadAlign(w1, w + c + D);
    LoadAlign(w2, w + c + 2U * D);
    LoadAlign(w3, w + c + 3U * D);
    LoadAlign(x0, x + c);
    LoadAlign(x1, x + c + D);
    LoadAlign(x2, x + c + 2U * D);
    Duplicate(one, 1.0f, m);
    Duplicate(zero, 0.0f, m);
    RegTensor<float> acc0, acc1, acc2;
    if constexpr (BWD) {
      LoadAlign(dw0, dw + c);
      LoadAlign(dw1, dw + c + D);
      LoadAlign(dw2, dw + c + 2U * D);
      LoadAlign(dw3, dw + c + 3U * D);
      acc0 = zero;
      acc1 = zero;
      acc2 = zero;
    }
    for (uint16_t i = 0; i < extended; ++i) {
      const uint32_t off = i * D + c;
      RegTensor<float> z, tmp, sig;
      LoadAlign(x3, x + off + 3U * D);
      Mul(z, x0, w0, m);
      Mul(tmp, x1, w1, m); Add(z, z, tmp, m);
      Mul(tmp, x2, w2, m); Add(z, z, tmp, m);
      Mul(tmp, x3, w3, m); Add(z, z, tmp, m);
      if constexpr (BWD) {
        RegTensor<bfloat16_t> rounded;
        Cast<bfloat16_t, float, kFp32ToBf16RintOne>(rounded, z, m);
        Cast<float, bfloat16_t, kBf16ToFp32One>(z, rounded, mb);
      }
      Neg(tmp, z, m);
      FastExp(tmp, tmp, m);
      Adds(tmp, tmp, 1.0f, m);
      FastDiv(sig, one, tmp, m);
      if constexpr (BWD) {
        RegTensor<float> dz, grad, dx;
        LoadAlign(grad, dy + off);
        Sub(tmp, one, sig, m);
        Mul(tmp, tmp, z, m);
        Adds(tmp, tmp, 1.0f, m);
        Mul(tmp, tmp, sig, m);
        Mul(dz, grad, tmp, m);
        // Only the owned rows contribute to dW. Up to three lookahead
        // rows complete dX without any cross-tile updates.
        if (i < rows) {
          Mul(tmp, dz, x0, m); Add(dw0, dw0, tmp, m);
          Mul(tmp, dz, x1, m); Add(dw1, dw1, tmp, m);
          Mul(tmp, dz, x2, m); Add(dw2, dw2, tmp, m);
          Mul(tmp, dz, x3, m); Add(dw3, dw3, tmp, m);
        }
        Mul(tmp, dz, w0, m); Add(dx, acc0, tmp, m);
        StoreAlign(out + off, dx, m);
        Mul(tmp, dz, w1, m); Add(acc0, acc1, tmp, m);
        Mul(tmp, dz, w2, m); Add(acc1, acc2, tmp, m);
        Mul(acc2, dz, w3, m);
      } else {
        Mul(tmp, z, sig, m);
        StoreAlign(out + off, tmp, m);
      }
      x0 = x1;
      x1 = x2;
      x2 = x3;
    }
    if constexpr (BWD) {
      const uint32_t end = extended * D + c;
      StoreAlign(out + end, acc0, m);
      StoreAlign(out + end + D, acc1, m);
      StoreAlign(out + end + 2U * D, acc2, m);
      StoreAlign(dw + c, dw0, m);
      StoreAlign(dw + c + D, dw1, m);
      StoreAlign(dw + c + 2U * D, dw2, m);
      StoreAlign(dw + c + 3U * D, dw3, m);
    }
  }
}
}  // namespace RegDetail

// One worker owns a (Q/K/V, head) pair for the entire local shard. Backward
// receives a private copy of [N,3,4,H*128] and replaces each consumed prefix
// with its FP32 gradient. No token partition can race another on that buffer.
template <bool BWD>
__aicore__ __attribute__((noinline)) void RunKda950StateConvAiv(
    GM_ADDR *inputs, const Kda950SubtaskRecord &rec, const Kda950ShortConvTiling &t,
    uint32_t worker, uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  constexpr uint32_t BT = 64U;
  // Three prefix rows and up to three rows of lookahead for dX.
  constexpr uint32_t tileElements = (BT + 6U) * D;
  if (worker >= 3U * t.headCount || workers == 0U) return;
  const uint32_t width = t.totalHeads * D;
  const uint32_t past = static_cast<uint32_t>(rec.extra_u64[5]);
  const auto *cu = reinterpret_cast<__gm__ int64_t *>(inputs[BWD ? 9 : 6]);
  auto *history = reinterpret_cast<__gm__ float *>(inputs[BWD ? 26 : 12]);
  if (past > 3U || cu == nullptr || history == nullptr || (past && inputs[BWD ? 25 : 7] == nullptr)) {
    AscendC::Trap();
    return;
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  constexpr uint32_t tileBytes = tileElements * (3U * sizeof(float) + sizeof(bfloat16_t));
  constexpr uint32_t weightBytes = 4U * D * (3U * sizeof(float) + 2U * sizeof(uint32_t));
  pipe.InitBuffer(buf, tileBytes + weightBytes);
  uint32_t offset = 0;
  auto x = TakeSuffixBuffer<float>(buf, offset, tileElements);
  auto y = TakeSuffixBuffer<float>(buf, offset, tileElements);
  auto dy = TakeSuffixBuffer<float>(buf, offset, tileElements);
  auto bf = TakeSuffixBuffer<bfloat16_t>(buf, offset, tileElements);
  auto w = TakeSuffixBuffer<float>(buf, offset, 4U * D);
  auto dw = TakeSuffixBuffer<float>(buf, offset, 4U * D);
  auto raw = TakeSuffixBuffer<float>(buf, offset, 4U * D);
  auto inverse = TakeSuffixBuffer<uint32_t>(buf, offset, 4U * D);
  auto gather = TakeSuffixBuffer<uint32_t>(buf, offset, 4U * D);
  for (uint32_t i = 0; i < 4U * D; ++i) {
    if constexpr (BWD) inverse.SetValue(i, (i % 4U * D + i / 4U) * sizeof(float));
    gather.SetValue(i, ((i % D) * 4U + i / D) * sizeof(float));
  }
  PipeBarrier<PIPE_ALL>();
  GlobalTensor<bfloat16_t> gm;
  GlobalTensor<float> state;
  for (uint32_t task = worker; task < 3U * t.headCount; task += workers) {
    const uint32_t which = task / t.headCount;
    const uint32_t h = t.headOffset + task % t.headCount;
    const uint32_t ch = h * D;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inputs[(BWD ? 6 : 3) + which]) + ch * 4U);
    DataCopy(bf, gm, 4U * D);
    PipeBarrier<PIPE_ALL>();
    Cast(raw, bf, RoundMode::CAST_NONE, 4U * D);
    Duplicate(dw, 0.0f, 4U * D);
    PipeBarrier<PIPE_V>();
    Gather(w, raw, gather, 0U, 4U * D);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t doc = 0; doc < t.seqNum; ++doc) {
      const uint32_t start = static_cast<uint32_t>(cu[doc]);
      const uint32_t end = static_cast<uint32_t>(cu[doc + 1U]);
      state.SetGlobalBuffer(history + ((static_cast<uint64_t>(doc) * 3U + which) * 4U) * width + ch);
      const uint32_t prefix = doc == 0U ? past : 0U;
      for (uint32_t row = start; row < end; row += BT) {
        const uint32_t remaining = end - row;
        const uint32_t rows = remaining < BT ? remaining : BT;
        const uint32_t ext = BWD ? (remaining < BT + 3U ? remaining : BT + 3U) : rows;
        const uint32_t left = row == start ? 3U : 0U;
        if (left) {
          // The first slot is padding. Earlier tokens on a CP peer displace
          // the oldest history entries, including a split after just 1 or 2.
          for (uint32_t i = 0; i < 3U - prefix; ++i) {
            DataCopy(x[i * D], state[(1U + prefix + i) * width], D);
          }
          if (prefix) {
            auto *halo = reinterpret_cast<__gm__ bfloat16_t *>(inputs[BWD ? 25 : 7]);
            gm.SetGlobalBuffer(halo + ((h * 3U + which) * 3U + 3U - prefix) * D);
            DataCopy(bf, gm, prefix * D);
            PipeBarrier<PIPE_ALL>();
            Cast(x[(3U - prefix) * D], bf, RoundMode::CAST_NONE, prefix * D);
            PipeBarrier<PIPE_ALL>();
          }
        }
        const uint64_t pos = static_cast<uint64_t>(row) * width + ch;
        const uint16_t gap = static_cast<uint16_t>((width - D) / 16U);
        const uint16_t count = static_cast<uint16_t>(ext + 3U - left);
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inputs[which]) + pos - (3U - left) * width);
        DataCopy(bf, gm, DataCopyParams{count, 8, gap, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(x[left * D], bf, RoundMode::CAST_NONE, count * D);
        PipeBarrier<PIPE_ALL>();
        if constexpr (BWD) {
          gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inputs[3U + which]) + pos);
          DataCopy(bf, gm, DataCopyParams{static_cast<uint16_t>(ext), 8, gap, 0});
          PipeBarrier<PIPE_ALL>();
          Cast(dy, bf, RoundMode::CAST_NONE, ext * D);
          PipeBarrier<PIPE_V>();
        }
        VF_CALL<RegDetail::StateConvVf<BWD>>(
            reinterpret_cast<__ubuf__ float *>(x.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(w.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(dy.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(y.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(dw.GetPhyAddr()),
            static_cast<uint16_t>(rows), static_cast<uint16_t>(ext));
        PipeBarrier<PIPE_V>();
        Cast(bf, y[BWD ? 3U * D : 0U], RoundMode::CAST_RINT, rows * D);
        PipeBarrier<PIPE_ALL>();
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inputs[(BWD ? 10 : 9) + which]) + pos);
        DataCopy(gm, bf, DataCopyParams{static_cast<uint16_t>(rows), 8, 0, gap});
        if constexpr (BWD) {
          if (left) {
            Duplicate(raw, 0.0f, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(state, raw, D);
            for (uint32_t i = 0; i < 3U; ++i) DataCopy(state[(1U + i) * width], y[i * D], D);
          }
        }
        PipeBarrier<PIPE_ALL>();
      }
    }
    if constexpr (BWD) {
      Gather(raw, dw, inverse, 0U, 4U * D);
      PipeBarrier<PIPE_V>();
      Cast(bf, raw, RoundMode::CAST_RINT, 4U * D);
      PipeBarrier<PIPE_ALL>();
      gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inputs[13U + which]) + ch * 4U);
      DataCopy(gm, bf, 4U * D);
      PipeBarrier<PIPE_ALL>();
    }
  }
  pipe.Destroy();
}
}  // namespace MulticoreKda950
