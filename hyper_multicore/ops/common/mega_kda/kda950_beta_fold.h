// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_KDA950_BETA_FOLD_H_
#define HYPER_MULTICORE_KDA950_BETA_FOLD_H_

#include "common/mega_kda/kda950_outer_fwd.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && !defined(__DAV_CUBE__)
namespace MulticoreKda950 {
namespace RegDetail {

// Match A1's even/odd reduction tree. Preserve the unrounded normalized vector for its adjoint.
__simd_callee__ inline void NormalizePair(RegTensor<float> &lo, RegTensor<float> &hi,
                                          RegTensor<float> &rstd, RegTensor<float> &one,
                                          MaskReg &m, MaskReg &scalar, float epsilon) {
  RegTensor<float> a, b, x, y;
  Mul(a, lo, lo, m);
  Mul(b, hi, hi, m);
  ReduceSum(x, a, m);
  ReduceSum(y, b, m);
  Add(x, x, y, scalar);
  Adds(x, x, epsilon, scalar);
  Sqrt(x, x, scalar);
  Div(x, one, x, scalar);
  Duplicate(rstd, x, m);
  Mul(lo, lo, rstd, m);
  Mul(hi, hi, rstd, m);
}

__simd_callee__ inline void NormalizeGrad(RegTensor<float> &lo, RegTensor<float> &hi,
                                         RegTensor<float> &dlo, RegTensor<float> &dhi,
                                         RegTensor<float> &rstd, MaskReg &m, MaskReg &scalar) {
  RegTensor<float> a, b, x, y, dot;
  Mul(a, lo, dlo, m);
  Mul(b, hi, dhi, m);
  ReduceSum(x, a, m);
  ReduceSum(y, b, m);
  Add(x, x, y, scalar);
  Duplicate(dot, x, m);
  Mul(a, lo, dot, m);
  Mul(b, hi, dot, m);
  Sub(dlo, dlo, a, m);
  Sub(dhi, dhi, b, m);
  Mul(dlo, dlo, rstd, m);
  Mul(dhi, dhi, rstd, m);
}

__simd_callee__ inline void FoldScale(RegTensor<float> &logit, RegTensor<float> &root,
                                     RegTensor<float> &one, MaskReg &m, float multiplier) {
  Neg(logit, logit, m);
  FastExp(logit, logit, m);
  Adds(logit, logit, 1.0F, m);
  FastDiv(logit, one, logit, m);
  Muls(root, logit, multiplier, m);
  Adds(root, root, 1.0e-10F, m);
  Sqrt(root, root, m);
}

__simd_callee__ inline void FoldScaleGrad(RegTensor<float> &k, RegTensor<float> &v,
                                         RegTensor<float> &dk, RegTensor<float> &dv,
                                         RegTensor<float> &sigmoid, RegTensor<float> &root,
                                         RegTensor<float> &one, MaskReg &m, float multiplier) {
  RegTensor<float> sum, other;
  Mul(sum, k, dk, m);
  MulAddDst(sum, v, dv, m);
  Sub(other, one, sigmoid, m);
  Mul(other, other, sigmoid, m);
  Muls(other, other, 0.5F * multiplier, m);
  FastDiv(other, other, root, m);
  Mul(sigmoid, sum, other, m);
  Mul(dk, dk, root, m);
  Mul(dv, dv, root, m);
}

// One frame contains Q, K, V, beta and optionally the three folded gradients.
// The input rows are dead on stores. Reuse them to keep both frames in UB.
template <bool Backward>
__simd_vf__ inline void BetaFoldVf(__ubuf__ bfloat16_t *frame, uint16_t n, float eps, float multiplier) {
  constexpr uint32_t tile = 64U * 128U;
  MaskReg m = CreateMask<float, MaskPattern::ALL>();
  uint32_t count = 1U;
  MaskReg scalar = UpdateMask<float>(count);
  RegTensor<float> one;
  Duplicate(one, 1.0F, m);
  for (uint16_t r = 0; r < n; ++r) {
    __ubuf__ bfloat16_t *row = frame + r * 128U;
    RegTensor<float> q0, q1, k0, k1, v0, v1, s0, s1, z0, z1, qr, kr;
    Load128Bf16AsFp32(q0, q1, row);
    Load128Bf16AsFp32(k0, k1, row + tile);
    Load128Bf16AsFp32(v0, v1, row + 2U * tile);
    Load128Bf16AsFp32(s0, s1, row + 3U * tile);
    FoldScale(s0, z0, one, m, multiplier);
    FoldScale(s1, z1, one, m, multiplier);
    NormalizePair(q0, q1, qr, one, m, scalar, eps);
    NormalizePair(k0, k1, kr, one, m, scalar, eps);
    if constexpr (Backward) {
      RegTensor<float> dq0, dq1, dk0, dk1, dv0, dv1, kh0, kh1;
      Load128Bf16AsFp32(dq0, dq1, row + 4U * tile);
      Load128Bf16AsFp32(dk0, dk1, row + 5U * tile);
      Load128Bf16AsFp32(dv0, dv1, row + 6U * tile);
      NormalizeGrad(q0, q1, dq0, dq1, qr, m, scalar);
      Store128Fp32AsBf16(row, dq0, dq1);
      Muls(kh0, k0, 1.0F, m);
      Muls(kh1, k1, 1.0F, m);
      RoundFp32PairToBf16InReg(kh0, kh1);
      FoldScaleGrad(kh0, v0, dk0, dv0, s0, z0, one, m, multiplier);
      FoldScaleGrad(kh1, v1, dk1, dv1, s1, z1, one, m, multiplier);
      NormalizeGrad(k0, k1, dk0, dk1, kr, m, scalar);
      Store128Fp32AsBf16(row + tile, dk0, dk1);
      Store128Fp32AsBf16(row + 2U * tile, dv0, dv1);
      Store128Fp32AsBf16(row + 3U * tile, s0, s1);
    } else {
      RoundFp32PairToBf16InReg(k0, k1);
      Mul(k0, k0, z0, m);
      Mul(k1, k1, z1, m);
      Mul(v0, v0, z0, m);
      Mul(v1, v1, z1, m);
      Store128Fp32AsBf16(row, q0, q1);
      Store128Fp32AsBf16(row + tile, k0, k1);
      Store128Fp32AsBf16(row + 2U * tile, v0, v1);
    }
  }
}

}  // namespace RegDetail

template <bool Backward>
__aicore__ inline void RunBetaFold950(GM_ADDR *slots, uint32_t rows, float epsilon, float multiplier,
                                      uint32_t worker, uint32_t workers) {
  using namespace AscendC;
  constexpr uint32_t tile = 64U * 128U;
  constexpr uint32_t reads = Backward ? 7U : 4U;
  constexpr uint32_t writes = Backward ? 4U : 3U;
  const uint32_t stride = rows < 16U * workers ? 4U : (rows < 64U * workers ? 16U : 64U);
  const uint32_t first = worker * stride;
  const uint32_t step = workers * stride;
  if (first >= rows) {
    return;
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> ub;
  pipe.InitBuffer(ub, 2U * reads * tile * sizeof(bfloat16_t));
  GlobalTensor<bfloat16_t> gm[reads + writes];
  for (uint32_t j = 0; j < reads + writes; ++j) {
    gm[j].SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[j]));
  }
  TEventID ready[2], done[2], freeFrame[2];
  const uint32_t iters = (rows - first + step - 1U) / step;
  for (uint32_t s = 0; s < 2U; ++s) {
    ready[s] = pipe.AllocEventID<HardEvent::MTE2_V>();
    done[s] = pipe.AllocEventID<HardEvent::V_MTE3>();
    freeFrame[s] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
  }
  for (uint32_t i = 0; i < iters; ++i) {
    const uint32_t slot = i & 1U;
    const uint32_t offset = first + i * step;
    const uint32_t n = rows - offset < stride ? rows - offset : stride;
    const uint64_t base = static_cast<uint64_t>(offset) * 128ULL;
    auto frame = ub.GetWithOffset<bfloat16_t>(reads * tile, slot * reads * tile * sizeof(bfloat16_t));
    if (i >= 2U) {
      WaitFlag<HardEvent::MTE3_MTE2>(freeFrame[slot]);
    }
    for (uint32_t j = 0; j < reads; ++j) {
      DataCopy(frame[j * tile], gm[j][base], n * 128U);
    }
    SetFlag<HardEvent::MTE2_V>(ready[slot]);
    WaitFlag<HardEvent::MTE2_V>(ready[slot]);
    VF_CALL<RegDetail::BetaFoldVf<Backward>>(reinterpret_cast<__ubuf__ bfloat16_t *>(frame.GetPhyAddr()),
                                              static_cast<uint16_t>(n), epsilon, multiplier);
    SetFlag<HardEvent::V_MTE3>(done[slot]);
    WaitFlag<HardEvent::V_MTE3>(done[slot]);
    for (uint32_t j = 0; j < writes; ++j) {
      DataCopy(gm[j + reads][base], frame[j * tile], n * 128U);
    }
    if (i + 2U < iters) {
      SetFlag<HardEvent::MTE3_MTE2>(freeFrame[slot]);
    }
  }
  PipeBarrier<PIPE_ALL>();
  for (uint32_t s = 0; s < 2U; ++s) {
    pipe.ReleaseEventID<HardEvent::MTE2_V>(ready[s]);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(done[s]);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(freeFrame[s]);
  }
  pipe.Destroy();
}

}  // namespace MulticoreKda950
#endif
#endif  // HYPER_MULTICORE_KDA950_BETA_FOLD_H_
