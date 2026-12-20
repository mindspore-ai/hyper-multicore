// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_KDA950_OUTER_FWD_H_
#define HYPER_MULTICORE_KDA950_OUTER_FWD_H_

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && !defined(__DAV_CUBE__)
#include "arch35/fla_npu/common/kernel_utils/vector/regbase.hpp"

namespace MulticoreKda950 {

namespace RegDetail {

using namespace AscendC::MicroAPI;

constexpr static CastTrait kBf16ToFp32Zero = {
    RegLayout::ZERO,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE,
};
constexpr static CastTrait kBf16ToFp32One = {
    RegLayout::ONE,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE,
};
constexpr static CastTrait kFp32ToBf16RintZero = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr static CastTrait kFp32ToBf16RintOne = {
    RegLayout::ONE,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
inline constexpr ExpSpecificMode kFastExpMode = {
    MaskMergeMode::ZEROING,
    AscendC::ExpAlgo::PRECISION_1ULP_FTZ_TRUE,
};
inline constexpr DivSpecificMode kFastDivMode = {
    MaskMergeMode::ZEROING,
    false,
    AscendC::DivAlgo::PRECISION_1ULP_FTZ_TRUE,
};

__simd_callee__ inline void FastExp(RegTensor<float> &dst, RegTensor<float> &src, MaskReg &m) {
  Exp<float, &kFastExpMode>(dst, src, m);
}

__simd_callee__ inline void FastDiv(RegTensor<float> &dst, RegTensor<float> &src0, RegTensor<float> &src1, MaskReg &m) {
  Div<float, &kFastDivMode>(dst, src0, src1, m);
}

__simd_callee__ inline void Load128Bf16AsFp32(
    RegTensor<float> &low, RegTensor<float> &high, __ubuf__ bfloat16_t *src) {
  RegTensor<bfloat16_t> packed;
  LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(packed, src);
  MaskReg m16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  Cast<float, bfloat16_t, kBf16ToFp32Zero>(low, packed, m16);
  Cast<float, bfloat16_t, kBf16ToFp32One>(high, packed, m16);
}

__simd_callee__ inline void Load128Fp32Deinterleaved(
    RegTensor<float> &low, RegTensor<float> &high, __ubuf__ float *src) {
  LoadAlign<float, LoadDist::DIST_DINTLV_B32>(low, high, src);
}

__simd_callee__ inline void Store128Fp32AsBf16(
    __ubuf__ bfloat16_t *dst, RegTensor<float> &low, RegTensor<float> &high) {
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  MaskReg m16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  RegTensor<bfloat16_t> packed;
  Cast<bfloat16_t, float, kFp32ToBf16RintOne>(packed, high, m32);
  Cast<bfloat16_t, float, kFp32ToBf16RintZero>(packed, low, m32);
  StoreAlign(dst, packed, m16);
}

__simd_callee__ inline void RoundFp32PairToBf16InReg(
    RegTensor<float> &low, RegTensor<float> &high) {
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  MaskReg m16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
  RegTensor<bfloat16_t> packed;
  Cast<bfloat16_t, float, kFp32ToBf16RintOne>(packed, high, m32);
  Cast<bfloat16_t, float, kFp32ToBf16RintZero>(packed, low, m32);
  Cast<float, bfloat16_t, kBf16ToFp32Zero>(low, packed, m16);
  Cast<float, bfloat16_t, kBf16ToFp32One>(high, packed, m16);
}

template <typename Out>
__simd_callee__ inline void StoreConvRow(__ubuf__ Out *dst, RegTensor<float> &lo, RegTensor<float> &hi) {
  if constexpr (std::is_same_v<Out, float>) {
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst, lo, hi, mask);
  } else {
    Store128Fp32AsBf16(dst, lo, hi);
  }
}

// Register-resident 4-tap causal ShortConv1d + SiLU on Ascend 950DT SIMD-Regbase.
// Keeps all 4 tap weights (8 regs) and the 3-token sliding window (6 regs) in vector registers:
// 1 UB load + 1 UB store per 128-dim token, zero FP32 UB round-trips, exact varlen segment resets.
template <bool HAS_RESET, typename Out = bfloat16_t>
__simd_vf__ inline void ShortConvSiluRegBaseVf(
    __ubuf__ bfloat16_t *inBf,
    __ubuf__ float *wTapAll,
    __ubuf__ Out *out,
    uint16_t curT,
    uint16_t ht,
    uint16_t validHalo,
    uint32_t resetMask) {
  constexpr uint32_t D = 128U;
  const uint32_t cTile = static_cast<uint32_t>(ht) * D;
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> one;
  Duplicate(one, 1.0f, m32);

  for (uint16_t hi = 0U; hi < ht; ++hi) {
    const uint32_t hOff = static_cast<uint32_t>(hi) * D;
    __ubuf__ float *wHead = wTapAll + static_cast<uint32_t>(hi) * 512U;

    RegTensor<float> w0Lo, w0Hi, w1Lo, w1Hi, w2Lo, w2Hi, w3Lo, w3Hi;
    Load128Fp32Deinterleaved(w0Lo, w0Hi, wHead + 0U * D);
    Load128Fp32Deinterleaved(w1Lo, w1Hi, wHead + 1U * D);
    Load128Fp32Deinterleaved(w2Lo, w2Hi, wHead + 2U * D);
    Load128Fp32Deinterleaved(w3Lo, w3Hi, wHead + 3U * D);

    RegTensor<float> x0Lo, x0Hi, x1Lo, x1Hi, x2Lo, x2Hi;
    if (validHalo >= 3U) {
      Load128Bf16AsFp32(x0Lo, x0Hi, inBf + 0U * cTile + hOff);
    } else {
      Duplicate(x0Lo, 0.0f, m32);
      Duplicate(x0Hi, 0.0f, m32);
    }
    if (validHalo >= 2U) {
      Load128Bf16AsFp32(x1Lo, x1Hi, inBf + 1U * cTile + hOff);
    } else {
      Duplicate(x1Lo, 0.0f, m32);
      Duplicate(x1Hi, 0.0f, m32);
    }
    if (validHalo >= 1U) {
      Load128Bf16AsFp32(x2Lo, x2Hi, inBf + 2U * cTile + hOff);
    } else {
      Duplicate(x2Lo, 0.0f, m32);
      Duplicate(x2Hi, 0.0f, m32);
    }

    uint16_t r = 0U;
    for (; r + 1U < curT; r += 2U) {
      RegTensor<float> accALo, accAHi, accBLo, accBHi, tALo, tAHi, tBLo, tBHi;
      if constexpr (!HAS_RESET) {
        // 4-way interleaved Row A & Row B 4-tap conv FMAs (23 live regs, zero FMA stalls, zero branches)
        RegTensor<float> x3ALo, x3AHi, x3BLo, x3BHi;
        Load128Bf16AsFp32(x3ALo, x3AHi, inBf + static_cast<uint32_t>(r + 3U) * cTile + hOff);
        Load128Bf16AsFp32(x3BLo, x3BHi, inBf + static_cast<uint32_t>(r + 4U) * cTile + hOff);
        Mul(accALo, x0Lo, w0Lo, m32);        Mul(accAHi, x0Hi, w0Hi, m32);
        Mul(accBLo, x1Lo, w0Lo, m32);        Mul(accBHi, x1Hi, w0Hi, m32);
        MulAddDst(accALo, x1Lo, w1Lo, m32);  MulAddDst(accAHi, x1Hi, w1Hi, m32);
        MulAddDst(accBLo, x2Lo, w1Lo, m32);  MulAddDst(accBHi, x2Hi, w1Hi, m32);
        MulAddDst(accALo, x2Lo, w2Lo, m32);  MulAddDst(accAHi, x2Hi, w2Hi, m32);
        MulAddDst(accBLo, x3ALo, w2Lo, m32); MulAddDst(accBHi, x3AHi, w2Hi, m32);
        MulAddDst(accALo, x3ALo, w3Lo, m32); MulAddDst(accAHi, x3AHi, w3Hi, m32);
        MulAddDst(accBLo, x3BLo, w3Lo, m32); MulAddDst(accBHi, x3BHi, w3Hi, m32);
        x0Lo = x2Lo;  x0Hi = x2Hi;
        x1Lo = x3ALo; x1Hi = x3AHi;
        x2Lo = x3BLo; x2Hi = x3BHi;
      } else {
        if (r > 0U && ((resetMask >> r) & 1U) != 0U) {
          Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
          Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
          Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
        }
        {
          RegTensor<float> x3Lo, x3Hi;
          Load128Bf16AsFp32(x3Lo, x3Hi, inBf + static_cast<uint32_t>(r + 3U) * cTile + hOff);
          Mul(accALo, x0Lo, w0Lo, m32);       Mul(accAHi, x0Hi, w0Hi, m32);
          MulAddDst(accALo, x1Lo, w1Lo, m32); MulAddDst(accAHi, x1Hi, w1Hi, m32);
          MulAddDst(accALo, x2Lo, w2Lo, m32); MulAddDst(accAHi, x2Hi, w2Hi, m32);
          MulAddDst(accALo, x3Lo, w3Lo, m32); MulAddDst(accAHi, x3Hi, w3Hi, m32);
          x0Lo = x1Lo; x0Hi = x1Hi;
          x1Lo = x2Lo; x1Hi = x2Hi;
          x2Lo = x3Lo; x2Hi = x3Hi;
        }
        if (((resetMask >> (r + 1U)) & 1U) != 0U) {
          Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
          Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
          Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
        }
        {
          RegTensor<float> x3Lo, x3Hi;
          Load128Bf16AsFp32(x3Lo, x3Hi, inBf + static_cast<uint32_t>(r + 4U) * cTile + hOff);
          Mul(accBLo, x0Lo, w0Lo, m32);       Mul(accBHi, x0Hi, w0Hi, m32);
          MulAddDst(accBLo, x1Lo, w1Lo, m32); MulAddDst(accBHi, x1Hi, w1Hi, m32);
          MulAddDst(accBLo, x2Lo, w2Lo, m32); MulAddDst(accBHi, x2Hi, w2Hi, m32);
          MulAddDst(accBLo, x3Lo, w3Lo, m32); MulAddDst(accBHi, x3Hi, w3Hi, m32);
          x0Lo = x1Lo; x0Hi = x1Hi;
          x1Lo = x2Lo; x1Hi = x2Hi;
          x2Lo = x3Lo; x2Hi = x3Hi;
        }
      }

      // 4-way interleaved pure-FP32 SiLU using 1-instruction hardware vexp & vdiv
      Neg(tALo, accALo, m32);         Neg(tBLo, accBLo, m32);
      Neg(tAHi, accAHi, m32);         Neg(tBHi, accBHi, m32);
      Mins(tALo, tALo, 80.0f, m32);   Mins(tBLo, tBLo, 80.0f, m32);
      Mins(tAHi, tAHi, 80.0f, m32);   Mins(tBHi, tBHi, 80.0f, m32);
      FastExp(tALo, tALo, m32);       FastExp(tBLo, tBLo, m32);
      FastExp(tAHi, tAHi, m32);       FastExp(tBHi, tBHi, m32);
      Adds(tALo, tALo, 1.0f, m32);    Adds(tBLo, tBLo, 1.0f, m32);
      Adds(tAHi, tAHi, 1.0f, m32);    Adds(tBHi, tBHi, 1.0f, m32);
      FastDiv(tALo, one, tALo, m32);  FastDiv(tBLo, one, tBLo, m32);
      FastDiv(tAHi, one, tAHi, m32);  FastDiv(tBHi, one, tBHi, m32);
      Mul(accALo, accALo, tALo, m32); Mul(accBLo, accBLo, tBLo, m32);
      Mul(accAHi, accAHi, tAHi, m32); Mul(accBHi, accBHi, tBHi, m32);

      StoreConvRow<Out>(out + static_cast<uint32_t>(r) * cTile + hOff, accALo, accAHi);
      StoreConvRow<Out>(out + static_cast<uint32_t>(r + 1U) * cTile + hOff, accBLo, accBHi);
    }
    if (r < curT) {
      if constexpr (HAS_RESET) {
        if (r > 0U && ((resetMask >> r) & 1U) != 0U) {
          Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
          Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
          Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
        }
      }

      RegTensor<float> x3Lo, x3Hi;
      Load128Bf16AsFp32(x3Lo, x3Hi, inBf + static_cast<uint32_t>(r + 3U) * cTile + hOff);

      RegTensor<float> accLo, accHi, tLo, tHi;
      Mul(accLo, x0Lo, w0Lo, m32);       Mul(accHi, x0Hi, w0Hi, m32);
      MulAddDst(accLo, x1Lo, w1Lo, m32); MulAddDst(accHi, x1Hi, w1Hi, m32);
      MulAddDst(accLo, x2Lo, w2Lo, m32); MulAddDst(accHi, x2Hi, w2Hi, m32);
      MulAddDst(accLo, x3Lo, w3Lo, m32); MulAddDst(accHi, x3Hi, w3Hi, m32);

      Neg(tLo, accLo, m32);         Neg(tHi, accHi, m32);
      Mins(tLo, tLo, 80.0f, m32);   Mins(tHi, tHi, 80.0f, m32);
      FastExp(tLo, tLo, m32);       FastExp(tHi, tHi, m32);
      Adds(tLo, tLo, 1.0f, m32);    Adds(tHi, tHi, 1.0f, m32);
      FastDiv(tLo, one, tLo, m32);  FastDiv(tHi, one, tHi, m32);
      Mul(accLo, accLo, tLo, m32);  Mul(accHi, accHi, tHi, m32);

      StoreConvRow<Out>(out + static_cast<uint32_t>(r) * cTile + hOff, accLo, accHi);
    }
  }
}

// Register-resident GatedRMSNorm on Ascend 950DT SIMD-Regbase.
// Keeps o_norm_weight in registers across all curR rows (up to 128 rows = 32 KiB tile),
// eliminates all intermediate FP32 UB scratch, and computes exact RMSNorm + Sigmoid Gate in registers.
__simd_vf__ inline void GatedRmsNormRegBaseVf(
    __ubuf__ bfloat16_t *oBf,
    __ubuf__ bfloat16_t *gBf,
    __ubuf__ bfloat16_t *wNormBf,
    __ubuf__ bfloat16_t *outBf,
    __ubuf__ float *rmsVec,
    uint16_t curR,
    float normEps) {
  constexpr uint32_t D = 128U;
  constexpr float invD = 1.0f / 128.0f;
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  uint32_t scalarCount = 1U;
  MaskReg scalarMask = UpdateMask<float>(scalarCount);

  RegTensor<float> wLo, wHi, one;
  Load128Bf16AsFp32(wLo, wHi, wNormBf);
  Duplicate(one, 1.0f, m32);

  uint16_t row = 0U;
  for (; row + 1U < curR; row += 2U) {
    const uint32_t offA = static_cast<uint32_t>(row) * D;
    const uint32_t offB = static_cast<uint32_t>(row + 1U) * D;
    RegTensor<float> oALo, oAHi, oBLo, oBHi;
    RegTensor<float> gALo, gAHi, gBLo, gBHi;
    Load128Bf16AsFp32(oALo, oAHi, oBf + offA);
    Load128Bf16AsFp32(oBLo, oBHi, oBf + offB);
    Load128Bf16AsFp32(gALo, gAHi, gBf + offA);
    Load128Bf16AsFp32(gBLo, gBHi, gBf + offB);

    RegTensor<float> sqALo, sqBLo;
    RegTensor<float> sumA, sumB, rstdA, rstdB;
    Mul(sqALo, oALo, oALo, m32);
    Mul(sqBLo, oBLo, oBLo, m32);
    MulAddDst(sqALo, oAHi, oAHi, m32);
    MulAddDst(sqBLo, oBHi, oBHi, m32);
    ReduceSum(sumA, sqALo, m32);
    ReduceSum(sumB, sqBLo, m32);

    // Overlap sigmoid gate Exp/Div while scalar Sqrt/Div finishes
    Neg(gALo, gALo, m32);
    Neg(gBLo, gBLo, m32);
    Neg(gAHi, gAHi, m32);
    Neg(gBHi, gBHi, m32);
    Muls(sumA, sumA, invD, scalarMask);
    Muls(sumB, sumB, invD, scalarMask);
    Mins(gALo, gALo, 80.0f, m32);
    Mins(gBLo, gBLo, 80.0f, m32);
    Mins(gAHi, gAHi, 80.0f, m32);
    Mins(gBHi, gBHi, 80.0f, m32);
    Adds(sumA, sumA, normEps, scalarMask);
    Adds(sumB, sumB, normEps, scalarMask);
    Sqrt(sumA, sumA, scalarMask);
    Sqrt(sumB, sumB, scalarMask);
    FastExp(gALo, gALo, m32);
    FastExp(gBLo, gBLo, m32);
    FastExp(gAHi, gAHi, m32);
    FastExp(gBHi, gBHi, m32);
    FastDiv(sumA, one, sumA, scalarMask);
    FastDiv(sumB, one, sumB, scalarMask);
    Adds(gALo, gALo, 1.0f, m32);
    Adds(gBLo, gBLo, 1.0f, m32);
    Adds(gAHi, gAHi, 1.0f, m32);
    Adds(gBHi, gBHi, 1.0f, m32);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rmsVec + row, sumA, scalarMask);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rmsVec + row + 1U, sumB, scalarMask);
    Duplicate(rstdA, sumA, m32);
    Duplicate(rstdB, sumB, m32);
    FastDiv(gALo, one, gALo, m32);
    FastDiv(gBLo, one, gBLo, m32);
    FastDiv(gAHi, one, gAHi, m32);
    FastDiv(gBHi, one, gBHi, m32);

    // Pure-FP32 RMSNorm * Sigmoid Gate -> single final BF16 store
    Mul(oALo, oALo, rstdA, m32);
    Mul(oBLo, oBLo, rstdB, m32);
    Mul(oAHi, oAHi, rstdA, m32);
    Mul(oBHi, oBHi, rstdB, m32);
    Mul(oALo, oALo, wLo, m32);
    Mul(oBLo, oBLo, wLo, m32);
    Mul(oAHi, oAHi, wHi, m32);
    Mul(oBHi, oBHi, wHi, m32);
    Mul(oALo, oALo, gALo, m32);
    Mul(oBLo, oBLo, gBLo, m32);
    Mul(oAHi, oAHi, gAHi, m32);
    Mul(oBHi, oBHi, gBHi, m32);
    Store128Fp32AsBf16(outBf + offA, oALo, oAHi);
    Store128Fp32AsBf16(outBf + offB, oBLo, oBHi);
  }
  if (row < curR) {
    const uint32_t off = static_cast<uint32_t>(row) * D;
    RegTensor<float> oLo, oHi, gLo, gHi;
    Load128Bf16AsFp32(oLo, oHi, oBf + off);
    Load128Bf16AsFp32(gLo, gHi, gBf + off);

    RegTensor<float> sqLo, sqHi, sumLo, rstdVec;
    Mul(sqLo, oLo, oLo, m32);
    Mul(sqHi, oHi, oHi, m32);
    Add(sqLo, sqLo, sqHi, m32);
    ReduceSum(sumLo, sqLo, m32);
    Muls(sumLo, sumLo, invD, scalarMask);
    Adds(sumLo, sumLo, normEps, scalarMask);
    Sqrt(sumLo, sumLo, scalarMask);
    FastDiv(sumLo, one, sumLo, scalarMask);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rmsVec + row, sumLo, scalarMask);
    Duplicate(rstdVec, sumLo, m32);

    Neg(gLo, gLo, m32);
    Neg(gHi, gHi, m32);
    Mins(gLo, gLo, 80.0f, m32);
    Mins(gHi, gHi, 80.0f, m32);
    FastExp(gLo, gLo, m32);
    FastExp(gHi, gHi, m32);
    Adds(gLo, gLo, 1.0f, m32);
    Adds(gHi, gHi, 1.0f, m32);
    FastDiv(gLo, one, gLo, m32);
    FastDiv(gHi, one, gHi, m32);

    Mul(oLo, oLo, rstdVec, m32);
    Mul(oHi, oHi, rstdVec, m32);
    Mul(oLo, oLo, wLo, m32);
    Mul(oHi, oHi, wHi, m32);
    Mul(oLo, oLo, gLo, m32);
    Mul(oHi, oHi, gHi, m32);
    Store128Fp32AsBf16(outBf + off, oLo, oHi);
  }
}

}  // namespace RegDetail

__aicore__ inline uint32_t FindSegmentStart950(const __gm__ int64_t *cuSeqlens,
                                               uint32_t seqNum, uint32_t tok) {
  uint32_t lo = 0U;
  uint32_t hi = seqNum;
  while (lo + 1U < hi) {
    const uint32_t mid = (lo + hi) >> 1U;
    if (static_cast<uint32_t>(cuSeqlens[mid]) <= tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return static_cast<uint32_t>(cuSeqlens[lo]);
}

__aicore__ inline void ComputeVarlenHaloAndResetMask950(
    const __gm__ int64_t *cuGm, uint32_t seqNum, uint32_t rStart, uint32_t curT,
    bool isVarLen, bool hasConvState, bool hasConvAddr,
    uint16_t &validHalo, uint32_t &resetMask) {
  resetMask = 0U;
  if (!isVarLen || cuGm == nullptr) {
    validHalo = (rStart >= 3U || (hasConvState && hasConvAddr)) ? 3U : 0U;
    return;
  }
  // Find segment index containing rStart
  uint32_t lo = 0U;
  uint32_t hi = seqNum;
  while (lo + 1U < hi) {
    const uint32_t mid = (lo + hi) >> 1U;
    if (static_cast<uint32_t>(cuGm[mid]) <= rStart) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const uint32_t segStart = static_cast<uint32_t>(cuGm[lo]);
  const uint32_t dist = rStart - segStart;
  if (dist >= 3U) {
    validHalo = 3U;
  } else if (segStart == 0U && hasConvState && hasConvAddr) {
    validHalo = 3U;
  } else {
    validHalo = static_cast<uint16_t>(dist);
  }
  const uint32_t rEnd = rStart + curT;
  for (uint32_t s = lo + 1U; s < seqNum; ++s) {
    const uint32_t cut = static_cast<uint32_t>(cuGm[s]);
    if (cut >= rEnd) {
      break;
    }
    if (cut > rStart) {
      resetMask |= (1U << (cut - rStart));
    }
  }
}

__aicore__ inline void IssueShortConvLoad950(
    AscendC::LocalTensor<bfloat16_t> dstBuf,
    GM_ADDR *srcAddrs, GM_ADDR convStateInAddr,
    uint32_t taskIdx, uint32_t numRowBlocks, uint32_t numHeadGroups,
    uint32_t headOffset, uint32_t totalHeads, uint32_t S, uint32_t HT,
    bool hasConvState, uint16_t rowBlocks32B, uint16_t htBlocks32B, uint16_t htTokStride32B,
    AscendC::TEventID evM2V) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  constexpr uint32_t BT = 32U;
  const uint32_t rb = taskIdx % numRowBlocks;
  const uint32_t tmpIdx = taskIdx / numRowBlocks;
  const uint32_t hg = tmpIdx % numHeadGroups;
  const uint32_t which = tmpIdx / numHeadGroups;
  const uint32_t hBase = headOffset + hg * HT;
  const uint32_t rStart = rb * BT;
  const uint32_t curT = (S - rStart < BT) ? (S - rStart) : BT;
  __gm__ bfloat16_t *srcBase = reinterpret_cast<__gm__ bfloat16_t *>(srcAddrs[which]);

  if (rStart >= 3U) {
    GlobalTensor<bfloat16_t> sGm;
    sGm.SetGlobalBuffer(
        srcBase + static_cast<uint64_t>(rStart - 3U) * totalHeads * D + static_cast<uint64_t>(hBase) * D,
        static_cast<uint64_t>(curT + 3U) * totalHeads * D);
    sGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyParams p{static_cast<uint16_t>(curT + 3U), htBlocks32B, htTokStride32B, static_cast<uint16_t>(0U)};
    AscendC::DataCopy(dstBuf, sGm, p);
  } else {
    if (hasConvState && convStateInAddr != nullptr) {
      DataCopyParams cLoadP{static_cast<uint16_t>(3U), rowBlocks32B, static_cast<uint16_t>(0U),
                            static_cast<uint16_t>((HT - 1U) * rowBlocks32B)};
      for (uint32_t hi = 0U; hi < HT; ++hi) {
        GlobalTensor<bfloat16_t> cGm;
        cGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(convStateInAddr) +
            ((static_cast<uint64_t>(hBase + hi) * 3ULL + which) * 3ULL) * D,
            3U * D);
        AscendC::DataCopy(dstBuf[hi * D], cGm, cLoadP);
      }
    }
    GlobalTensor<bfloat16_t> sGm;
    sGm.SetGlobalBuffer(
        srcBase + static_cast<uint64_t>(hBase) * D,
        static_cast<uint64_t>(curT) * totalHeads * D);
    sGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyParams p{static_cast<uint16_t>(curT), htBlocks32B, htTokStride32B, static_cast<uint16_t>(0U)};
    AscendC::DataCopy(dstBuf[3U * HT * D], sGm, p);
  }
  SetFlag<HardEvent::MTE2_V>(evM2V);
}

// High-throughput zero-transpose BSND/TND ShortConv1d(4-tap) + SiLU using 950DT SIMD-Regbase VF.
__aicore__ __attribute__((noinline)) void RunKda950ShortConvSiluAiv(
    GM_ADDR qInAddr, GM_ADDR kInAddr, GM_ADDR vInAddr,
    GM_ADDR wConvQAddr, GM_ADDR wConvKAddr, GM_ADDR wConvVAddr,
    GM_ADDR cuSeqlensAddr,
    GM_ADDR convStateInAddr, GM_ADDR finalConvOutAddr,
    GM_ADDR qConvOutAddr, GM_ADDR kConvOutAddr, GM_ADDR vConvOutAddr,
    uint32_t headOffset, uint32_t headCount, uint32_t totalHeads,
    uint32_t S, uint32_t seqNum, bool isVarLen,
    bool hasConvState, bool storeFinalConv,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || headCount == 0U || S == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t BT = 32U;
  constexpr uint32_t WIN = BT + 3U;  // 35 rows
  constexpr uint32_t MAX_HT = 4U;
  constexpr uint32_t MAX_C = MAX_HT * D;
  const uint32_t HT = ((headCount & 3U) == 0U && (totalHeads & 3U) == 0U) ? 4U : 1U;
  const uint32_t cTile = HT * D;
  const uint16_t rowBlocks32B = static_cast<uint16_t>((D * sizeof(bfloat16_t)) / 32U);  // 8
  const uint16_t htBlocks32B = static_cast<uint16_t>(HT * rowBlocks32B);                // 32 or 8
  const uint16_t htTokStride32B = static_cast<uint16_t>((totalHeads - HT) * rowBlocks32B);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // Compact UB layout (~154 KiB): zero FP32 tile buffers; all compute stays in SIMD-Regbase registers!
  const uint32_t uInBf0   = 0U;                     // 35 * 512 * 2B = 35840B -> 36864B
  const uint32_t uInBf1   = uInBf0   + 36864U;      // 36864B
  const uint32_t uOutBf0  = uInBf1   + 36864U;      // 32 * 512 * 2B = 32768B
  const uint32_t uOutBf1  = uOutBf0  + 32768U;      // 32768B
  const uint32_t uWTapFp  = uOutBf1  + 32768U;      // 4 * 4 * 128 * 4B = 8192B
  const uint32_t uWrawBf  = uWTapFp  + 8192U;       // 4 * 512 * 2B = 4096B
  const uint32_t uWrawFp  = uWrawBf  + 4096U;       // 512 * 4B = 2048B
  const uint32_t uGatherO = uWrawFp  + 2048U;       // 128 * 4B = 512B
  pipe.InitBuffer(buf, uGatherO + 512U + 512U);

  auto inBf0    = buf.GetWithOffset<bfloat16_t>(WIN * MAX_C, uInBf0);
  auto inBf1    = buf.GetWithOffset<bfloat16_t>(WIN * MAX_C, uInBf1);
  auto outBf0   = buf.GetWithOffset<bfloat16_t>(BT * MAX_C, uOutBf0);
  auto outBf1   = buf.GetWithOffset<bfloat16_t>(BT * MAX_C, uOutBf1);
  auto wTapAll  = buf.GetWithOffset<float>(MAX_HT * 512U, uWTapFp);
  auto wRawBf   = buf.GetWithOffset<bfloat16_t>(MAX_HT * 512U, uWrawBf);
  auto wRawFp   = buf.GetWithOffset<float>(512U, uWrawFp);
  auto gatherOf = buf.GetWithOffset<uint32_t>(D, uGatherO);

  for (uint32_t i = 0U; i < D; ++i) {
    gatherOf.SetValue(i, i * 4U * sizeof(float));
  }
  PipeBarrier<PIPE_ALL>();

  const __gm__ int64_t *cuGm = isVarLen ? reinterpret_cast<const __gm__ int64_t *>(cuSeqlensAddr) : nullptr;
  GM_ADDR srcAddrs[3] = {qInAddr, kInAddr, vInAddr};
  GM_ADDR wAddrs[3]   = {wConvQAddr, wConvKAddr, wConvVAddr};
  GM_ADDR dstAddrs[3] = {qConvOutAddr, kConvOutAddr, vConvOutAddr};

  const uint32_t numHeadGroups = headCount / HT;
  const uint32_t numRowBlocks = (S + BT - 1U) / BT;
  const uint32_t totalConvTasks = 3U * numHeadGroups * numRowBlocks;
  const uint32_t basePerW = totalConvTasks / logicalWorkers;
  const uint32_t remW = totalConvTasks % logicalWorkers;
  const uint32_t taskBegin = logicalWorker * basePerW + (logicalWorker < remW ? logicalWorker : remW);
  const uint32_t myTasks = basePerW + (logicalWorker < remW ? 1U : 0U);

  if (myTasks > 0U) {
    TEventID evInM2V[2]  = {pipe.AllocEventID<HardEvent::MTE2_V>(), pipe.AllocEventID<HardEvent::MTE2_V>()};
    TEventID evInVM2[2]  = {pipe.AllocEventID<HardEvent::V_MTE2>(), pipe.AllocEventID<HardEvent::V_MTE2>()};
    TEventID evOutVM3[2] = {pipe.AllocEventID<HardEvent::V_MTE3>(), pipe.AllocEventID<HardEvent::V_MTE3>()};
    TEventID evOutM3V[2] = {pipe.AllocEventID<HardEvent::MTE3_V>(), pipe.AllocEventID<HardEvent::MTE3_V>()};

    SetFlag<HardEvent::V_MTE2>(evInVM2[0]);
    SetFlag<HardEvent::V_MTE2>(evInVM2[1]);
    SetFlag<HardEvent::MTE3_V>(evOutM3V[0]);
    SetFlag<HardEvent::MTE3_V>(evOutM3V[1]);

    WaitFlag<HardEvent::V_MTE2>(evInVM2[0]);
    IssueShortConvLoad950(inBf0, srcAddrs, convStateInAddr, taskBegin, numRowBlocks, numHeadGroups,
                          headOffset, totalHeads, S, HT, hasConvState, rowBlocks32B, htBlocks32B,
                          htTokStride32B, evInM2V[0]);

    uint32_t cachedWhich = 3U;
    uint32_t cachedHg = 0xFFFFFFFFU;

    for (uint32_t idx = 0U; idx < myTasks; ++idx) {
      const uint32_t task = taskBegin + idx;
      const uint32_t curSlot = idx & 1U;
      const uint32_t nextSlot = curSlot ^ 1U;

      const uint32_t rb = task % numRowBlocks;
      const uint32_t tmpIdx = task / numRowBlocks;
      const uint32_t hg = tmpIdx % numHeadGroups;
      const uint32_t which = tmpIdx / numHeadGroups;
      const uint32_t hBase = headOffset + hg * HT;
      const uint32_t rStart = rb * BT;
      const uint32_t curT = (S - rStart < BT) ? (S - rStart) : BT;

      if (idx + 1U < myTasks) {
        WaitFlag<HardEvent::V_MTE2>(evInVM2[nextSlot]);
        IssueShortConvLoad950((nextSlot == 0U) ? inBf0 : inBf1, srcAddrs, convStateInAddr, task + 1U,
                              numRowBlocks, numHeadGroups, headOffset, totalHeads, S, HT, hasConvState,
                              rowBlocks32B, htBlocks32B, htTokStride32B, evInM2V[nextSlot]);
      }

      if (which != cachedWhich || hg != cachedHg) {
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<bfloat16_t> wGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wAddrs[which]) +
                            static_cast<uint64_t>(hBase) * D * 4ULL, cTile * 4U);
        AscendC::DataCopy(wRawBf, wGm, cTile * 4U);
        TEventID evW = pipe.AllocEventID<HardEvent::MTE2_V>();
        SetFlag<HardEvent::MTE2_V>(evW);
        WaitFlag<HardEvent::MTE2_V>(evW);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(evW);
        for (uint32_t hi = 0U; hi < HT; ++hi) {
          AscendC::Cast(wRawFp, wRawBf[hi * 512U], AscendC::RoundMode::CAST_NONE, D * 4U);
          AscendC::PipeBarrier<PIPE_V>();
          for (uint32_t tap = 0U; tap < 4U; ++tap) {
            AscendC::Gather(wTapAll[hi * 512U + tap * D], wRawFp, gatherOf, tap * sizeof(float), D);
          }
          AscendC::PipeBarrier<PIPE_V>();
        }
        cachedWhich = which;
        cachedHg = hg;
      }

      uint16_t validHalo = 3U;
      uint32_t resetMask = 0U;
      ComputeVarlenHaloAndResetMask950(
          cuGm, seqNum, rStart, curT, isVarLen, hasConvState, convStateInAddr != nullptr,
          validHalo, resetMask);

      auto inBfCur = (curSlot == 0U) ? inBf0 : inBf1;
      auto outBfCur = (curSlot == 0U) ? outBf0 : outBf1;

      WaitFlag<HardEvent::MTE2_V>(evInM2V[curSlot]);
      WaitFlag<HardEvent::MTE3_V>(evOutM3V[curSlot]);

      if (storeFinalConv && finalConvOutAddr != nullptr && (rStart + curT == S)) {
        PipeBarrier<PIPE_ALL>();
        for (uint32_t hi = 0U; hi < HT; ++hi) {
          const uint32_t h = hBase + hi;
          GlobalTensor<bfloat16_t> fcGm;
          fcGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ bfloat16_t *>(finalConvOutAddr) +
              ((static_cast<uint64_t>(h) * 3ULL + which) * 3ULL) * D,
              3U * D);
          for (uint32_t k = 0U; k < 3U; ++k) {
            const uint32_t rowIdx = curT + k;
            AscendC::DataCopy(fcGm[k * D], inBfCur[rowIdx * cTile + hi * D], D);
          }
        }
        PipeBarrier<PIPE_ALL>();
      }

      if (resetMask == 0U) {
        VF_CALL<RegDetail::ShortConvSiluRegBaseVf<false>>(
            reinterpret_cast<__ubuf__ bfloat16_t *>(inBfCur.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(wTapAll.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t *>(outBfCur.GetPhyAddr()),
            static_cast<uint16_t>(curT),
            static_cast<uint16_t>(HT),
            validHalo,
            0U);
      } else {
        VF_CALL<RegDetail::ShortConvSiluRegBaseVf<true>>(
            reinterpret_cast<__ubuf__ bfloat16_t *>(inBfCur.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(wTapAll.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t *>(outBfCur.GetPhyAddr()),
            static_cast<uint16_t>(curT),
            static_cast<uint16_t>(HT),
            validHalo,
            resetMask);
      }

      SetFlag<HardEvent::V_MTE2>(evInVM2[curSlot]);
      SetFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);
      WaitFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);

      GlobalTensor<bfloat16_t> dGm;
      dGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ bfloat16_t *>(dstAddrs[which]) +
          static_cast<uint64_t>(rStart) * totalHeads * D + static_cast<uint64_t>(hBase) * D,
          static_cast<uint64_t>(curT) * totalHeads * D);
      AscendC::DataCopyParams outP{static_cast<uint16_t>(curT), htBlocks32B, static_cast<uint16_t>(0U), htTokStride32B};
      AscendC::DataCopy(dGm, outBfCur, outP);
      SetFlag<HardEvent::MTE3_V>(evOutM3V[curSlot]);
    }

    WaitFlag<HardEvent::V_MTE2>(evInVM2[0]);
    WaitFlag<HardEvent::V_MTE2>(evInVM2[1]);
    WaitFlag<HardEvent::MTE3_V>(evOutM3V[0]);
    WaitFlag<HardEvent::MTE3_V>(evOutM3V[1]);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(evInM2V[0]);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(evInM2V[1]);
    pipe.ReleaseEventID<HardEvent::V_MTE2>(evInVM2[0]);
    pipe.ReleaseEventID<HardEvent::V_MTE2>(evInVM2[1]);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[0]);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[1]);
    pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[0]);
    pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[1]);
  }

  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

__aicore__ inline void DecodeRmsNormTask950(
    uint32_t task, bool fullWidth, uint32_t rBegin, uint32_t rCount,
    uint32_t headOffset, uint32_t headCount, uint32_t totalHeads,
    uint32_t hTile, uint32_t numHTiles, uint32_t tTile,
    uint32_t &tStart, uint32_t &curT, uint32_t &hStart, uint32_t &curH,
    uint32_t &curR, uint64_t &flatRow) {
  constexpr uint32_t RMAX = 128U;
  if (fullWidth) {
    const uint64_t totalFlat = static_cast<uint64_t>(rCount) * totalHeads;
    flatRow = static_cast<uint64_t>(task) * RMAX;
    curR = static_cast<uint32_t>((totalFlat - flatRow < RMAX) ? (totalFlat - flatRow) : RMAX);
    tStart = 0U; curT = 0U; hStart = 0U; curH = 0U;
  } else {
    const uint32_t ht = task % numHTiles;
    const uint32_t tb = task / numHTiles;
    hStart = headOffset + ht * hTile;
    curH = (headOffset + headCount - hStart < hTile) ? (headOffset + headCount - hStart) : hTile;
    tStart = rBegin + tb * tTile;
    curT = (rBegin + rCount - tStart < tTile) ? (rBegin + rCount - tStart) : tTile;
    curR = curT * curH;
    flatRow = 0ULL;
  }
}

__aicore__ inline void IssueRmsNormLoad950(
    uint32_t task, bool fullWidth, uint32_t rBegin, uint32_t rCount,
    uint32_t headOffset, uint32_t headCount, uint32_t totalHeads,
    uint32_t hTile, uint32_t numHTiles, uint32_t tTile, uint16_t rowBlocks32B,
    __gm__ bfloat16_t *oSrcBase, __gm__ bfloat16_t *gSrcBase,
    AscendC::LocalTensor<bfloat16_t> oBf, AscendC::LocalTensor<bfloat16_t> gBf,
    AscendC::TEventID evM2V) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  uint32_t tStart, curT, hStart, curH, curR;
  uint64_t flatRow;
  DecodeRmsNormTask950(task, fullWidth, rBegin, rCount, headOffset, headCount, totalHeads,
                       hTile, numHTiles, tTile, tStart, curT, hStart, curH, curR, flatRow);
  if (fullWidth) {
    const uint64_t elemOff = (static_cast<uint64_t>(rBegin) * totalHeads + flatRow) * D;
    GlobalTensor<bfloat16_t> oGm, gGm;
    oGm.SetGlobalBuffer(oSrcBase + elemOff, curR * D);
    gGm.SetGlobalBuffer(gSrcBase + elemOff, curR * D);
    oGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    AscendC::DataCopy(oBf, oGm, curR * D);
    AscendC::DataCopy(gBf, gGm, curR * D);
  } else {
    const uint64_t elemOff = (static_cast<uint64_t>(tStart) * totalHeads + hStart) * D;
    const uint16_t burstBlocks = static_cast<uint16_t>(curH * rowBlocks32B);
    const uint16_t gapBlocks = static_cast<uint16_t>((totalHeads - curH) * rowBlocks32B);
    GlobalTensor<bfloat16_t> oGm, gGm;
    oGm.SetGlobalBuffer(oSrcBase + elemOff, static_cast<uint64_t>(curT) * totalHeads * D);
    gGm.SetGlobalBuffer(gSrcBase + elemOff, static_cast<uint64_t>(curT) * totalHeads * D);
    oGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyParams p{static_cast<uint16_t>(curT), burstBlocks, gapBlocks, static_cast<uint16_t>(0U)};
    AscendC::DataCopy(oBf, oGm, p);
    AscendC::DataCopy(gBf, gGm, p);
  }
  SetFlag<HardEvent::MTE2_V>(evM2V);
}

// High-throughput zero-transpose BSND/TND GatedRMSNorm using 950DT SIMD-Regbase VF (RMAX=128, 32 KiB bursts).
__aicore__ __attribute__((noinline)) void RunKda950GatedRmsNormAiv(
    GM_ADDR oCoreAddr, GM_ADDR gOutAddr, GM_ADDR oNormWeightAddr,
    GM_ADDR outAddr, GM_ADDR oRstdAddr,
    uint32_t headOffset, uint32_t headCount, uint32_t totalHeads,
    uint32_t S, float normEps,
    uint32_t rowStart, uint32_t rowCount,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || headCount == 0U || S == 0U) {
    return;
  }
  const uint32_t rBegin = rowStart;
  const uint32_t rCount = (rowCount == 0U || rBegin + rowCount > S) ? (S > rBegin ? S - rBegin : 0U) : rowCount;
  if (rCount == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t RMAX = 128U;
  const uint16_t rowBlocks32B = static_cast<uint16_t>((D * sizeof(bfloat16_t)) / 32U);  // 8

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // Compact UB layout (~198 KiB): 128-row (32 KiB) Ping-Pong buffers, zero FP32 tile scratch!
  const uint32_t uWNorm   = 0U;                           // 512B
  const uint32_t uOBf0    = uWNorm   + 512U;              // 32768B
  const uint32_t uOBf1    = uOBf0    + 32768U;            // 32768B
  const uint32_t uGBf0    = uOBf1    + 32768U;            // 32768B
  const uint32_t uGBf1    = uGBf0    + 32768U;            // 32768B
  const uint32_t uOutBf0  = uGBf1    + 32768U;            // 32768B
  const uint32_t uOutBf1  = uOutBf0  + 32768U;            // 32768B
  const uint32_t uRms0    = uOutBf1  + 32768U;            // 512B
  const uint32_t uRms1    = uRms0    + 512U;              // 512B
  pipe.InitBuffer(buf, uRms1 + 512U + 512U);

  auto wNormBf  = buf.GetWithOffset<bfloat16_t>(D, uWNorm);
  auto oBf0     = buf.GetWithOffset<bfloat16_t>(RMAX * D, uOBf0);
  auto oBf1     = buf.GetWithOffset<bfloat16_t>(RMAX * D, uOBf1);
  auto gBf0     = buf.GetWithOffset<bfloat16_t>(RMAX * D, uGBf0);
  auto gBf1     = buf.GetWithOffset<bfloat16_t>(RMAX * D, uGBf1);
  auto outBf0   = buf.GetWithOffset<bfloat16_t>(RMAX * D, uOutBf0);
  auto outBf1   = buf.GetWithOffset<bfloat16_t>(RMAX * D, uOutBf1);
  auto rmsVec0  = buf.GetWithOffset<float>(RMAX, uRms0);
  auto rmsVec1  = buf.GetWithOffset<float>(RMAX, uRms1);

  AscendC::GlobalTensor<bfloat16_t> wGm;
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(oNormWeightAddr), D);
  AscendC::DataCopy(wNormBf, wGm, D);
  AscendC::PipeBarrier<PIPE_ALL>();

  __gm__ bfloat16_t *oSrcBase = reinterpret_cast<__gm__ bfloat16_t *>(oCoreAddr);
  __gm__ bfloat16_t *gSrcBase = reinterpret_cast<__gm__ bfloat16_t *>(gOutAddr);
  __gm__ bfloat16_t *outBase  = reinterpret_cast<__gm__ bfloat16_t *>(outAddr);
  __gm__ float *rstdBase = (oRstdAddr != nullptr) ? reinterpret_cast<__gm__ float *>(oRstdAddr) : nullptr;

  const bool fullWidth = (headOffset == 0U && headCount == totalHeads);
  const uint32_t hTile = fullWidth ? 1U : (headCount <= RMAX ? headCount : RMAX);
  const uint32_t numHTiles = fullWidth ? 1U : ((headCount + hTile - 1U) / hTile);
  const bool needAlignedRstdRow = (rstdBase != nullptr) && !fullWidth && ((hTile & 7U) != 0U);
  const uint32_t tTile = fullWidth ? 1U : (needAlignedRstdRow ? 1U : (RMAX / hTile));
  const uint32_t totalTasks = fullWidth
      ? ((rCount * totalHeads + RMAX - 1U) / RMAX)
      : (numHTiles * ((rCount + tTile - 1U) / tTile));

  const uint32_t basePerW = totalTasks / logicalWorkers;
  const uint32_t remW = totalTasks % logicalWorkers;
  const uint32_t taskBegin = logicalWorker * basePerW + (logicalWorker < remW ? logicalWorker : remW);
  const uint32_t myTasks = basePerW + (logicalWorker < remW ? 1U : 0U);

  if (myTasks > 0U) {
    TEventID evInM2V[2]  = {pipe.AllocEventID<HardEvent::MTE2_V>(), pipe.AllocEventID<HardEvent::MTE2_V>()};
    TEventID evInVM2[2]  = {pipe.AllocEventID<HardEvent::V_MTE2>(), pipe.AllocEventID<HardEvent::V_MTE2>()};
    TEventID evOutVM3[2] = {pipe.AllocEventID<HardEvent::V_MTE3>(), pipe.AllocEventID<HardEvent::V_MTE3>()};
    TEventID evOutM3V[2] = {pipe.AllocEventID<HardEvent::MTE3_V>(), pipe.AllocEventID<HardEvent::MTE3_V>()};

    SetFlag<HardEvent::V_MTE2>(evInVM2[0]);
    SetFlag<HardEvent::V_MTE2>(evInVM2[1]);
    SetFlag<HardEvent::MTE3_V>(evOutM3V[0]);
    SetFlag<HardEvent::MTE3_V>(evOutM3V[1]);

    WaitFlag<HardEvent::V_MTE2>(evInVM2[0]);
    IssueRmsNormLoad950(taskBegin, fullWidth, rBegin, rCount, headOffset, headCount, totalHeads,
                        hTile, numHTiles, tTile, rowBlocks32B, oSrcBase, gSrcBase,
                        oBf0, gBf0, evInM2V[0]);

    for (uint32_t idx = 0U; idx < myTasks; ++idx) {
      const uint32_t task = taskBegin + idx;
      const uint32_t curSlot = idx & 1U;
      const uint32_t nextSlot = curSlot ^ 1U;

      if (idx + 1U < myTasks) {
        WaitFlag<HardEvent::V_MTE2>(evInVM2[nextSlot]);
        IssueRmsNormLoad950(task + 1U, fullWidth, rBegin, rCount, headOffset, headCount, totalHeads,
                            hTile, numHTiles, tTile, rowBlocks32B, oSrcBase, gSrcBase,
                            (nextSlot == 0U) ? oBf0 : oBf1, (nextSlot == 0U) ? gBf0 : gBf1,
                            evInM2V[nextSlot]);
      }

      uint32_t tStart, curT, hStart, curH, curR;
      uint64_t flatRow;
      DecodeRmsNormTask950(task, fullWidth, rBegin, rCount, headOffset, headCount, totalHeads,
                           hTile, numHTiles, tTile, tStart, curT, hStart, curH, curR, flatRow);

      auto oBf = (curSlot == 0U) ? oBf0 : oBf1;
      auto gBf = (curSlot == 0U) ? gBf0 : gBf1;
      auto outBf = (curSlot == 0U) ? outBf0 : outBf1;
      auto rmsVec = (curSlot == 0U) ? rmsVec0 : rmsVec1;

      WaitFlag<HardEvent::MTE2_V>(evInM2V[curSlot]);
      WaitFlag<HardEvent::MTE3_V>(evOutM3V[curSlot]);

      VF_CALL<RegDetail::GatedRmsNormRegBaseVf>(
          reinterpret_cast<__ubuf__ bfloat16_t *>(oBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(gBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(wNormBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(outBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ float *>(rmsVec.GetPhyAddr()),
          static_cast<uint16_t>(curR),
          normEps);

      SetFlag<HardEvent::V_MTE2>(evInVM2[curSlot]);
      SetFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);
      WaitFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);

      if (fullWidth) {
        const uint64_t rowOff = static_cast<uint64_t>(rBegin) * totalHeads + flatRow;
        AscendC::GlobalTensor<bfloat16_t> dGm;
        dGm.SetGlobalBuffer(outBase + rowOff * D, curR * D);
        AscendC::DataCopy(dGm, outBf, curR * D);
        if (rstdBase != nullptr) {
          AscendC::GlobalTensor<float> rGm;
          rGm.SetGlobalBuffer(rstdBase + rowOff, curR);
          AscendC::DataCopyExtParams rExt{1U, static_cast<uint32_t>(curR * sizeof(float)), 0U, 0U, 0U};
          AscendC::DataCopyPad(rGm, rmsVec, rExt);
        }
      } else {
        const uint64_t elemOff = (static_cast<uint64_t>(tStart) * totalHeads + hStart) * D;
        const uint16_t burstBlocks = static_cast<uint16_t>(curH * rowBlocks32B);
        const uint16_t gapBlocks = static_cast<uint16_t>((totalHeads - curH) * rowBlocks32B);
        AscendC::GlobalTensor<bfloat16_t> dGm;
        dGm.SetGlobalBuffer(outBase + elemOff, static_cast<uint64_t>(curT) * totalHeads * D);
        AscendC::DataCopyParams outP{static_cast<uint16_t>(curT), burstBlocks, static_cast<uint16_t>(0U), gapBlocks};
        AscendC::DataCopy(dGm, outBf, outP);
        if (rstdBase != nullptr) {
          AscendC::GlobalTensor<float> rGm;
          rGm.SetGlobalBuffer(rstdBase + static_cast<uint64_t>(tStart) * totalHeads + hStart,
                              static_cast<uint64_t>(curT) * totalHeads);
          const uint32_t dstGapBytes = (curT == 1U) ? 0U : static_cast<uint32_t>((totalHeads - curH) * sizeof(float));
          AscendC::DataCopyExtParams rExt{static_cast<uint16_t>(curT), static_cast<uint32_t>(curH * sizeof(float)),
                                          0U, dstGapBytes, 0U};
          AscendC::DataCopyPad(rGm, rmsVec, rExt);
        }
      }
      SetFlag<HardEvent::MTE3_V>(evOutM3V[curSlot]);
    }

    WaitFlag<HardEvent::V_MTE2>(evInVM2[0]);
    WaitFlag<HardEvent::V_MTE2>(evInVM2[1]);
    WaitFlag<HardEvent::MTE3_V>(evOutM3V[0]);
    WaitFlag<HardEvent::MTE3_V>(evOutM3V[1]);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(evInM2V[0]);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(evInM2V[1]);
    pipe.ReleaseEventID<HardEvent::V_MTE2>(evInVM2[0]);
    pipe.ReleaseEventID<HardEvent::V_MTE2>(evInVM2[1]);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[0]);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[1]);
    pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[0]);
    pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[1]);
  }

  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

}  // namespace MulticoreKda950

#endif  // __NPU_ARCH__ == 3510 && !__DAV_CUBE__

#endif  // HYPER_MULTICORE_KDA950_OUTER_FWD_H_
