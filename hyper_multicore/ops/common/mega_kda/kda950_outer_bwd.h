// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_KDA950_OUTER_BWD_H_
#define HYPER_MULTICORE_KDA950_OUTER_BWD_H_

#include <cstdint>
#include "kernel_operator.h"
#include "common/mega_kda/kda950_launch_descriptor.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && !defined(__DAV_CUBE__)
#include "common/mega_kda/kda950_outer_fwd.h"

namespace MulticoreKda950 {

namespace RegDetail {

using namespace AscendC::MicroAPI;

__simd_callee__ inline void Store128Fp32Interleaved(
    __ubuf__ float *dst, RegTensor<float> &low, RegTensor<float> &high) {
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst, low, high, m32);
}

// Register-resident 2-row interleaved GatedRMSNorm backward on Ascend 950DT SIMD-Regbase.
// Exact projection term uses rstd^3: d_o = u * rstd - o * (mean(u * o) * rstd^3).
// Accumulates d_w in registers across the tile and writes once to dwAccFp[128].
__simd_vf__ inline void GatedRmsNormBwdRegBaseVf(
    __ubuf__ bfloat16_t *dOutBf,
    __ubuf__ bfloat16_t *oBf,
    __ubuf__ bfloat16_t *gBf,
    __ubuf__ bfloat16_t *wNormBf,
    __ubuf__ float *rstdVec,
    __ubuf__ bfloat16_t *dOBf,
    __ubuf__ bfloat16_t *dGBf,
    __ubuf__ float *dwAccFp,
    uint16_t curR) {
  constexpr uint32_t D = 128U;
  constexpr float invD = 1.0f / 128.0f;
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  uint32_t scalarCount = 1U;
  MaskReg scalarMask = UpdateMask<float>(scalarCount);

  RegTensor<float> wLo, wHi, dwLo, dwHi, one;
  Load128Bf16AsFp32(wLo, wHi, wNormBf);
  Load128Fp32Deinterleaved(dwLo, dwHi, dwAccFp);
  Duplicate(one, 1.0f, m32);

  uint16_t row = 0U;
  for (; row + 1U < curR; row += 2U) {
    const uint32_t offA = static_cast<uint32_t>(row) * D;
    const uint32_t offB = static_cast<uint32_t>(row + 1U) * D;
    RegTensor<float> dyALo, dyAHi, dyBLo, dyBHi;
    RegTensor<float> gALo, gAHi, gBLo, gBHi;
    Load128Bf16AsFp32(dyALo, dyAHi, dOutBf + offA);
    Load128Bf16AsFp32(dyBLo, dyBHi, dOutBf + offB);
    Load128Bf16AsFp32(gALo, gAHi, gBf + offA);
    Load128Bf16AsFp32(gBLo, gBHi, gBf + offB);

    // Interleaved sigmoid(g) for rows A & B using 1-instruction hardware vexp & vdiv
    Neg(gALo, gALo, m32); Neg(gBLo, gBLo, m32);
    Neg(gAHi, gAHi, m32); Neg(gBHi, gBHi, m32);
    Mins(gALo, gALo, 80.0f, m32); Mins(gBLo, gBLo, 80.0f, m32);
    Mins(gAHi, gAHi, 80.0f, m32); Mins(gBHi, gBHi, 80.0f, m32);
    FastExp(gALo, gALo, m32); FastExp(gBLo, gBLo, m32);
    FastExp(gAHi, gAHi, m32); FastExp(gBHi, gBHi, m32);
    Adds(gALo, gALo, 1.0f, m32); Adds(gBLo, gBLo, 1.0f, m32);
    Adds(gAHi, gAHi, 1.0f, m32); Adds(gBHi, gBHi, 1.0f, m32);
    FastDiv(gALo, one, gALo, m32); FastDiv(gBLo, one, gBLo, m32);
    FastDiv(gAHi, one, gAHi, m32); FastDiv(gBHi, one, gBHi, m32);

    // Row A: d_norm, d_w, d_g, d_o (FMA-accelerated)
    {
      RegTensor<float> oLo, oHi, rstdBrc, ohLo, ohHi, dnLo, dnHi, tmpLo, tmpHi, dgLo, dgHi;
      Load128Bf16AsFp32(oLo, oHi, oBf + offA);
      DataCopy<float, LoadDist::DIST_BRC_B32>(rstdBrc, rstdVec + row);
      Mul(ohLo, oLo, rstdBrc, m32);    Mul(ohHi, oHi, rstdBrc, m32);
      Mul(dnLo, dyALo, gALo, m32);     Mul(dnHi, dyAHi, gAHi, m32);
      MulAddDst(dwLo, dnLo, ohLo, m32); MulAddDst(dwHi, dnHi, ohHi, m32);

      Sub(dgLo, one, gALo, m32);    Sub(dgHi, one, gAHi, m32);
      Mul(dgLo, dgLo, dnLo, m32);   Mul(dgHi, dgHi, dnHi, m32);
      Mul(tmpLo, ohLo, wLo, m32);   Mul(tmpHi, ohHi, wHi, m32);
      Mul(dgLo, dgLo, tmpLo, m32);  Mul(dgHi, dgHi, tmpHi, m32);
      Store128Fp32AsBf16(dGBf + offA, dgLo, dgHi);

      Mul(dnLo, dnLo, wLo, m32);    Mul(dnHi, dnHi, wHi, m32);
      Mul(tmpLo, dnLo, oLo, m32);
      MulAddDst(tmpLo, dnHi, oHi, m32);
      RegTensor<float> sumLo, sumHi, coeffBrc;
      ReduceSum(sumLo, tmpLo, m32);
      Muls(sumLo, sumLo, invD, scalarMask);
      Mul(sumHi, rstdBrc, rstdBrc, scalarMask);
      Mul(sumHi, sumHi, rstdBrc, scalarMask);
      Mul(sumLo, sumLo, sumHi, scalarMask);
      Duplicate(coeffBrc, sumLo, m32);

      Mul(dnLo, dnLo, rstdBrc, m32); Mul(dnHi, dnHi, rstdBrc, m32);
      Mul(oLo, oLo, coeffBrc, m32);  Mul(oHi, oHi, coeffBrc, m32);
      Sub(dnLo, dnLo, oLo, m32);     Sub(dnHi, dnHi, oHi, m32);
      Store128Fp32AsBf16(dOBf + offA, dnLo, dnHi);
    }
    // Row B: d_norm, d_w, d_g, d_o (FMA-accelerated)
    {
      RegTensor<float> oLo, oHi, rstdBrc, ohLo, ohHi, dnLo, dnHi, tmpLo, tmpHi, dgLo, dgHi;
      Load128Bf16AsFp32(oLo, oHi, oBf + offB);
      DataCopy<float, LoadDist::DIST_BRC_B32>(rstdBrc, rstdVec + row + 1U);
      Mul(ohLo, oLo, rstdBrc, m32);    Mul(ohHi, oHi, rstdBrc, m32);
      Mul(dnLo, dyBLo, gBLo, m32);     Mul(dnHi, dyBHi, gBHi, m32);
      MulAddDst(dwLo, dnLo, ohLo, m32); MulAddDst(dwHi, dnHi, ohHi, m32);

      Sub(dgLo, one, gBLo, m32);    Sub(dgHi, one, gBHi, m32);
      Mul(dgLo, dgLo, dnLo, m32);   Mul(dgHi, dgHi, dnHi, m32);
      Mul(tmpLo, ohLo, wLo, m32);   Mul(tmpHi, ohHi, wHi, m32);
      Mul(dgLo, dgLo, tmpLo, m32);  Mul(dgHi, dgHi, tmpHi, m32);
      Store128Fp32AsBf16(dGBf + offB, dgLo, dgHi);

      Mul(dnLo, dnLo, wLo, m32);    Mul(dnHi, dnHi, wHi, m32);
      Mul(tmpLo, dnLo, oLo, m32);
      MulAddDst(tmpLo, dnHi, oHi, m32);
      RegTensor<float> sumLo, sumHi, coeffBrc;
      ReduceSum(sumLo, tmpLo, m32);
      Muls(sumLo, sumLo, invD, scalarMask);
      Mul(sumHi, rstdBrc, rstdBrc, scalarMask);
      Mul(sumHi, sumHi, rstdBrc, scalarMask);
      Mul(sumLo, sumLo, sumHi, scalarMask);
      Duplicate(coeffBrc, sumLo, m32);

      Mul(dnLo, dnLo, rstdBrc, m32); Mul(dnHi, dnHi, rstdBrc, m32);
      Mul(oLo, oLo, coeffBrc, m32);  Mul(oHi, oHi, coeffBrc, m32);
      Sub(dnLo, dnLo, oLo, m32);     Sub(dnHi, dnHi, oHi, m32);
      Store128Fp32AsBf16(dOBf + offB, dnLo, dnHi);
    }
  }
  if (row < curR) {
    const uint32_t off = static_cast<uint32_t>(row) * D;
    RegTensor<float> dyLo, dyHi, oLo, oHi, gLo, gHi, rstdBrc;
    Load128Bf16AsFp32(dyLo, dyHi, dOutBf + off);
    Load128Bf16AsFp32(oLo, oHi, oBf + off);
    Load128Bf16AsFp32(gLo, gHi, gBf + off);
    DataCopy<float, LoadDist::DIST_BRC_B32>(rstdBrc, rstdVec + row);

    RegTensor<float> sLo, sHi, tmpLo, tmpHi;
    Neg(sLo, gLo, m32); Neg(sHi, gHi, m32);
    Mins(sLo, sLo, 80.0f, m32); Mins(sHi, sHi, 80.0f, m32);
    FastExp(sLo, sLo, m32); FastExp(sHi, sHi, m32);
    Adds(sLo, sLo, 1.0f, m32); Adds(sHi, sHi, 1.0f, m32);
    FastDiv(sLo, one, sLo, m32); FastDiv(sHi, one, sHi, m32);

    RegTensor<float> ohLo, ohHi, dnLo, dnHi, dgLo, dgHi;
    Mul(ohLo, oLo, rstdBrc, m32); Mul(ohHi, oHi, rstdBrc, m32);
    Mul(dnLo, dyLo, sLo, m32);    Mul(dnHi, dyHi, sHi, m32);
    Mul(tmpLo, dnLo, ohLo, m32);  Mul(tmpHi, dnHi, ohHi, m32);
    Add(dwLo, dwLo, tmpLo, m32);  Add(dwHi, dwHi, tmpHi, m32);

    Sub(dgLo, one, sLo, m32);     Sub(dgHi, one, sHi, m32);
    Mul(dgLo, dgLo, dnLo, m32);   Mul(dgHi, dgHi, dnHi, m32);
    Mul(tmpLo, ohLo, wLo, m32);   Mul(tmpHi, ohHi, wHi, m32);
    Mul(dgLo, dgLo, tmpLo, m32);  Mul(dgHi, dgHi, tmpHi, m32);
    Store128Fp32AsBf16(dGBf + off, dgLo, dgHi);

    Mul(dnLo, dnLo, wLo, m32);    Mul(dnHi, dnHi, wHi, m32);
    Mul(tmpLo, dnLo, oLo, m32);   Mul(tmpHi, dnHi, oHi, m32);
    Add(tmpLo, tmpLo, tmpHi, m32);
    RegTensor<float> sumLo, sumHi, coeffBrc;
    ReduceSum(sumLo, tmpLo, m32);
    Muls(sumLo, sumLo, invD, scalarMask);
    Mul(sumHi, rstdBrc, rstdBrc, scalarMask);
    Mul(sumHi, sumHi, rstdBrc, scalarMask);
    Mul(sumLo, sumLo, sumHi, scalarMask);
    Duplicate(coeffBrc, sumLo, m32);

    Mul(dnLo, dnLo, rstdBrc, m32); Mul(dnHi, dnHi, rstdBrc, m32);
    Mul(oLo, oLo, coeffBrc, m32);  Mul(oHi, oHi, coeffBrc, m32);
    Sub(dnLo, dnLo, oLo, m32);     Sub(dnHi, dnHi, oHi, m32);
    Store128Fp32AsBf16(dOBf + off, dnLo, dnHi);
  }

  Store128Fp32Interleaved(dwAccFp, dwLo, dwHi);
}

// High-throughput zero-spill 4-tap causal ShortConv1d + SiLU backward (HT=4 coalesced, BT<=28).
// Split into three compact single-head __simd_vf__ passes (each well under Ascend 950 scbzi +/-511 range):
//   Pass 1A: w0..w3 + x0..x2 resident -> compute dzFp[0..totalValidExt-1] (hardware FMA)
//   Pass 1B: dw0..dw3 + x0..x2 resident -> accumulate dw0..dw3 over r=0..curT-1 (hardware FMA)
//   Pass 2 : w0..w3 + reverse sliding window d1..d3 -> compute dx[curT-1..0] (hardware FMA)
template <bool HAS_RESET>
__simd_vf__ inline void ShortConvSiluBwdPass1AHeadVf(
    __ubuf__ bfloat16_t *xBf,
    __ubuf__ bfloat16_t *dyBf,
    __ubuf__ float *wTap,
    __ubuf__ float *dzFp,
    uint16_t totalValidExt,
    uint32_t cTile,
    uint32_t hOff,
    uint16_t validHalo,
    uint32_t resetMask) {
  constexpr uint32_t D = 128U;
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> one;
  Duplicate(one, 1.0f, m32);
  RegTensor<float> w0Lo, w0Hi, w1Lo, w1Hi, w2Lo, w2Hi, w3Lo, w3Hi;
  Load128Fp32Deinterleaved(w0Lo, w0Hi, wTap + 0U * D);
  Load128Fp32Deinterleaved(w1Lo, w1Hi, wTap + 1U * D);
  Load128Fp32Deinterleaved(w2Lo, w2Hi, wTap + 2U * D);
  Load128Fp32Deinterleaved(w3Lo, w3Hi, wTap + 3U * D);

  RegTensor<float> x0Lo, x0Hi, x1Lo, x1Hi, x2Lo, x2Hi;
  if (validHalo >= 3U) {
    Load128Bf16AsFp32(x0Lo, x0Hi, xBf + 0U * cTile + hOff);
  } else {
    Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
  }
  if (validHalo >= 2U) {
    Load128Bf16AsFp32(x1Lo, x1Hi, xBf + 1U * cTile + hOff);
  } else {
    Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
  }
  if (validHalo >= 1U) {
    Load128Bf16AsFp32(x2Lo, x2Hi, xBf + 2U * cTile + hOff);
  } else {
    Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
  }

  uint16_t r = 0U;
  for (; r + 1U < totalValidExt; r += 2U) {
    RegTensor<float> zALo, zAHi, zBLo, zBHi, sALo, sAHi, sBLo, sBHi;
    if constexpr (!HAS_RESET) {
      // 4-way interleaved Row A & Row B conv FMAs (23 live regs, zero FMA stalls, zero UB spill)
      RegTensor<float> x3ALo, x3AHi, x3BLo, x3BHi;
      Load128Bf16AsFp32(x3ALo, x3AHi, xBf + static_cast<uint32_t>(r + 3U) * cTile + hOff);
      Load128Bf16AsFp32(x3BLo, x3BHi, xBf + static_cast<uint32_t>(r + 4U) * cTile + hOff);
      Mul(zALo, x0Lo, w0Lo, m32);        Mul(zAHi, x0Hi, w0Hi, m32);
      Mul(zBLo, x1Lo, w0Lo, m32);        Mul(zBHi, x1Hi, w0Hi, m32);
      MulAddDst(zALo, x1Lo, w1Lo, m32);  MulAddDst(zAHi, x1Hi, w1Hi, m32);
      MulAddDst(zBLo, x2Lo, w1Lo, m32);  MulAddDst(zBHi, x2Hi, w1Hi, m32);
      MulAddDst(zALo, x2Lo, w2Lo, m32);  MulAddDst(zAHi, x2Hi, w2Hi, m32);
      MulAddDst(zBLo, x3ALo, w2Lo, m32); MulAddDst(zBHi, x3AHi, w2Hi, m32);
      MulAddDst(zALo, x3ALo, w3Lo, m32); MulAddDst(zAHi, x3AHi, w3Hi, m32);
      MulAddDst(zBLo, x3BLo, w3Lo, m32); MulAddDst(zBHi, x3BHi, w3Hi, m32);
      x0Lo = x2Lo;  x0Hi = x2Hi;
      x1Lo = x3ALo; x1Hi = x3AHi;
      x2Lo = x3BLo; x2Hi = x3BHi;
    } else {
      if (((resetMask >> r) & 1U) != 0U) {
        Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
        Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
        Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
      }
      {
        RegTensor<float> x3Lo, x3Hi;
        Load128Bf16AsFp32(x3Lo, x3Hi, xBf + static_cast<uint32_t>(r + 3U) * cTile + hOff);
        Mul(zALo, x0Lo, w0Lo, m32);       Mul(zAHi, x0Hi, w0Hi, m32);
        MulAddDst(zALo, x1Lo, w1Lo, m32); MulAddDst(zAHi, x1Hi, w1Hi, m32);
        MulAddDst(zALo, x2Lo, w2Lo, m32); MulAddDst(zAHi, x2Hi, w2Hi, m32);
        MulAddDst(zALo, x3Lo, w3Lo, m32); MulAddDst(zAHi, x3Hi, w3Hi, m32);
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
        Load128Bf16AsFp32(x3Lo, x3Hi, xBf + static_cast<uint32_t>(r + 4U) * cTile + hOff);
        Mul(zBLo, x0Lo, w0Lo, m32);       Mul(zBHi, x0Hi, w0Hi, m32);
        MulAddDst(zBLo, x1Lo, w1Lo, m32); MulAddDst(zBHi, x1Hi, w1Hi, m32);
        MulAddDst(zBLo, x2Lo, w2Lo, m32); MulAddDst(zBHi, x2Hi, w2Hi, m32);
        MulAddDst(zBLo, x3Lo, w3Lo, m32); MulAddDst(zBHi, x3Hi, w3Hi, m32);
        x0Lo = x1Lo; x0Hi = x1Hi;
        x1Lo = x2Lo; x1Hi = x2Hi;
        x2Lo = x3Lo; x2Hi = x3Hi;
      }
    }

    // 4-way interleaved sigmoid(z) (1-instruction hardware vexp & vdiv)
    Neg(sALo, zALo, m32);         Neg(sBLo, zBLo, m32);
    Neg(sAHi, zAHi, m32);         Neg(sBHi, zBHi, m32);
    Mins(sALo, sALo, 80.0f, m32); Mins(sBLo, sBLo, 80.0f, m32);
    Mins(sAHi, sAHi, 80.0f, m32); Mins(sBHi, sBHi, 80.0f, m32);
    FastExp(sALo, sALo, m32);     FastExp(sBLo, sBLo, m32);
    FastExp(sAHi, sAHi, m32);     FastExp(sBHi, sBHi, m32);
    Adds(sALo, sALo, 1.0f, m32);  Adds(sBLo, sBLo, 1.0f, m32);
    Adds(sAHi, sAHi, 1.0f, m32);  Adds(sBHi, sBHi, 1.0f, m32);
    FastDiv(sALo, one, sALo, m32); FastDiv(sBLo, one, sBLo, m32);
    FastDiv(sAHi, one, sAHi, m32); FastDiv(sBHi, one, sBHi, m32);

    // Zero-spill silu'(z) = s * (1 + z - z * s) using only 2 temp regs (peak 23 live regs!)
    {
      RegTensor<float> tLo, tHi;
      Mul(tLo, zALo, sALo, m32);  Mul(tHi, zAHi, sAHi, m32);
      Sub(zALo, zALo, tLo, m32);  Sub(zAHi, zAHi, tHi, m32);
      Adds(zALo, zALo, 1.0f, m32); Adds(zAHi, zAHi, 1.0f, m32);
      Mul(sALo, sALo, zALo, m32); Mul(sAHi, sAHi, zAHi, m32);

      Mul(tLo, zBLo, sBLo, m32);  Mul(tHi, zBHi, sBHi, m32);
      Sub(zBLo, zBLo, tLo, m32);  Sub(zBHi, zBHi, tHi, m32);
      Adds(zBLo, zBLo, 1.0f, m32); Adds(zBHi, zBHi, 1.0f, m32);
      Mul(sBLo, sBLo, zBLo, m32); Mul(sBHi, sBHi, zBHi, m32);
    }

    Load128Bf16AsFp32(zALo, zAHi, dyBf + static_cast<uint32_t>(r) * cTile + hOff);
    Load128Bf16AsFp32(zBLo, zBHi, dyBf + static_cast<uint32_t>(r + 1U) * cTile + hOff);
    Mul(zALo, zALo, sALo, m32);   Mul(zBLo, zBLo, sBLo, m32);
    Mul(zAHi, zAHi, sAHi, m32);   Mul(zBHi, zBHi, sBHi, m32);
    Store128Fp32Interleaved(dzFp + static_cast<uint32_t>(r) * D, zALo, zAHi);
    Store128Fp32Interleaved(dzFp + static_cast<uint32_t>(r + 1U) * D, zBLo, zBHi);
  }
  if (r < totalValidExt) {
    if constexpr (HAS_RESET) {
      if (((resetMask >> r) & 1U) != 0U) {
        Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
        Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
        Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
      }
    }
    RegTensor<float> x3Lo, x3Hi, zLo, zHi, tLo, tHi;
    Load128Bf16AsFp32(x3Lo, x3Hi, xBf + static_cast<uint32_t>(r + 3U) * cTile + hOff);

    Mul(zLo, x0Lo, w0Lo, m32);       Mul(zHi, x0Hi, w0Hi, m32);
    MulAddDst(zLo, x1Lo, w1Lo, m32); MulAddDst(zHi, x1Hi, w1Hi, m32);
    MulAddDst(zLo, x2Lo, w2Lo, m32); MulAddDst(zHi, x2Hi, w2Hi, m32);
    MulAddDst(zLo, x3Lo, w3Lo, m32); MulAddDst(zHi, x3Hi, w3Hi, m32);

    Neg(x3Lo, zLo, m32);         Neg(x3Hi, zHi, m32);
    Mins(x3Lo, x3Lo, 80.0f, m32); Mins(x3Hi, x3Hi, 80.0f, m32);
    FastExp(x3Lo, x3Lo, m32);    FastExp(x3Hi, x3Hi, m32);
    Adds(x3Lo, x3Lo, 1.0f, m32); Adds(x3Hi, x3Hi, 1.0f, m32);
    FastDiv(x3Lo, one, x3Lo, m32); FastDiv(x3Hi, one, x3Hi, m32);

    Sub(tLo, one, x3Lo, m32);        Sub(tHi, one, x3Hi, m32);
    Mul(zLo, zLo, x3Lo, m32);        Mul(zHi, zHi, x3Hi, m32);
    MulAddDst(x3Lo, zLo, tLo, m32);  MulAddDst(x3Hi, zHi, tHi, m32);

    Load128Bf16AsFp32(zLo, zHi, dyBf + static_cast<uint32_t>(r) * cTile + hOff);
    Mul(zLo, zLo, x3Lo, m32); Mul(zHi, zHi, x3Hi, m32);
    Store128Fp32Interleaved(dzFp + static_cast<uint32_t>(r) * D, zLo, zHi);
  }
}

template <bool HAS_RESET>
__simd_vf__ inline void ShortConvSiluBwdPass1BHeadVf(
    __ubuf__ bfloat16_t *xBf,
    __ubuf__ float *dzFp,
    __ubuf__ float *dwAcc,
    uint16_t curT,
    uint32_t cTile,
    uint32_t hOff,
    uint16_t validHalo,
    uint32_t resetMask) {
  constexpr uint32_t D = 128U;
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> dw0Lo, dw0Hi, dw1Lo, dw1Hi, dw2Lo, dw2Hi, dw3Lo, dw3Hi;
  Load128Fp32Deinterleaved(dw0Lo, dw0Hi, dwAcc + 0U * D);
  Load128Fp32Deinterleaved(dw1Lo, dw1Hi, dwAcc + 1U * D);
  Load128Fp32Deinterleaved(dw2Lo, dw2Hi, dwAcc + 2U * D);
  Load128Fp32Deinterleaved(dw3Lo, dw3Hi, dwAcc + 3U * D);

  RegTensor<float> x0Lo, x0Hi, x1Lo, x1Hi, x2Lo, x2Hi;
  if (validHalo >= 3U) {
    Load128Bf16AsFp32(x0Lo, x0Hi, xBf + 0U * cTile + hOff);
  } else {
    Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
  }
  if (validHalo >= 2U) {
    Load128Bf16AsFp32(x1Lo, x1Hi, xBf + 1U * cTile + hOff);
  } else {
    Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
  }
  if (validHalo >= 1U) {
    Load128Bf16AsFp32(x2Lo, x2Hi, xBf + 2U * cTile + hOff);
  } else {
    Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
  }

  uint16_t r = 0U;
  for (; r + 1U < curT; r += 2U) {
    if constexpr (!HAS_RESET) {
      RegTensor<float> x3ALo, x3AHi, x3BLo, x3BHi, dzALo, dzAHi, dzBLo, dzBHi;
      Load128Bf16AsFp32(x3ALo, x3AHi, xBf + static_cast<uint32_t>(r + 3U) * cTile + hOff);
      Load128Bf16AsFp32(x3BLo, x3BHi, xBf + static_cast<uint32_t>(r + 4U) * cTile + hOff);
      Load128Fp32Deinterleaved(dzALo, dzAHi, dzFp + static_cast<uint32_t>(r) * D);
      Load128Fp32Deinterleaved(dzBLo, dzBHi, dzFp + static_cast<uint32_t>(r + 1U) * D);
      MulAddDst(dw0Lo, dzALo, x0Lo, m32);  MulAddDst(dw0Hi, dzAHi, x0Hi, m32);
      MulAddDst(dw1Lo, dzALo, x1Lo, m32);  MulAddDst(dw1Hi, dzAHi, x1Hi, m32);
      MulAddDst(dw2Lo, dzALo, x2Lo, m32);  MulAddDst(dw2Hi, dzAHi, x2Hi, m32);
      MulAddDst(dw3Lo, dzALo, x3ALo, m32); MulAddDst(dw3Hi, dzAHi, x3AHi, m32);
      MulAddDst(dw0Lo, dzBLo, x1Lo, m32);  MulAddDst(dw0Hi, dzBHi, x1Hi, m32);
      MulAddDst(dw1Lo, dzBLo, x2Lo, m32);  MulAddDst(dw1Hi, dzBHi, x2Hi, m32);
      MulAddDst(dw2Lo, dzBLo, x3ALo, m32); MulAddDst(dw2Hi, dzBHi, x3AHi, m32);
      MulAddDst(dw3Lo, dzBLo, x3BLo, m32); MulAddDst(dw3Hi, dzBHi, x3BHi, m32);
      x0Lo = x2Lo;  x0Hi = x2Hi;
      x1Lo = x3ALo; x1Hi = x3AHi;
      x2Lo = x3BLo; x2Hi = x3BHi;
    } else {
      if (((resetMask >> r) & 1U) != 0U) {
        Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
        Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
        Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
      }
      RegTensor<float> x3Lo, x3Hi, dzLo, dzHi;
      Load128Bf16AsFp32(x3Lo, x3Hi, xBf + static_cast<uint32_t>(r + 3U) * cTile + hOff);
      Load128Fp32Deinterleaved(dzLo, dzHi, dzFp + static_cast<uint32_t>(r) * D);
      MulAddDst(dw0Lo, dzLo, x0Lo, m32); MulAddDst(dw0Hi, dzHi, x0Hi, m32);
      MulAddDst(dw1Lo, dzLo, x1Lo, m32); MulAddDst(dw1Hi, dzHi, x1Hi, m32);
      MulAddDst(dw2Lo, dzLo, x2Lo, m32); MulAddDst(dw2Hi, dzHi, x2Hi, m32);
      MulAddDst(dw3Lo, dzLo, x3Lo, m32); MulAddDst(dw3Hi, dzHi, x3Hi, m32);
      x0Lo = x1Lo; x0Hi = x1Hi;
      x1Lo = x2Lo; x1Hi = x2Hi;
      x2Lo = x3Lo; x2Hi = x3Hi;

      if (((resetMask >> (r + 1U)) & 1U) != 0U) {
        Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
        Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
        Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
      }
      Load128Bf16AsFp32(x3Lo, x3Hi, xBf + static_cast<uint32_t>(r + 4U) * cTile + hOff);
      Load128Fp32Deinterleaved(dzLo, dzHi, dzFp + static_cast<uint32_t>(r + 1U) * D);
      MulAddDst(dw0Lo, dzLo, x0Lo, m32); MulAddDst(dw0Hi, dzHi, x0Hi, m32);
      MulAddDst(dw1Lo, dzLo, x1Lo, m32); MulAddDst(dw1Hi, dzHi, x1Hi, m32);
      MulAddDst(dw2Lo, dzLo, x2Lo, m32); MulAddDst(dw2Hi, dzHi, x2Hi, m32);
      MulAddDst(dw3Lo, dzLo, x3Lo, m32); MulAddDst(dw3Hi, dzHi, x3Hi, m32);
      x0Lo = x1Lo; x0Hi = x1Hi;
      x1Lo = x2Lo; x1Hi = x2Hi;
      x2Lo = x3Lo; x2Hi = x3Hi;
    }
  }
  if (r < curT) {
    if constexpr (HAS_RESET) {
      if (((resetMask >> r) & 1U) != 0U) {
        Duplicate(x0Lo, 0.0f, m32); Duplicate(x0Hi, 0.0f, m32);
        Duplicate(x1Lo, 0.0f, m32); Duplicate(x1Hi, 0.0f, m32);
        Duplicate(x2Lo, 0.0f, m32); Duplicate(x2Hi, 0.0f, m32);
      }
    }
    RegTensor<float> x3Lo, x3Hi, dzLo, dzHi;
    Load128Bf16AsFp32(x3Lo, x3Hi, xBf + static_cast<uint32_t>(r + 3U) * cTile + hOff);
    Load128Fp32Deinterleaved(dzLo, dzHi, dzFp + static_cast<uint32_t>(r) * D);
    MulAddDst(dw0Lo, dzLo, x0Lo, m32); MulAddDst(dw0Hi, dzHi, x0Hi, m32);
    MulAddDst(dw1Lo, dzLo, x1Lo, m32); MulAddDst(dw1Hi, dzHi, x1Hi, m32);
    MulAddDst(dw2Lo, dzLo, x2Lo, m32); MulAddDst(dw2Hi, dzHi, x2Hi, m32);
    MulAddDst(dw3Lo, dzLo, x3Lo, m32); MulAddDst(dw3Hi, dzHi, x3Hi, m32);
  }

  Store128Fp32Interleaved(dwAcc + 0U * D, dw0Lo, dw0Hi);
  Store128Fp32Interleaved(dwAcc + 1U * D, dw1Lo, dw1Hi);
  Store128Fp32Interleaved(dwAcc + 2U * D, dw2Lo, dw2Hi);
  Store128Fp32Interleaved(dwAcc + 3U * D, dw3Lo, dw3Hi);
}

template <bool HAS_RESET>
__simd_vf__ inline void ShortConvSiluBwdPass2HeadVf(
    __ubuf__ float *dzFp,
    __ubuf__ float *wTap,
    __ubuf__ bfloat16_t *dxBf,
    uint16_t curT,
    uint16_t totalValidExt,
    uint32_t cTile,
    uint32_t hOff,
    uint32_t resetMask) {
  constexpr uint32_t D = 128U;
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> w0Lo, w0Hi, w1Lo, w1Hi, w2Lo, w2Hi, w3Lo, w3Hi;
  Load128Fp32Deinterleaved(w0Lo, w0Hi, wTap + 0U * D);
  Load128Fp32Deinterleaved(w1Lo, w1Hi, wTap + 1U * D);
  Load128Fp32Deinterleaved(w2Lo, w2Hi, wTap + 2U * D);
  Load128Fp32Deinterleaved(w3Lo, w3Hi, wTap + 3U * D);

  RegTensor<float> d1Lo, d1Hi, d2Lo, d2Hi, d3Lo, d3Hi;
  const bool ok1 = (curT < totalValidExt) && ((!HAS_RESET) || (((resetMask >> curT) & 1U) == 0U));
  const bool ok2 = ok1 && (static_cast<uint16_t>(curT + 1U) < totalValidExt) &&
                   ((!HAS_RESET) || (((resetMask >> (curT + 1U)) & 1U) == 0U));
  const bool ok3 = ok2 && (static_cast<uint16_t>(curT + 2U) < totalValidExt) &&
                   ((!HAS_RESET) || (((resetMask >> (curT + 2U)) & 1U) == 0U));
  if (ok1) {
    Load128Fp32Deinterleaved(d1Lo, d1Hi, dzFp + static_cast<uint32_t>(curT) * D);
  } else {
    Duplicate(d1Lo, 0.0f, m32); Duplicate(d1Hi, 0.0f, m32);
  }
  if (ok2) {
    Load128Fp32Deinterleaved(d2Lo, d2Hi, dzFp + static_cast<uint32_t>(curT + 1U) * D);
  } else {
    Duplicate(d2Lo, 0.0f, m32); Duplicate(d2Hi, 0.0f, m32);
  }
  if (ok3) {
    Load128Fp32Deinterleaved(d3Lo, d3Hi, dzFp + static_cast<uint32_t>(curT + 2U) * D);
  } else {
    Duplicate(d3Lo, 0.0f, m32); Duplicate(d3Hi, 0.0f, m32);
  }

  int32_t ri = static_cast<int32_t>(curT) - 1;
  for (; ri >= 1; ri -= 2) {
    const uint16_t rA = static_cast<uint16_t>(ri);
    const uint16_t rB = static_cast<uint16_t>(ri - 1);
    if constexpr (!HAS_RESET) {
      // 4-way interleaved Row A & Row B reverse-conv FMAs (22 live regs, zero FMA stalls, zero branches)
      RegTensor<float> d0ALo, d0AHi, d0BLo, d0BHi, accALo, accAHi, accBLo, accBHi;
      Load128Fp32Deinterleaved(d0ALo, d0AHi, dzFp + static_cast<uint32_t>(rA) * D);
      Load128Fp32Deinterleaved(d0BLo, d0BHi, dzFp + static_cast<uint32_t>(rB) * D);
      Mul(accALo, d0ALo, w3Lo, m32);       Mul(accAHi, d0AHi, w3Hi, m32);
      Mul(accBLo, d0BLo, w3Lo, m32);       Mul(accBHi, d0BHi, w3Hi, m32);
      MulAddDst(accALo, d1Lo, w2Lo, m32);  MulAddDst(accAHi, d1Hi, w2Hi, m32);
      MulAddDst(accBLo, d0ALo, w2Lo, m32); MulAddDst(accBHi, d0AHi, w2Hi, m32);
      MulAddDst(accALo, d2Lo, w1Lo, m32);  MulAddDst(accAHi, d2Hi, w1Hi, m32);
      MulAddDst(accBLo, d1Lo, w1Lo, m32);  MulAddDst(accBHi, d1Hi, w1Hi, m32);
      MulAddDst(accALo, d3Lo, w0Lo, m32);  MulAddDst(accAHi, d3Hi, w0Hi, m32);
      MulAddDst(accBLo, d2Lo, w0Lo, m32);  MulAddDst(accBHi, d2Hi, w0Hi, m32);
      Store128Fp32AsBf16(dxBf + static_cast<uint32_t>(rA) * cTile + hOff, accALo, accAHi);
      Store128Fp32AsBf16(dxBf + static_cast<uint32_t>(rB) * cTile + hOff, accBLo, accBHi);
      d3Lo = d1Lo;  d3Hi = d1Hi;
      d2Lo = d0ALo; d2Hi = d0AHi;
      d1Lo = d0BLo; d1Hi = d0BHi;
    } else {
      RegTensor<float> d0Lo, d0Hi, accLo, accHi;
      Load128Fp32Deinterleaved(d0Lo, d0Hi, dzFp + static_cast<uint32_t>(rA) * D);
      Mul(accLo, d0Lo, w3Lo, m32);       Mul(accHi, d0Hi, w3Hi, m32);
      MulAddDst(accLo, d1Lo, w2Lo, m32); MulAddDst(accHi, d1Hi, w2Hi, m32);
      MulAddDst(accLo, d2Lo, w1Lo, m32); MulAddDst(accHi, d2Hi, w1Hi, m32);
      MulAddDst(accLo, d3Lo, w0Lo, m32); MulAddDst(accHi, d3Hi, w0Hi, m32);
      Store128Fp32AsBf16(dxBf + static_cast<uint32_t>(rA) * cTile + hOff, accLo, accHi);

      if (((resetMask >> rA) & 1U) != 0U) {
        Duplicate(d1Lo, 0.0f, m32); Duplicate(d1Hi, 0.0f, m32);
        Duplicate(d2Lo, 0.0f, m32); Duplicate(d2Hi, 0.0f, m32);
        Duplicate(d3Lo, 0.0f, m32); Duplicate(d3Hi, 0.0f, m32);
      } else {
        d3Lo = d2Lo; d3Hi = d2Hi;
        d2Lo = d1Lo; d2Hi = d1Hi;
        d1Lo = d0Lo; d1Hi = d0Hi;
      }

      Load128Fp32Deinterleaved(d0Lo, d0Hi, dzFp + static_cast<uint32_t>(rB) * D);
      Mul(accLo, d0Lo, w3Lo, m32);       Mul(accHi, d0Hi, w3Hi, m32);
      MulAddDst(accLo, d1Lo, w2Lo, m32); MulAddDst(accHi, d1Hi, w2Hi, m32);
      MulAddDst(accLo, d2Lo, w1Lo, m32); MulAddDst(accHi, d2Hi, w1Hi, m32);
      MulAddDst(accLo, d3Lo, w0Lo, m32); MulAddDst(accHi, d3Hi, w0Hi, m32);
      Store128Fp32AsBf16(dxBf + static_cast<uint32_t>(rB) * cTile + hOff, accLo, accHi);

      if (((resetMask >> rB) & 1U) != 0U) {
        Duplicate(d1Lo, 0.0f, m32); Duplicate(d1Hi, 0.0f, m32);
        Duplicate(d2Lo, 0.0f, m32); Duplicate(d2Hi, 0.0f, m32);
        Duplicate(d3Lo, 0.0f, m32); Duplicate(d3Hi, 0.0f, m32);
      } else {
        d3Lo = d2Lo; d3Hi = d2Hi;
        d2Lo = d1Lo; d2Hi = d1Hi;
        d1Lo = d0Lo; d1Hi = d0Hi;
      }
    }
  }
  if (ri == 0) {
    RegTensor<float> d0Lo, d0Hi, accLo, accHi;
    Load128Fp32Deinterleaved(d0Lo, d0Hi, dzFp);
    Mul(accLo, d0Lo, w3Lo, m32);       Mul(accHi, d0Hi, w3Hi, m32);
    MulAddDst(accLo, d1Lo, w2Lo, m32); MulAddDst(accHi, d1Hi, w2Hi, m32);
    MulAddDst(accLo, d2Lo, w1Lo, m32); MulAddDst(accHi, d2Hi, w1Hi, m32);
    MulAddDst(accLo, d3Lo, w0Lo, m32); MulAddDst(accHi, d3Hi, w0Hi, m32);
    Store128Fp32AsBf16(dxBf + hOff, accLo, accHi);
  }
}

// Beta sigmoid backward on 128-element chunks: dBetaRaw = bf16(dBetaEff * s * (1 - s)).
__simd_vf__ inline void BetaSigmoidBwd128Vf(
    __ubuf__ float *dBetaEffFp,
    __ubuf__ bfloat16_t *betaRawBf,
    __ubuf__ bfloat16_t *dBetaOutBf,
    uint16_t numChunks128) {
  constexpr uint32_t D = 128U;
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> one;
  Duplicate(one, 1.0f, m32);

  for (uint16_t c = 0U; c < numChunks128; ++c) {
    const uint32_t off = static_cast<uint32_t>(c) * D;
    RegTensor<float> dbLo, dbHi, bLo, bHi, sLo, sHi, omLo, omHi;
    Load128Fp32Deinterleaved(dbLo, dbHi, dBetaEffFp + off);
    Load128Bf16AsFp32(bLo, bHi, betaRawBf + off);

    Neg(sLo, bLo, m32);
    Neg(sHi, bHi, m32);
    Mins(sLo, sLo, 80.0f, m32);
    Mins(sHi, sHi, 80.0f, m32);
    FastExp(sLo, sLo, m32);
    FastExp(sHi, sHi, m32);
    Adds(sLo, sLo, 1.0f, m32);
    Adds(sHi, sHi, 1.0f, m32);
    FastDiv(sLo, one, sLo, m32);
    FastDiv(sHi, one, sHi, m32);

    Sub(omLo, one, sLo, m32);
    Sub(omHi, one, sHi, m32);
    Mul(sLo, sLo, omLo, m32);
    Mul(sHi, sHi, omHi, m32);
    Mul(dbLo, dbLo, sLo, m32);
    Mul(dbHi, dbHi, sHi, m32);
    Store128Fp32AsBf16(dBetaOutBf + off, dbLo, dbHi);
  }
}

// Deterministic reduction of normWorkers FP32[128] partials -> BF16[128] or FP32[128].
__simd_vf__ inline void ReduceNormWeightGradVf(
    __ubuf__ float *partialsFp,
    __ubuf__ bfloat16_t *outBf,
    uint16_t normWorkers) {
  constexpr uint32_t D = 128U;
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> accLo, accHi, curLo, curHi;
  Duplicate(accLo, 0.0f, m32);
  Duplicate(accHi, 0.0f, m32);
  for (uint16_t w = 0U; w < normWorkers; ++w) {
    Load128Fp32Deinterleaved(curLo, curHi, partialsFp + static_cast<uint32_t>(w) * D);
    Add(accLo, accLo, curLo, m32);
    Add(accHi, accHi, curHi, m32);
  }
  Store128Fp32AsBf16(outBf, accLo, accHi);
}

__simd_vf__ inline void ReduceNormWeightGradFp32Vf(
    __ubuf__ float *partialsFp,
    __ubuf__ float *outFp,
    uint16_t normWorkers) {
  constexpr uint32_t D = 128U;
  MaskReg m32 = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> accLo, accHi, curLo, curHi;
  Duplicate(accLo, 0.0f, m32);
  Duplicate(accHi, 0.0f, m32);
  for (uint16_t w = 0U; w < normWorkers; ++w) {
    Load128Fp32Deinterleaved(curLo, curHi, partialsFp + static_cast<uint32_t>(w) * D);
    Add(accLo, accLo, curLo, m32);
    Add(accHi, accHi, curHi, m32);
  }
  Store128Fp32Interleaved(outFp, accLo, accHi);
}

// The suffix is a single chunk starting with zero state. Keep the normalized,
// gated key in FP32 across the terminal-state projection.
__simd_vf__ inline void SuffixKeyVf(
    __ubuf__ float *key, __ubuf__ float *gk, uint16_t rows, float epsilon) {
  MaskReg mask = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> endLo, endHi, one;
  Load128Fp32Deinterleaved(endLo, endHi, gk + (rows - 1U) * 128U);
  Duplicate(one, 1.0f, mask);
  for (uint16_t i = 0; i < rows; ++i) {
    const uint32_t off = i * 128U;
    RegTensor<float> lo, hi, gLo, gHi, sq, norm;
    Load128Fp32Deinterleaved(lo, hi, key + off);
    Load128Fp32Deinterleaved(gLo, gHi, gk + off);
    Mul(sq, lo, lo, mask);
    MulAddDst(sq, hi, hi, mask);
    ReduceSum(norm, sq, mask);
    Duplicate(sq, norm, mask);
    Adds(sq, sq, epsilon, mask);
    Sqrt(sq, sq, mask);
    FastDiv(norm, one, sq, mask);
    Sub(gLo, endLo, gLo, mask);
    Sub(gHi, endHi, gHi, mask);
    Muls(gLo, gLo, 0.69314718056f, mask);
    Muls(gHi, gHi, 0.69314718056f, mask);
    FastExp(gLo, gLo, mask);
    FastExp(gHi, gHi, mask);
    Mul(lo, lo, norm, mask);
    Mul(hi, hi, norm, mask);
    Mul(lo, lo, gLo, mask);
    Mul(hi, hi, gHi, mask);
    Store128Fp32Interleaved(key + off, lo, hi);
  }
}

__simd_vf__ inline void SuffixProjectionVf(
    __ubuf__ float *key, __ubuf__ float *dht, __ubuf__ bfloat16_t *dvLocal,
    __ubuf__ float *dv, uint16_t rows) {
  MaskReg mask = CreateMask<float, MaskPattern::ALL>();
  for (uint16_t i = 0; i < rows; ++i) {
    RegTensor<float> lo, hi;
    Load128Bf16AsFp32(lo, hi, dvLocal + i * 128U);
    for (uint16_t j = 0; j < 128U; ++j) {
      RegTensor<float> k, hLo, hHi;
      DataCopy<float, LoadDist::DIST_BRC_B32>(k, key + i * 128U + j);
      Load128Fp32Deinterleaved(hLo, hHi, dht + j * 128U);
      MulAddDst(lo, hLo, k, mask);
      MulAddDst(hi, hHi, k, mask);
    }
    Store128Fp32Interleaved(dv + i * 128U, lo, hi);
  }
}

// Reuse FLA's triangular transform A. U = A (beta * V), dU = dv_local + kg @ dht.
// d_beta_raw = (1 - beta) * dot(U, A^T dU), without division by small beta.
__simd_vf__ inline void SuffixBetaVf(
    __ubuf__ float *v, __ubuf__ float *beta, __ubuf__ float *akk, __ubuf__ float *dv,
    __ubuf__ float *out, uint16_t rows) {
  MaskReg mask = CreateMask<float, MaskPattern::ALL>();
  for (uint16_t i = 0; i < rows; ++i) {
    RegTensor<float> uLo, uHi, dLo, dHi, b, coeff, lo, hi;
    Duplicate(uLo, 0.0f, mask);
    Duplicate(uHi, 0.0f, mask);
    Duplicate(dLo, 0.0f, mask);
    Duplicate(dHi, 0.0f, mask);
    for (uint16_t j = 0; j <= i; ++j) {
      Load128Fp32Deinterleaved(lo, hi, v + j * 128U);
      DataCopy<float, LoadDist::DIST_BRC_B32>(coeff, akk + i * 64U + j);
      DataCopy<float, LoadDist::DIST_BRC_B32>(b, beta + j);
      Mul(coeff, coeff, b, mask);
      MulAddDst(uLo, lo, coeff, mask);
      MulAddDst(uHi, hi, coeff, mask);
    }
    for (uint16_t j = i; j < rows; ++j) {
      Load128Fp32Deinterleaved(lo, hi, dv + j * 128U);
      DataCopy<float, LoadDist::DIST_BRC_B32>(coeff, akk + j * 64U + i);
      MulAddDst(dLo, lo, coeff, mask);
      MulAddDst(dHi, hi, coeff, mask);
    }
    DataCopy<float, LoadDist::DIST_BRC_B32>(b, beta + i);
    Neg(b, b, mask);
    Adds(b, b, 1.0f, mask);
    Mul(lo, uLo, dLo, mask);
    MulAddDst(lo, uHi, dHi, mask);
    Mul(lo, lo, b, mask);
    ReduceSum(hi, lo, mask);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(out + i * 8U, hi, mask);
  }
}

}  // namespace RegDetail

// Each slice is a multiple of a 32-byte transfer block.
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> TakeSuffixBuffer(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &buf, uint32_t &offset, uint32_t count) {
  auto slice = buf.GetWithOffset<T>(count, offset);
  offset += count * sizeof(T);
  return slice;
}

// The preceding halo exchange has finished, so each worker owns its UB again.
// One head at a time. The scan path needs an extra BF16 input tile.
__aicore__ __attribute__((noinline)) void RunKda950ShortSuffixBetaAiv(
    GM_ADDR k, GM_ADDR v, GM_ADDR wk, GM_ADDR wv, GM_ADDR dht, GM_ADDR gk, GM_ADDR beta,
    GM_ADDR akk, GM_ADDR dvLocal, GM_ADDR dBeta, GM_ADDR suffixState, const Kda950CpShmemTiling &t,
    float epsilon, uint32_t worker, uint32_t workers) {
  using namespace AscendC;
  const uint32_t rows = t.seqLen - t.lastSegStart;
  if (worker >= t.totalHeads || rows == 0U || rows > 3U) return;
  constexpr uint32_t D = 128U;
  constexpr uint32_t maxRows = 3U;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 112U * 1024U);
  uint32_t offset = 0;
  auto state = TakeSuffixBuffer<float>(buf, offset, D * D);
  auto scanState = TakeSuffixBuffer<bfloat16_t>(buf, offset, D * D);
  auto x = TakeSuffixBuffer<bfloat16_t>(buf, offset, 6U * D);
  auto w = TakeSuffixBuffer<bfloat16_t>(buf, offset, 4U * D);
  auto wf = TakeSuffixBuffer<float>(buf, offset, 4U * D);
  auto taps = TakeSuffixBuffer<float>(buf, offset, 4U * D);
  auto offsets = TakeSuffixBuffer<uint32_t>(buf, offset, D);
  auto key = TakeSuffixBuffer<float>(buf, offset, maxRows * D);
  auto value = TakeSuffixBuffer<float>(buf, offset, maxRows * D);
  auto gate = TakeSuffixBuffer<float>(buf, offset, maxRows * D);
  auto local = TakeSuffixBuffer<bfloat16_t>(buf, offset, maxRows * D);
  auto dv = TakeSuffixBuffer<float>(buf, offset, maxRows * D);
  auto a = TakeSuffixBuffer<bfloat16_t>(buf, offset, maxRows * 64U);
  auto af = TakeSuffixBuffer<float>(buf, offset, maxRows * 64U);
  auto b = TakeSuffixBuffer<float>(buf, offset, 8U);
  auto db = TakeSuffixBuffer<float>(buf, offset, maxRows * 8U);
  auto result = TakeSuffixBuffer<bfloat16_t>(buf, offset, maxRows * 16U);
  for (uint32_t i = 0; i < D; ++i) offsets.SetValue(i, i * 4U * sizeof(float));
  PipeBarrier<PIPE_ALL>();

  for (uint32_t h = worker; h < t.totalHeads; h += workers) {
    const uint64_t ht = static_cast<uint64_t>(h) * t.seqLen + t.lastSegStart;
    const uint64_t th = static_cast<uint64_t>(t.lastSegStart) * t.totalHeads + h;
    GlobalTensor<bfloat16_t> bf;
    GlobalTensor<float> fp;
    if (suffixState != nullptr) {
      fp.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(suffixState) + h * D * D);
      DataCopy(state, fp, D * D);
    } else {
      bf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dht) +
          (static_cast<uint64_t>(t.seqNum - 1U) * t.totalHeads + h) * D * D);
      DataCopy(scanState, bf, D * D);
      PipeBarrier<PIPE_ALL>();
      Cast(state, scanState, RoundMode::CAST_NONE, D * D);
    }
    bf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dvLocal) + ht * D);
    DataCopy(local, bf, rows * D);
    bf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(akk) + ht * 64U);
    DataCopy(a, bf, rows * 64U);
    fp.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gk) + ht * D);
    DataCopy(gate, fp, rows * D);
    fp.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta) + ht);
    DataCopyExtParams betaLoad{1U, rows * 4U, 0U, 0U, 0U};
    DataCopyPadExtParams<float> pad{true, 0U, 0U, 0.0f};
    DataCopyPad(b, fp, betaLoad, pad);

    for (uint32_t p = 0; p < 2U; ++p) {
      bf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p == 0U ? k : v) + th * D);
      for (uint32_t i = 0; i < rows; ++i) {
        DataCopy(x[(3U + i) * D], bf[i * t.totalHeads * D], D);
      }
      bf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p == 0U ? wk : wv) + h * D * 4U);
      DataCopy(w, bf, D * 4U);
      PipeBarrier<PIPE_ALL>();
      Cast(wf, w, RoundMode::CAST_NONE, D * 4U);
      PipeBarrier<PIPE_V>();
      for (uint32_t tap = 0; tap < 4U; ++tap) {
        Gather(taps[tap * D], wf, offsets, tap * sizeof(float), D);
      }
      PipeBarrier<PIPE_V>();
      VF_CALL<RegDetail::ShortConvSiluRegBaseVf<false, float>>(
          reinterpret_cast<__ubuf__ bfloat16_t *>(x.GetPhyAddr()),
          reinterpret_cast<__ubuf__ float *>(taps.GetPhyAddr()),
          reinterpret_cast<__ubuf__ float *>(p == 0U ? key.GetPhyAddr() : value.GetPhyAddr()),
          static_cast<uint16_t>(rows), 1U, 0U, 0U);
      PipeBarrier<PIPE_ALL>();
    }
    Cast(af, a, RoundMode::CAST_NONE, rows * 64U);
    VF_CALL<RegDetail::SuffixKeyVf>(
        reinterpret_cast<__ubuf__ float *>(key.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(gate.GetPhyAddr()), static_cast<uint16_t>(rows), epsilon);
    PipeBarrier<PIPE_V>();
    VF_CALL<RegDetail::SuffixProjectionVf>(
        reinterpret_cast<__ubuf__ float *>(key.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t *>(local.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(dv.GetPhyAddr()), static_cast<uint16_t>(rows));
    PipeBarrier<PIPE_V>();
    VF_CALL<RegDetail::SuffixBetaVf>(
        reinterpret_cast<__ubuf__ float *>(value.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(b.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(af.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(dv.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(db.GetPhyAddr()), static_cast<uint16_t>(rows));
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < rows; ++i) {
      Cast(result[i * 16U], db[i * 8U], RoundMode::CAST_RINT, 1U);
    }
    PipeBarrier<PIPE_ALL>();
    bf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dBeta) + th);
    DataCopyExtParams store{static_cast<uint16_t>(rows), 2U, 0U, (t.totalHeads - 1U) * 2U, 0U};
    DataCopyPad(bf, result, store);
    PipeBarrier<PIPE_ALL>();
  }
  pipe.Destroy();
}

// Helper: load one 64-row tile for GatedRMSNormBwd (full-width linear 16 KiB DMA bursts).
__aicore__ inline void IssueRmsNormBwdLoad950(
    uint32_t task, uint32_t rBegin, uint32_t totalRows, uint32_t totalHeads,
    __gm__ bfloat16_t *dOutBase, __gm__ bfloat16_t *oBase, __gm__ bfloat16_t *gBase,
    __gm__ float *rstdBase,
    AscendC::LocalTensor<bfloat16_t> dOutBf,
    AscendC::LocalTensor<bfloat16_t> oBf,
    AscendC::LocalTensor<bfloat16_t> gBf,
    AscendC::LocalTensor<float> rstdUb,
    AscendC::TEventID evM2V) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  constexpr uint32_t RMAX = 64U;
  const uint64_t flatRow = static_cast<uint64_t>(task) * RMAX;
  const uint32_t curR = (totalRows - static_cast<uint32_t>(flatRow) < RMAX)
                            ? (totalRows - static_cast<uint32_t>(flatRow))
                            : RMAX;
  const uint64_t rowOff = static_cast<uint64_t>(rBegin) * totalHeads + flatRow;

  GlobalTensor<bfloat16_t> dyGm, oGm, gGm;
  dyGm.SetGlobalBuffer(dOutBase + rowOff * D, curR * D);
  oGm.SetGlobalBuffer(oBase + rowOff * D, curR * D);
  gGm.SetGlobalBuffer(gBase + rowOff * D, curR * D);
  dyGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
  oGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
  gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
  AscendC::DataCopy(dOutBf, dyGm, curR * D);
  AscendC::DataCopy(oBf, oGm, curR * D);
  AscendC::DataCopy(gBf, gGm, curR * D);

  GlobalTensor<float> rGm;
  rGm.SetGlobalBuffer(rstdBase + rowOff, curR);
  rGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
  DataCopyExtParams rExt{1U, static_cast<uint32_t>(curR * sizeof(float)), 0U, 0U, 0U};
  DataCopyPadExtParams<float> rPad{false, 0U, 0U, 0.0f};
  AscendC::DataCopyPad(rstdUb, rGm, rExt, rPad);
  SetFlag<HardEvent::MTE2_V>(evM2V);
}

// High-throughput zero-transpose BSND/TND GatedRMSNorm backward using 950DT SIMD-Regbase VF.
__aicore__ __attribute__((noinline)) void RunKda950GatedRmsNormBwdAiv(
    GM_ADDR dOutAddr, GM_ADDR oCoreAddr, GM_ADDR gOutAddr,
    GM_ADDR oNormWeightAddr, GM_ADDR oRstdAddr,
    GM_ADDR dOCoreAddr, GM_ADDR dGOutAddr, GM_ADDR dONormWPartialAddr,
    uint32_t totalHeads, uint32_t S,
    uint32_t rowStart, uint32_t rowCount,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || totalHeads == 0U || S == 0U) {
    return;
  }
  const uint32_t rBegin = rowStart;
  const uint32_t rCount = (rowCount == 0U || rBegin + rowCount > S) ? (S > rBegin ? S - rBegin : 0U) : rowCount;
  if (rCount == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t RMAX = 64U;

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uWNorm   = 0U;                // 512B
  const uint32_t uDwAcc   = uWNorm   + 512U;   // 512B (FP32[128])
  const uint32_t uDy0     = uDwAcc   + 512U;   // 16384B
  const uint32_t uDy1     = uDy0     + 16384U; // 16384B
  const uint32_t uO0      = uDy1     + 16384U; // 16384B
  const uint32_t uO1      = uO0      + 16384U; // 16384B
  const uint32_t uG0      = uO1      + 16384U; // 16384B
  const uint32_t uG1      = uG0      + 16384U; // 16384B
  const uint32_t uDo0     = uG1      + 16384U; // 16384B
  const uint32_t uDo1     = uDo0     + 16384U; // 16384B
  const uint32_t uDg0     = uDo1     + 16384U; // 16384B
  const uint32_t uDg1     = uDg0     + 16384U; // 16384B
  const uint32_t uRstd0   = uDg1     + 16384U; // 512B
  const uint32_t uRstd1   = uRstd0   + 512U;   // 512B
  pipe.InitBuffer(buf, uRstd1 + 512U + 512U);

  auto wNormBf = buf.GetWithOffset<bfloat16_t>(D, uWNorm);
  auto dwAccFp = buf.GetWithOffset<float>(D, uDwAcc);
  auto dyBf0   = buf.GetWithOffset<bfloat16_t>(RMAX * D, uDy0);
  auto dyBf1   = buf.GetWithOffset<bfloat16_t>(RMAX * D, uDy1);
  auto oBf0    = buf.GetWithOffset<bfloat16_t>(RMAX * D, uO0);
  auto oBf1    = buf.GetWithOffset<bfloat16_t>(RMAX * D, uO1);
  auto gBf0    = buf.GetWithOffset<bfloat16_t>(RMAX * D, uG0);
  auto gBf1    = buf.GetWithOffset<bfloat16_t>(RMAX * D, uG1);
  auto dOBf0   = buf.GetWithOffset<bfloat16_t>(RMAX * D, uDo0);
  auto dOBf1   = buf.GetWithOffset<bfloat16_t>(RMAX * D, uDo1);
  auto dGBf0   = buf.GetWithOffset<bfloat16_t>(RMAX * D, uDg0);
  auto dGBf1   = buf.GetWithOffset<bfloat16_t>(RMAX * D, uDg1);
  auto rstd0   = buf.GetWithOffset<float>(RMAX, uRstd0);
  auto rstd1   = buf.GetWithOffset<float>(RMAX, uRstd1);

  AscendC::Duplicate<float>(dwAccFp, 0.0f, D);
  GlobalTensor<bfloat16_t> wGm;
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(oNormWeightAddr), D);
  AscendC::DataCopy(wNormBf, wGm, D);
  PipeBarrier<PIPE_ALL>();

  __gm__ bfloat16_t *dOutBase = reinterpret_cast<__gm__ bfloat16_t *>(dOutAddr);
  __gm__ bfloat16_t *oBase    = reinterpret_cast<__gm__ bfloat16_t *>(oCoreAddr);
  __gm__ bfloat16_t *gBase    = reinterpret_cast<__gm__ bfloat16_t *>(gOutAddr);
  __gm__ float *rstdBase      = reinterpret_cast<__gm__ float *>(oRstdAddr);
  __gm__ bfloat16_t *dOBase   = reinterpret_cast<__gm__ bfloat16_t *>(dOCoreAddr);
  __gm__ bfloat16_t *dGBase   = reinterpret_cast<__gm__ bfloat16_t *>(dGOutAddr);

  const uint32_t totalRows = rCount * totalHeads;
  const uint32_t totalTasks = (totalRows + RMAX - 1U) / RMAX;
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
    IssueRmsNormBwdLoad950(taskBegin, rBegin, totalRows, totalHeads, dOutBase, oBase, gBase, rstdBase,
                           dyBf0, oBf0, gBf0, rstd0, evInM2V[0]);

    for (uint32_t idx = 0U; idx < myTasks; ++idx) {
      const uint32_t task = taskBegin + idx;
      const uint32_t curSlot = idx & 1U;
      const uint32_t nextSlot = curSlot ^ 1U;

      if (idx + 1U < myTasks) {
        WaitFlag<HardEvent::V_MTE2>(evInVM2[nextSlot]);
        IssueRmsNormBwdLoad950(task + 1U, rBegin, totalRows, totalHeads, dOutBase, oBase, gBase, rstdBase,
                               (nextSlot == 0U) ? dyBf0 : dyBf1,
                               (nextSlot == 0U) ? oBf0 : oBf1,
                               (nextSlot == 0U) ? gBf0 : gBf1,
                               (nextSlot == 0U) ? rstd0 : rstd1,
                               evInM2V[nextSlot]);
      }

      const uint64_t flatRow = static_cast<uint64_t>(task) * RMAX;
      const uint32_t curR = (totalRows - static_cast<uint32_t>(flatRow) < RMAX)
                                ? (totalRows - static_cast<uint32_t>(flatRow))
                                : RMAX;
      auto dyBf = (curSlot == 0U) ? dyBf0 : dyBf1;
      auto oBf  = (curSlot == 0U) ? oBf0  : oBf1;
      auto gBf  = (curSlot == 0U) ? gBf0  : gBf1;
      auto dOBf = (curSlot == 0U) ? dOBf0 : dOBf1;
      auto dGBf = (curSlot == 0U) ? dGBf0 : dGBf1;
      auto rsUb = (curSlot == 0U) ? rstd0 : rstd1;

      WaitFlag<HardEvent::MTE2_V>(evInM2V[curSlot]);
      WaitFlag<HardEvent::MTE3_V>(evOutM3V[curSlot]);

      VF_CALL<RegDetail::GatedRmsNormBwdRegBaseVf>(
          reinterpret_cast<__ubuf__ bfloat16_t *>(dyBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(oBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(gBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(wNormBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ float *>(rsUb.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(dOBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(dGBf.GetPhyAddr()),
          reinterpret_cast<__ubuf__ float *>(dwAccFp.GetPhyAddr()),
          static_cast<uint16_t>(curR));

      SetFlag<HardEvent::V_MTE2>(evInVM2[curSlot]);
      SetFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);
      WaitFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);

      const uint64_t rowOff = static_cast<uint64_t>(rBegin) * totalHeads + flatRow;
      GlobalTensor<bfloat16_t> dOGm, dGGm;
      dOGm.SetGlobalBuffer(dOBase + rowOff * D, curR * D);
      dGGm.SetGlobalBuffer(dGBase + rowOff * D, curR * D);
      AscendC::DataCopy(dOGm, dOBf, curR * D);
      AscendC::DataCopy(dGGm, dGBf, curR * D);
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
  if (dONormWPartialAddr != nullptr) {
    GlobalTensor<float> dwGm;
    dwGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dONormWPartialAddr) +
                         static_cast<uint64_t>(logicalWorker) * D, D);
    AscendC::DataCopy(dwGm, dwAccFp, D);
  }
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

__aicore__ inline void ComputeVarlenBwdHaloAndResetMask950(
    const __gm__ int64_t *cuGm, uint32_t seqNum, uint32_t rStart, uint32_t totalValidExt,
    bool isVarLen, bool hasConvState, bool convStateValid, uint16_t &validHalo, uint32_t &resetMask) {
  resetMask = 0U;
  const bool useInState = hasConvState && convStateValid;
  if (!isVarLen || cuGm == nullptr) {
    validHalo = (rStart >= 3U || useInState) ? 3U : static_cast<uint16_t>(rStart);
    return;
  }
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
  validHalo = (dist >= 3U || (lo == 0U && useInState)) ? 3U : static_cast<uint16_t>(dist);
  const uint32_t rEnd = rStart + totalValidExt;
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

__aicore__ inline void IssueShortConvBwdLoad950(
    AscendC::LocalTensor<bfloat16_t> xDst,
    AscendC::LocalTensor<bfloat16_t> dyDst,
    __gm__ bfloat16_t *xBase,
    __gm__ bfloat16_t *dyBase,
    GM_ADDR convStateInAddr, bool hasConvState, uint32_t which,
    uint32_t hBase, uint32_t totalHeads, uint32_t HT, uint32_t rStart, uint32_t totalValidExt,
    uint16_t rowBlocks32B, uint16_t htBlocks32B, uint16_t htTokStride32B,
    AscendC::TEventID evM2V) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  const uint32_t cTile = HT * D;
  const uint32_t haloLoad = (rStart < 3U) ? rStart : 3U;
  const uint32_t needState = 3U - haloLoad;
  if (needState > 0U && hasConvState && convStateInAddr != nullptr) {
    DataCopyParams cLoadP{static_cast<uint16_t>(needState), rowBlocks32B, static_cast<uint16_t>(0U),
                          static_cast<uint16_t>((HT - 1U) * rowBlocks32B)};
    for (uint32_t hi = 0U; hi < HT; ++hi) {
      GlobalTensor<bfloat16_t> cGm;
      cGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ bfloat16_t *>(convStateInAddr) +
          ((static_cast<uint64_t>(hBase + hi) * 3ULL + which) * 3ULL + haloLoad) * D,
          needState * D);
      AscendC::DataCopy(xDst[hi * D], cGm, cLoadP);
    }
  }
  const uint32_t srcStart = rStart - haloLoad;
  const uint32_t xRows = haloLoad + totalValidExt;
  GlobalTensor<bfloat16_t> xGm, dyGm;
  xGm.SetGlobalBuffer(
      xBase + static_cast<uint64_t>(srcStart) * totalHeads * D + static_cast<uint64_t>(hBase) * D,
      static_cast<uint64_t>(xRows) * totalHeads * D);
  dyGm.SetGlobalBuffer(
      dyBase + static_cast<uint64_t>(rStart) * totalHeads * D + static_cast<uint64_t>(hBase) * D,
      static_cast<uint64_t>(totalValidExt) * totalHeads * D);
  DataCopyParams px{static_cast<uint16_t>(xRows), htBlocks32B, htTokStride32B, static_cast<uint16_t>(0U)};
  DataCopyParams pdy{static_cast<uint16_t>(totalValidExt), htBlocks32B, htTokStride32B, static_cast<uint16_t>(0U)};
  AscendC::DataCopy(xDst[needState * cTile], xGm, px);
  AscendC::DataCopy(dyDst, dyGm, pdy);
  SetFlag<HardEvent::MTE2_V>(evM2V);
}

// High-throughput zero-transpose BSND/TND ShortConv1d(4-tap) + SiLU backward (HT=4, BT=28, SIMD-Regbase).
// Supports numTokenBlocks >= 1 for full 64-AIV load balance and optional CP incoming convStateInAddr.
__aicore__ __attribute__((noinline)) void RunKda950ShortConvSiluBwdAiv(
    GM_ADDR qRawAddr, GM_ADDR kRawAddr, GM_ADDR vRawAddr,
    GM_ADDR dqConvAddr, GM_ADDR dkConvAddr, GM_ADDR dvConvAddr,
    GM_ADDR wConvQAddr, GM_ADDR wConvKAddr, GM_ADDR wConvVAddr,
    GM_ADDR cuSeqlensAddr,
    GM_ADDR dqOutAddr, GM_ADDR dkOutAddr, GM_ADDR dvOutAddr,
    GM_ADDR dwConvQAddr, GM_ADDR dwConvKAddr, GM_ADDR dwConvVAddr,
    GM_ADDR dwPartialAddr,
    GM_ADDR convStateInAddr, bool hasConvState,
    uint32_t headOffset, uint32_t headCount, uint32_t totalHeads,
    uint32_t S, uint32_t seqNum, bool isVarLen,
    uint32_t numTokenBlocks,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || headCount == 0U || S == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  const bool denseWide = (!isVarLen) && ((headCount & 1U) == 0U) && ((totalHeads & 1U) == 0U);
  const uint32_t HT = denseWide ? 2U : (((headCount & 3U) == 0U && (totalHeads & 3U) == 0U) ? 4U : 1U);
  const uint32_t BT = denseWide ? 56U : 28U;   // dense: 56 (halves halo & VF calls); varlen: 28 (28+3<=32 resetMask)
  const uint32_t XWIN = BT + 6U;               // 62 (dense) or 34 (varlen)
  const uint32_t DYWIN = BT + 3U;              // 59 (dense) or 31 (varlen)
  const uint32_t DZWIN = denseWide ? 60U : 32U;
  const uint32_t cTileBuf = HT * D;
  const uint32_t nTB = (numTokenBlocks > 1U && dwPartialAddr != nullptr) ? numTokenBlocks : 1U;
  const uint16_t rowBlocks32B = static_cast<uint16_t>((D * sizeof(bfloat16_t)) / 32U);  // 8
  const uint16_t htBlocks32B = static_cast<uint16_t>(HT * rowBlocks32B);                // 32, 16, or 8
  const uint16_t htTokStride32B = static_cast<uint16_t>((totalHeads - HT) * rowBlocks32B);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // Compact UB layout (denseWide HT=2,BT=56: ~219.5 KiB; varlen HT=4,BT=28: ~225 KiB; both <= 256 KiB).
  const uint32_t xSlotB   = ((XWIN * cTileBuf * sizeof(bfloat16_t)) + 511U) & ~511U;
  const uint32_t dySlotB  = ((DYWIN * cTileBuf * sizeof(bfloat16_t)) + 511U) & ~511U;
  const uint32_t dxSlotB  = ((BT * cTileBuf * sizeof(bfloat16_t)) + 511U) & ~511U;
  const uint32_t dzSlotB  = DZWIN * D * sizeof(float);
  const uint32_t wTapB    = HT * 4U * D * sizeof(float);
  const uint32_t wRawBfB  = HT * 4U * D * sizeof(bfloat16_t);
  const uint32_t uX0      = 0U;
  const uint32_t uX1      = uX0      + xSlotB;
  const uint32_t uDy0     = uX1      + xSlotB;
  const uint32_t uDy1     = uDy0     + dySlotB;
  const uint32_t uDx0     = uDy1     + dySlotB;
  const uint32_t uDx1     = uDx0     + dxSlotB;
  const uint32_t uDzFp    = uDx1     + dxSlotB;
  const uint32_t uWTapFp  = uDzFp    + dzSlotB;
  const uint32_t uDwAccFp = uWTapFp  + wTapB;
  const uint32_t uWRawBf  = uDwAccFp + wTapB;
  const uint32_t uWRawFp  = uWRawBf  + wRawBfB;
  const uint32_t uGatherO = uWRawFp  + 2048U;
  pipe.InitBuffer(buf, uGatherO + 512U + 512U);

  auto xBf0     = buf.GetWithOffset<bfloat16_t>(XWIN * cTileBuf, uX0);
  auto xBf1     = buf.GetWithOffset<bfloat16_t>(XWIN * cTileBuf, uX1);
  auto dyBf0    = buf.GetWithOffset<bfloat16_t>(DYWIN * cTileBuf, uDy0);
  auto dyBf1    = buf.GetWithOffset<bfloat16_t>(DYWIN * cTileBuf, uDy1);
  auto dxBf0    = buf.GetWithOffset<bfloat16_t>(BT * cTileBuf, uDx0);
  auto dxBf1    = buf.GetWithOffset<bfloat16_t>(BT * cTileBuf, uDx1);
  auto dzFp     = buf.GetWithOffset<float>(DZWIN * D, uDzFp);
  auto wTapFp   = buf.GetWithOffset<float>(HT * 4U * D, uWTapFp);
  auto dwAccFp  = buf.GetWithOffset<float>(HT * 4U * D, uDwAccFp);
  auto wRawBf   = buf.GetWithOffset<bfloat16_t>(HT * 4U * D, uWRawBf);
  auto wRawFp   = buf.GetWithOffset<float>(4U * D, uWRawFp);
  auto gatherOf = buf.GetWithOffset<uint32_t>(D, uGatherO);

  for (uint32_t i = 0U; i < D; ++i) {
    gatherOf.SetValue(i, i * 4U * static_cast<uint32_t>(sizeof(float)));
  }
  PipeBarrier<PIPE_ALL>();

  GM_ADDR xAddrs[3]   = {qRawAddr, kRawAddr, vRawAddr};
  GM_ADDR dyAddrs[3]  = {dqConvAddr, dkConvAddr, dvConvAddr};
  GM_ADDR wAddrs[3]   = {wConvQAddr, wConvKAddr, wConvVAddr};
  GM_ADDR dxAddrs[3]  = {dqOutAddr, dkOutAddr, dvOutAddr};
  GM_ADDR dwAddrs[3]  = {dwConvQAddr, dwConvKAddr, dwConvVAddr};
  const __gm__ int64_t *cuGm = isVarLen ? reinterpret_cast<const __gm__ int64_t *>(cuSeqlensAddr) : nullptr;
  __gm__ float *dwPartBase = (nTB > 1U) ? reinterpret_cast<__gm__ float *>(dwPartialAddr) : nullptr;

  const uint32_t numHeadGroups = headCount / HT;
  const uint32_t totalTasks = 3U * numHeadGroups * nTB;

  TEventID evInM2V[2]  = {pipe.AllocEventID<HardEvent::MTE2_V>(), pipe.AllocEventID<HardEvent::MTE2_V>()};
  TEventID evInVM2[2]  = {pipe.AllocEventID<HardEvent::V_MTE2>(), pipe.AllocEventID<HardEvent::V_MTE2>()};
  TEventID evOutVM3[2] = {pipe.AllocEventID<HardEvent::V_MTE3>(), pipe.AllocEventID<HardEvent::V_MTE3>()};
  TEventID evOutM3V[2] = {pipe.AllocEventID<HardEvent::MTE3_V>(), pipe.AllocEventID<HardEvent::MTE3_V>()};

  uint32_t loadedWhich = 0xFFFFFFFFU;
  uint32_t loadedHg = 0xFFFFFFFFU;

  for (uint32_t taskIdx = logicalWorker; taskIdx < totalTasks; taskIdx += logicalWorkers) {
    const uint32_t tb = taskIdx % nTB;
    const uint32_t tmp = taskIdx / nTB;
    const uint32_t hg = tmp % numHeadGroups;
    const uint32_t which = tmp / numHeadGroups;
    const uint32_t hBase = headOffset + hg * HT;

    const uint32_t tbBase = S / nTB;
    const uint32_t tbRem = S % nTB;
    const uint32_t tokBegin = tb * tbBase + (tb < tbRem ? tb : tbRem);
    const uint32_t tokCount = tbBase + (tb < tbRem ? 1U : 0U);
    const uint32_t tokEnd = tokBegin + tokCount;

    AscendC::Duplicate<float>(dwAccFp, 0.0f, HT * 4U * D);
    if (tokCount > 0U) {
      if (which != loadedWhich || hg != loadedHg) {
        GlobalTensor<bfloat16_t> wGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wAddrs[which]) +
                            static_cast<uint64_t>(hBase) * D * 4ULL, HT * 4U * D);
        AscendC::DataCopy(wRawBf, wGm, HT * 4U * D);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t hi = 0U; hi < HT; ++hi) {
          AscendC::Cast(wRawFp, wRawBf[hi * 4U * D], RoundMode::CAST_NONE, 4U * D);
          PipeBarrier<PIPE_V>();
          for (uint32_t tap = 0U; tap < 4U; ++tap) {
            AscendC::Gather(wTapFp[(hi * 4U + tap) * D], wRawFp, gatherOf,
                            tap * static_cast<uint32_t>(sizeof(float)), D);
          }
          PipeBarrier<PIPE_V>();
        }
        loadedWhich = which;
        loadedHg = hg;
      }
      PipeBarrier<PIPE_ALL>();

      __gm__ bfloat16_t *xBase  = reinterpret_cast<__gm__ bfloat16_t *>(xAddrs[which]);
      __gm__ bfloat16_t *dyBase = reinterpret_cast<__gm__ bfloat16_t *>(dyAddrs[which]);
      __gm__ bfloat16_t *dxBase = reinterpret_cast<__gm__ bfloat16_t *>(dxAddrs[which]);
      const uint32_t numRowBlocks = (tokCount + BT - 1U) / BT;

      SetFlag<HardEvent::V_MTE2>(evInVM2[0]);
      SetFlag<HardEvent::V_MTE2>(evInVM2[1]);
      SetFlag<HardEvent::MTE3_V>(evOutM3V[0]);
      SetFlag<HardEvent::MTE3_V>(evOutM3V[1]);

      {
        const uint32_t curT0 = (tokCount < BT) ? tokCount : BT;
        const uint32_t ext0 = (S - tokBegin < curT0 + 3U) ? (S - tokBegin) : (curT0 + 3U);
        WaitFlag<HardEvent::V_MTE2>(evInVM2[0]);
        IssueShortConvBwdLoad950(xBf0, dyBf0, xBase, dyBase, convStateInAddr, hasConvState, which,
                                 hBase, totalHeads, HT, tokBegin, ext0,
                                 rowBlocks32B, htBlocks32B, htTokStride32B, evInM2V[0]);
      }

      for (uint32_t rb = 0U; rb < numRowBlocks; ++rb) {
        const uint32_t curSlot = rb & 1U;
        const uint32_t nextSlot = curSlot ^ 1U;
        const uint32_t rStart = tokBegin + rb * BT;
        const uint32_t curT = (tokEnd - rStart < BT) ? (tokEnd - rStart) : BT;
        const uint32_t totalValidExt = (S - rStart < curT + 3U) ? (S - rStart) : (curT + 3U);

        if (rb + 1U < numRowBlocks) {
          const uint32_t nStart = tokBegin + (rb + 1U) * BT;
          const uint32_t nCurT = (tokEnd - nStart < BT) ? (tokEnd - nStart) : BT;
          const uint32_t nExt = (S - nStart < nCurT + 3U) ? (S - nStart) : (nCurT + 3U);
          WaitFlag<HardEvent::V_MTE2>(evInVM2[nextSlot]);
          IssueShortConvBwdLoad950(
              (nextSlot == 0U) ? xBf0 : xBf1,
              (nextSlot == 0U) ? dyBf0 : dyBf1,
              xBase, dyBase, convStateInAddr, hasConvState, which,
              hBase, totalHeads, HT, nStart, nExt,
              rowBlocks32B, htBlocks32B, htTokStride32B, evInM2V[nextSlot]);
        }

        uint16_t validHalo = 0U;
        uint32_t resetMask = 0U;
        ComputeVarlenBwdHaloAndResetMask950(cuGm, seqNum, rStart, totalValidExt, isVarLen,
                                            hasConvState, convStateInAddr != nullptr,
                                            validHalo, resetMask);

        auto xBf  = (curSlot == 0U) ? xBf0  : xBf1;
        auto dyBf = (curSlot == 0U) ? dyBf0 : dyBf1;
        auto dxBf = (curSlot == 0U) ? dxBf0 : dxBf1;

        WaitFlag<HardEvent::MTE2_V>(evInM2V[curSlot]);
        WaitFlag<HardEvent::MTE3_V>(evOutM3V[curSlot]);

        auto *xPtr = reinterpret_cast<__ubuf__ bfloat16_t *>(xBf.GetPhyAddr());
        auto *dyPtr = reinterpret_cast<__ubuf__ bfloat16_t *>(dyBf.GetPhyAddr());
        auto *wTapBase = reinterpret_cast<__ubuf__ float *>(wTapFp.GetPhyAddr());
        auto *dwAccBase = reinterpret_cast<__ubuf__ float *>(dwAccFp.GetPhyAddr());
        auto *dzPtr = reinterpret_cast<__ubuf__ float *>(dzFp.GetPhyAddr());
        auto *dxPtr = reinterpret_cast<__ubuf__ bfloat16_t *>(dxBf.GetPhyAddr());
        const uint32_t cTile = static_cast<uint32_t>(HT) * D;
        if (resetMask == 0U) {
          for (uint16_t hi = 0U; hi < static_cast<uint16_t>(HT); ++hi) {
            // Pass 2 of the previous head still reads the shared dz tile.
            if (hi != 0U) PipeBarrier<PIPE_V>();
            const uint32_t hOff = static_cast<uint32_t>(hi) * D;
            __ubuf__ float *wTapH = wTapBase + static_cast<uint32_t>(hi) * 4U * D;
            __ubuf__ float *dwAccH = dwAccBase + static_cast<uint32_t>(hi) * 4U * D;
            VF_CALL<RegDetail::ShortConvSiluBwdPass1AHeadVf<false>>(
                xPtr, dyPtr, wTapH, dzPtr,
                static_cast<uint16_t>(totalValidExt), cTile, hOff, validHalo, 0U);
            PipeBarrier<PIPE_V>();
            VF_CALL<RegDetail::ShortConvSiluBwdPass1BHeadVf<false>>(
                xPtr, dzPtr, dwAccH,
                static_cast<uint16_t>(curT), cTile, hOff, validHalo, 0U);
            VF_CALL<RegDetail::ShortConvSiluBwdPass2HeadVf<false>>(
                dzPtr, wTapH, dxPtr,
                static_cast<uint16_t>(curT), static_cast<uint16_t>(totalValidExt), cTile, hOff, 0U);
          }
        } else {
          for (uint16_t hi = 0U; hi < static_cast<uint16_t>(HT); ++hi) {
            // Pass 2 of the previous head still reads the shared dz tile.
            if (hi != 0U) PipeBarrier<PIPE_V>();
            const uint32_t hOff = static_cast<uint32_t>(hi) * D;
            __ubuf__ float *wTapH = wTapBase + static_cast<uint32_t>(hi) * 4U * D;
            __ubuf__ float *dwAccH = dwAccBase + static_cast<uint32_t>(hi) * 4U * D;
            VF_CALL<RegDetail::ShortConvSiluBwdPass1AHeadVf<true>>(
                xPtr, dyPtr, wTapH, dzPtr,
                static_cast<uint16_t>(totalValidExt), cTile, hOff, validHalo, resetMask);
            PipeBarrier<PIPE_V>();
            VF_CALL<RegDetail::ShortConvSiluBwdPass1BHeadVf<true>>(
                xPtr, dzPtr, dwAccH,
                static_cast<uint16_t>(curT), cTile, hOff, validHalo, resetMask);
            VF_CALL<RegDetail::ShortConvSiluBwdPass2HeadVf<true>>(
                dzPtr, wTapH, dxPtr,
                static_cast<uint16_t>(curT), static_cast<uint16_t>(totalValidExt), cTile, hOff, resetMask);
          }
        }

        SetFlag<HardEvent::V_MTE2>(evInVM2[curSlot]);
        SetFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);
        WaitFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);

        GlobalTensor<bfloat16_t> dxGm;
        dxGm.SetGlobalBuffer(
            dxBase + static_cast<uint64_t>(rStart) * totalHeads * D + static_cast<uint64_t>(hBase) * D,
            static_cast<uint64_t>(curT) * totalHeads * D);
        DataCopyParams pOut{static_cast<uint16_t>(curT), htBlocks32B, static_cast<uint16_t>(0U), htTokStride32B};
        AscendC::DataCopy(dxGm, dxBf, pOut);
        SetFlag<HardEvent::MTE3_V>(evOutM3V[curSlot]);
      }

      WaitFlag<HardEvent::V_MTE2>(evInVM2[0]);
      WaitFlag<HardEvent::V_MTE2>(evInVM2[1]);
      WaitFlag<HardEvent::MTE3_V>(evOutM3V[0]);
      WaitFlag<HardEvent::MTE3_V>(evOutM3V[1]);
    }
    PipeBarrier<PIPE_ALL>();

    if (nTB > 1U) {
      // Write FP32 partial [HT, 4, 128] -> dwPartial[tb, which, hBase..hBase+HT-1, 4, 128]
      const uint64_t partOff =
          ((static_cast<uint64_t>(tb) * 3ULL + which) * totalHeads + hBase) * 4ULL * D;
      GlobalTensor<float> pGm;
      pGm.SetGlobalBuffer(dwPartBase + partOff, HT * 4U * D);
      AscendC::DataCopy(pGm, dwAccFp, HT * 4U * D);
      PipeBarrier<PIPE_ALL>();
    } else {
      for (uint32_t hi = 0U; hi < HT; ++hi) {
        const uint32_t hOff4 = hi * 4U * D;
        for (uint32_t c = 0U; c < D; ++c) {
          wRawFp.SetValue(c * 4U + 0U, dwAccFp.GetValue(hOff4 + 0U * D + c));
          wRawFp.SetValue(c * 4U + 1U, dwAccFp.GetValue(hOff4 + 1U * D + c));
          wRawFp.SetValue(c * 4U + 2U, dwAccFp.GetValue(hOff4 + 2U * D + c));
          wRawFp.SetValue(c * 4U + 3U, dwAccFp.GetValue(hOff4 + 3U * D + c));
        }
        PipeBarrier<PIPE_ALL>();
        AscendC::Cast(wRawBf[hOff4], wRawFp, RoundMode::CAST_RINT, 4U * D);
        PipeBarrier<PIPE_ALL>();
      }
      GlobalTensor<bfloat16_t> dwGm;
      dwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dwAddrs[which]) +
                           static_cast<uint64_t>(hBase) * D * 4ULL, HT * 4U * D);
      AscendC::DataCopy(dwGm, wRawBf, HT * 4U * D);
      PipeBarrier<PIPE_ALL>();
    }
  }

  pipe.ReleaseEventID<HardEvent::MTE2_V>(evInM2V[0]);
  pipe.ReleaseEventID<HardEvent::MTE2_V>(evInM2V[1]);
  pipe.ReleaseEventID<HardEvent::V_MTE2>(evInVM2[0]);
  pipe.ReleaseEventID<HardEvent::V_MTE2>(evInVM2[1]);
  pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[0]);
  pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[1]);
  pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[0]);
  pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[1]);
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

// Deterministic vectorized reduction of split-token ShortConv weight grad partials:
// dwPartial[tb, which, h, 4, 128] FP32 -> dwConv{Q,K,V}[h, 128, 4] BF16 (or FP32 packParamBase when non-null).
__aicore__ __attribute__((noinline)) void RunKda950ReduceConvWeightGradAiv(
    GM_ADDR dwPartialAddr,
    GM_ADDR dwConvQAddr, GM_ADDR dwConvKAddr, GM_ADDR dwConvVAddr,
    uint32_t totalHeads, uint32_t numTokenBlocks,
    uint32_t logicalWorker, uint32_t logicalWorkers,
    __gm__ float *packParamBase = nullptr) {
  using namespace AscendC;
  if (dwPartialAddr == nullptr || totalHeads == 0U || numTokenBlocks == 0U ||
      logicalWorkers == 0U || logicalWorker >= logicalWorkers) {
    return;
  }
  constexpr uint32_t D = 128U;
  constexpr uint32_t ELEMS = 4U * D;
  constexpr uint32_t MAX_BATCH = 8U;
  GM_ADDR dwAddrs[3] = {dwConvQAddr, dwConvKAddr, dwConvVAddr};
  __gm__ float *partBase = reinterpret_cast<__gm__ float *>(dwPartialAddr);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uAcc    = 0U;                            // 2048B
  const uint32_t uBatch  = uAcc   + 2048U;                // 8 * 2048B = 16384B
  const uint32_t uOut    = uBatch + MAX_BATCH * 2048U;    // 2048B
  const uint32_t uBf     = uOut   + 2048U;                // 1024B
  const uint32_t uTIdx   = uBf    + 1024U;                // 512 * 4B = 2048B
  pipe.InitBuffer(buf, uTIdx + 2048U + 512U);

  auto accFp   = buf.GetWithOffset<float>(ELEMS, uAcc);
  auto batchFp = buf.GetWithOffset<float>(MAX_BATCH * ELEMS, uBatch);
  auto outFp   = buf.GetWithOffset<float>(ELEMS, uOut);
  auto outBf   = buf.GetWithOffset<bfloat16_t>(ELEMS, uBf);
  auto tIdx    = buf.GetWithOffset<uint32_t>(ELEMS, uTIdx);

  // Vectorized [4, 128] -> [128, 4] gather index table (byte offsets into accFp)
  for (uint32_t c = 0U; c < D; ++c) {
    tIdx.SetValue(c * 4U + 0U, (0U * D + c) * static_cast<uint32_t>(sizeof(float)));
    tIdx.SetValue(c * 4U + 1U, (1U * D + c) * static_cast<uint32_t>(sizeof(float)));
    tIdx.SetValue(c * 4U + 2U, (2U * D + c) * static_cast<uint32_t>(sizeof(float)));
    tIdx.SetValue(c * 4U + 3U, (3U * D + c) * static_cast<uint32_t>(sizeof(float)));
  }
  PipeBarrier<PIPE_ALL>();

  TEventID evM2V = pipe.AllocEventID<HardEvent::MTE2_V>();
  TEventID evVM2 = pipe.AllocEventID<HardEvent::V_MTE2>();
  TEventID evVM3 = pipe.AllocEventID<HardEvent::V_MTE3>();
  TEventID evM3V = pipe.AllocEventID<HardEvent::MTE3_V>();
  SetFlag<HardEvent::V_MTE2>(evVM2);
  SetFlag<HardEvent::MTE3_V>(evM3V);

  const uint32_t totalHeadTasks = 3U * totalHeads;
  for (uint32_t hTask = logicalWorker; hTask < totalHeadTasks; hTask += logicalWorkers) {
    const uint32_t which = hTask / totalHeads;
    const uint32_t h = hTask % totalHeads;
    AscendC::Duplicate<float>(accFp, 0.0f, ELEMS);
    PipeBarrier<PIPE_V>();
    for (uint32_t tb0 = 0U; tb0 < numTokenBlocks; tb0 += MAX_BATCH) {
      const uint32_t cnt = (numTokenBlocks - tb0 < MAX_BATCH) ? (numTokenBlocks - tb0) : MAX_BATCH;
      WaitFlag<HardEvent::V_MTE2>(evVM2);
      for (uint32_t i = 0U; i < cnt; ++i) {
        const uint64_t off = ((static_cast<uint64_t>(tb0 + i) * 3ULL + which) * totalHeads + h) * ELEMS;
        GlobalTensor<float> pGm;
        pGm.SetGlobalBuffer(partBase + off, ELEMS);
        AscendC::DataCopy(batchFp[i * ELEMS], pGm, ELEMS);
      }
      SetFlag<HardEvent::MTE2_V>(evM2V);
      WaitFlag<HardEvent::MTE2_V>(evM2V);
      for (uint32_t i = 0U; i < cnt; ++i) {
        AscendC::Add(accFp, accFp, batchFp[i * ELEMS], ELEMS);
        PipeBarrier<PIPE_V>();
      }
      SetFlag<HardEvent::V_MTE2>(evVM2);
    }
    WaitFlag<HardEvent::MTE3_V>(evM3V);
    AscendC::Gather(outFp, accFp, tIdx, 0U, ELEMS);
    if (packParamBase != nullptr) {
      SetFlag<HardEvent::V_MTE3>(evVM3);
      WaitFlag<HardEvent::V_MTE3>(evVM3);
      GlobalTensor<float> pDstGm;
      pDstGm.SetGlobalBuffer(
          packParamBase + (static_cast<uint64_t>(which) * totalHeads + h) * ELEMS, ELEMS);
      AscendC::DataCopy(pDstGm, outFp, ELEMS);
    } else {
      PipeBarrier<PIPE_V>();
      AscendC::Cast(outBf, outFp, RoundMode::CAST_RINT, ELEMS);
      SetFlag<HardEvent::V_MTE3>(evVM3);
      WaitFlag<HardEvent::V_MTE3>(evVM3);
      GlobalTensor<bfloat16_t> dwGm;
      dwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dwAddrs[which]) +
                           static_cast<uint64_t>(h) * ELEMS, ELEMS);
      AscendC::DataCopy(dwGm, outBf, ELEMS);
    }
    SetFlag<HardEvent::MTE3_V>(evM3V);
  }
  WaitFlag<HardEvent::V_MTE2>(evVM2);
  WaitFlag<HardEvent::MTE3_V>(evM3V);
  pipe.ReleaseEventID<HardEvent::MTE2_V>(evM2V);
  pipe.ReleaseEventID<HardEvent::V_MTE2>(evVM2);
  pipe.ReleaseEventID<HardEvent::V_MTE3>(evVM3);
  pipe.ReleaseEventID<HardEvent::MTE3_V>(evM3V);
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

// Fused tail helper 1: Beta sigmoid backward dBeta_out = bf16(dBeta_eff * s * (1 - s)).
__aicore__ __attribute__((noinline)) void RunKda950BetaSigmoidBwdAiv(
    GM_ADDR dBetaEffAddr, GM_ADDR betaRawAddr, GM_ADDR dBetaOutAddr,
    uint64_t totalElems, uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (dBetaEffAddr == nullptr || betaRawAddr == nullptr || dBetaOutAddr == nullptr ||
      totalElems == 0ULL || logicalWorkers == 0U || logicalWorker >= logicalWorkers) {
    return;
  }
  constexpr uint32_t TILE_ELEMS = 1024U;
  const uint64_t totalBlocks = (totalElems + TILE_ELEMS - 1ULL) / TILE_ELEMS;

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uDbEff = 0U;                // 4096B
  const uint32_t uBRaw  = uDbEff + 4096U;    // 2048B
  const uint32_t uDbOut = uBRaw  + 2048U;    // 2048B
  pipe.InitBuffer(buf, uDbOut + 2048U + 512U);

  auto dbEffFp = buf.GetWithOffset<float>(TILE_ELEMS, uDbEff);
  auto bRawBf  = buf.GetWithOffset<bfloat16_t>(TILE_ELEMS, uBRaw);
  auto dbOutBf = buf.GetWithOffset<bfloat16_t>(TILE_ELEMS, uDbOut);

  __gm__ float *dbEffBase      = reinterpret_cast<__gm__ float *>(dBetaEffAddr);
  __gm__ bfloat16_t *bRawBase  = reinterpret_cast<__gm__ bfloat16_t *>(betaRawAddr);
  __gm__ bfloat16_t *dbOutBase = reinterpret_cast<__gm__ bfloat16_t *>(dBetaOutAddr);

  for (uint64_t blk = logicalWorker; blk < totalBlocks; blk += logicalWorkers) {
    const uint64_t off = blk * TILE_ELEMS;
    const uint32_t cur = static_cast<uint32_t>((totalElems - off < TILE_ELEMS) ? (totalElems - off) : TILE_ELEMS);
    const uint16_t numChunks128 = static_cast<uint16_t>((cur + 127U) / 128U);

    GlobalTensor<float> dbGm;
    GlobalTensor<bfloat16_t> bGm, outGm;
    dbGm.SetGlobalBuffer(dbEffBase + off, cur);
    bGm.SetGlobalBuffer(bRawBase + off, cur);
    outGm.SetGlobalBuffer(dbOutBase + off, cur);

    DataCopyExtParams fpExt{1U, static_cast<uint32_t>(cur * sizeof(float)), 0U, 0U, 0U};
    DataCopyPadExtParams<float> fpPad{true, 0U, 0U, 0.0f};
    DataCopyExtParams bfExt{1U, static_cast<uint32_t>(cur * sizeof(bfloat16_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<bfloat16_t> bfPad{true, 0U, 0U, static_cast<bfloat16_t>(0)};
    AscendC::DataCopyPad(dbEffFp, dbGm, fpExt, fpPad);
    AscendC::DataCopyPad(bRawBf, bGm, bfExt, bfPad);
    PipeBarrier<PIPE_ALL>();

    VF_CALL<RegDetail::BetaSigmoidBwd128Vf>(
        reinterpret_cast<__ubuf__ float *>(dbEffFp.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t *>(bRawBf.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t *>(dbOutBf.GetPhyAddr()),
        numChunks128);
    PipeBarrier<PIPE_ALL>();

    AscendC::DataCopyPad(outGm, dbOutBf, bfExt);
    PipeBarrier<PIPE_ALL>();
  }
  pipe.Destroy();
}

// Fused tail helper 2: Deterministic reduction of d_o_norm_w partials [normWorkers, 128] -> BF16[128] or FP32[128].
__aicore__ __attribute__((noinline)) void RunKda950ReduceNormWeightGradAiv(
    GM_ADDR partialsAddr, GM_ADDR dONormWOutAddr, uint32_t normWorkers, uint32_t logicalWorker,
    __gm__ float *packNormFpDst = nullptr) {
  using namespace AscendC;
  if (logicalWorker != 0U || partialsAddr == nullptr || normWorkers == 0U ||
      (dONormWOutAddr == nullptr && packNormFpDst == nullptr)) {
    return;
  }
  constexpr uint32_t D = 128U;
  constexpr uint32_t MAX_W = 128U;
  const uint32_t nW = (normWorkers > MAX_W) ? MAX_W : normWorkers;

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uPart = 0U;
  const uint32_t uOut  = MAX_W * D * sizeof(float);  // 65536B
  pipe.InitBuffer(buf, uOut + 512U);

  auto partFp = buf.GetWithOffset<float>(MAX_W * D, uPart);
  auto outFp  = buf.GetWithOffset<float>(D, uOut);
  auto outBf  = buf.GetWithOffset<bfloat16_t>(D, uOut);

  GlobalTensor<float> pGm;
  pGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partialsAddr), nW * D);
  AscendC::DataCopy(partFp, pGm, nW * D);
  PipeBarrier<PIPE_ALL>();

  if (packNormFpDst != nullptr) {
    VF_CALL<RegDetail::ReduceNormWeightGradFp32Vf>(
        reinterpret_cast<__ubuf__ float *>(partFp.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(outFp.GetPhyAddr()),
        static_cast<uint16_t>(nW));
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer(packNormFpDst, D);
    AscendC::DataCopy(outGm, outFp, D);
  } else {
    VF_CALL<RegDetail::ReduceNormWeightGradVf>(
        reinterpret_cast<__ubuf__ float *>(partFp.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t *>(outBf.GetPhyAddr()),
        static_cast<uint16_t>(nW));
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<bfloat16_t> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dONormWOutAddr), D);
    AscendC::DataCopy(outGm, outBf, D);
  }
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

}  // namespace MulticoreKda950

#endif  // __NPU_ARCH__ == 3510 && !__DAV_CUBE__

#endif  // HYPER_MULTICORE_KDA950_OUTER_BWD_H_
