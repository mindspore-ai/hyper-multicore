/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under CANN Open Software License Agreement Version 1.0.
 */
// FP32 piecewise SiTU on packed BF16 gate and up projections.
#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_PACKED_ACTIVATION_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_PACKED_ACTIVATION_H_
namespace PackedActivation {
using AscendC::CMPMODE;
using AscendC::CopyRepeatParams;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::PipeBarrier;
using AscendC::QuePosition;
using AscendC::ReduceOrder;
using AscendC::RoundMode;
using AscendC::SetFlag;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TQue;
using AscendC::WaitFlag;

template <bool Back, int W, int R>
class PackedSiTUOp {
 public:
  static constexpr int N = R * W;
  static constexpr int W2 = 2 * W;

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR dy, GM_ADDR out, int64_t rows) {
    xG.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    if constexpr (Back) {
      dG.SetGlobalBuffer((__gm__ bfloat16_t*)dy);
      dxG.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    } else {
      yG.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    }
    // Each HMC worker owns exactly the interval passed by the scheduler.
    rStart = 0;
    rEnd = rows;
    nTiles = (rEnd > rStart) ? ((rEnd - rStart + R - 1) / R) : 0;

    pipe.InitBuffer(qIn, 2, N * 2 * 2);
    pipe.InitBuffer(bufGf, N * 4);
    pipe.InitBuffer(bufUf, N * 4);
    pipe.InitBuffer(bufT1, N * 4);
    pipe.InitBuffer(bufT2, N * 4);
    pipe.InitBuffer(bufRed, 512 * 4);
    if constexpr (Back) {
      pipe.InitBuffer(qD, 2, N * 2);
      pipe.InitBuffer(qOut, 2, N * 2 * 2);
      pipe.InitBuffer(bufSig, N * 4);
      pipe.InitBuffer(bufDy, N * 4);
    } else {
      pipe.InitBuffer(qOut, 2, N * 2);
    }
  }

  __aicore__ inline void CopyIn(int64_t tIdx) {
    int64_t r = rStart + tIdx * R;
    int curR = (r + R <= rEnd) ? R : static_cast<int>(rEnd - r);
    auto xIn = qIn.AllocTensor<bfloat16_t>();
    DataCopy(xIn, xG[r * W2], curR * W2);
    qIn.EnQue(xIn);
    if constexpr (Back) {
      auto dIn = qD.AllocTensor<bfloat16_t>();
      DataCopy(dIn, dG[r * W], curR * W);
      qD.EnQue(dIn);
    }
  }

  __aicore__ inline void ApplyLimitValue(LocalTensor<float>& x, LocalTensor<float>& t1,
                                         LocalTensor<float>& t2,
                                         float th, float inv_th, int n) {
    Maxs(t1, x, -th, n);
    PipeBarrier<PIPE_V>();
    Mins(t1, t1, th, n);
    PipeBarrier<PIPE_V>();
    Sub(t2, x, t1, n);
    PipeBarrier<PIPE_V>();
    Muls(t2, t2, inv_th, n);
    PipeBarrier<PIPE_V>();
    Tanh(t2, t2, n);
    PipeBarrier<PIPE_V>();
    Axpy(t1, t2, th, n);
    PipeBarrier<PIPE_V>();
    DataCopy(x, t1, n);
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void ComputeLimitSlope(LocalTensor<float>& raw, LocalTensor<float>& outSlope,
                                           LocalTensor<float>& tmp, float th, float inv_th, int n) {
    Maxs(tmp, raw, -th, n);
    PipeBarrier<PIPE_V>();
    Mins(tmp, tmp, th, n);
    PipeBarrier<PIPE_V>();
    Sub(outSlope, raw, tmp, n);
    PipeBarrier<PIPE_V>();
    Muls(outSlope, outSlope, inv_th, n);
    PipeBarrier<PIPE_V>();
    Tanh(outSlope, outSlope, n);
    PipeBarrier<PIPE_V>();
    Mul(outSlope, outSlope, outSlope, n);
    PipeBarrier<PIPE_V>();
    Muls(outSlope, outSlope, -1.0f, n);
    PipeBarrier<PIPE_V>();
    Adds(outSlope, outSlope, 1.0f, n);
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void LimitBlocks(LocalTensor<float>& values, LocalTensor<float>& t1, LocalTensor<float>& t2,
                                      uint64_t maskLo, uint64_t maskHi, float limit, float inverse, int curN) {
    int totSlow = __builtin_popcountll(maskLo) + __builtin_popcountll(maskHi);
    if (totSlow > 32) {
      ApplyLimitValue(values, t1, t2, limit, inverse, curN);
    } else {
      uint8_t blk[32];
      int k = 0;
      uint64_t m = maskLo;
      while (m) {
        int b = __builtin_ctzll(m);
        m &= (m - 1ULL);
        blk[k] = (uint8_t)b;
        Copy(t1[k * 64], values[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
        ++k;
      }
      m = maskHi;
      while (m) {
        int b = 64 + __builtin_ctzll(m);
        m &= (m - 1ULL);
        blk[k] = (uint8_t)b;
        Copy(t1[k * 64], values[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
        ++k;
      }
      PipeBarrier<PIPE_V>();
      auto t1Hi = t1[2048];
      ApplyLimitValue(t1, t1Hi, t2, limit, inverse, k * 64);
      for (int j = 0; j < k; ++j) {
        Copy(values[static_cast<int>(blk[j]) * 64], t1[j * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
      }
      PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ inline void ScaleGateBlocks(LocalTensor<float>& t1, LocalTensor<float>& uf, LocalTensor<float>& slopeG,
                                        const uint8_t* blk, int totSlow) {
    int k64 = totSlow * 64;
    for (int j = 0; j < totSlow; ++j) {
      Copy(uf[j * 64], t1[static_cast<int>(blk[j]) * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
    }
    PipeBarrier<PIPE_V>();
    Mul(uf, uf, slopeG, k64);
    PipeBarrier<PIPE_V>();
    for (int j = 0; j < totSlow; ++j) {
      Copy(t1[static_cast<int>(blk[j]) * 64], uf[j * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
    }
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void BackwardGate(LocalTensor<bfloat16_t>& xIn, LocalTensor<bfloat16_t>& dInPre,
                                      LocalTensor<bfloat16_t>& dxOut, uint64_t maskG0, uint64_t maskG1, int curR) {
    int curN = curR * W;
    auto gf = bufGf.Get<float>();
    auto uf = bufUf.Get<float>();
    auto t1 = bufT1.Get<float>();
    auto t2 = bufT2.Get<float>();
    auto sig = bufSig.Get<float>();
    auto dyf = bufDy.Get<float>();
    // Common training path (|g|>4, |u|<=25): compact 64-elem Tanh + slopeG only on blocks > 4.0!
    qIn.FreeTensor(xIn);
    auto slopeG = dxOut.ReinterpretCast<float>();
    int totSlow = __builtin_popcountll(maskG0) + __builtin_popcountll(maskG1);
    uint8_t blk[24];
    bool fullSlow = (totSlow > 24);
    if (fullSlow) {
      Maxs(t1, gf, -4.0f, curN);
      PipeBarrier<PIPE_V>();
      Mins(t1, t1, 4.0f, curN);
      PipeBarrier<PIPE_V>();
      Sub(t2, gf, t1, curN);
      PipeBarrier<PIPE_V>();
      Muls(t2, t2, 0.25f, curN);
      PipeBarrier<PIPE_V>();
      Tanh(t2, t2, curN);
      PipeBarrier<PIPE_V>();
      Axpy(t1, t2, 4.0f, curN);
      Mul(slopeG, t2, t2, curN);
      PipeBarrier<PIPE_V>();
      DataCopy(gf, t1, curN);
      Muls(slopeG, slopeG, -1.0f, curN);
      PipeBarrier<PIPE_V>();
      Adds(slopeG, slopeG, 1.0f, curN);
      PipeBarrier<PIPE_V>();
    } else {
      int k = 0;
      uint64_t m = maskG0;
      while (m) {
        int b = __builtin_ctzll(m);
        m &= (m - 1ULL);
        blk[k] = (uint8_t)b;
        Copy(t1[2048 + k * 64], gf[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
        ++k;
      }
      m = maskG1;
      while (m) {
        int b = 64 + __builtin_ctzll(m);
        m &= (m - 1ULL);
        blk[k] = (uint8_t)b;
        Copy(t1[2048 + k * 64], gf[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
        ++k;
      }
      PipeBarrier<PIPE_V>();
      int k64 = k * 64;
      Maxs(t1, t1[2048], -4.0f, k64);
      PipeBarrier<PIPE_V>();
      Mins(t1, t1, 4.0f, k64);
      PipeBarrier<PIPE_V>();
      Sub(t2, t1[2048], t1, k64);
      PipeBarrier<PIPE_V>();
      Muls(t2, t2, 0.25f, k64);
      PipeBarrier<PIPE_V>();
      Tanh(t2, t2, k64);
      PipeBarrier<PIPE_V>();
      Axpy(t1, t2, 4.0f, k64);
      Mul(slopeG, t2, t2, k64);
      PipeBarrier<PIPE_V>();
      Muls(slopeG, slopeG, -1.0f, k64);
      PipeBarrier<PIPE_V>();
      Adds(slopeG, slopeG, 1.0f, k64);
      for (int j = 0; j < k; ++j) {
        Copy(gf[static_cast<int>(blk[j]) * 64], t1[j * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
      }
      PipeBarrier<PIPE_V>();
    }

    Sigmoid(sig, gf, curN);
    PipeBarrier<PIPE_V>();
    qD.FreeTensor(dInPre);

    Mul(t1, gf, sig, curN);
    PipeBarrier<PIPE_V>();
    Mul(t2, dyf, t1, curN);   // t2 = du
    Mul(dyf, dyf, uf, curN);  // dyf = dy * u
    Mul(gf, sig, t1, curN);   // gf = sig * silu_g
    PipeBarrier<PIPE_V>();
    Sub(t1, t1, gf, curN);
    PipeBarrier<PIPE_V>();
    Add(t1, t1, sig, curN);
    PipeBarrier<PIPE_V>();
    Mul(t1, dyf, t1, curN);
    PipeBarrier<PIPE_V>();

    if (fullSlow) {
      Mul(t1, t1, slopeG, curN);
      PipeBarrier<PIPE_V>();
    } else {
      ScaleGateBlocks(t1, uf, slopeG, blk, totSlow);
    }
    for (int i = 0; i < curR; ++i) {
      Cast(dxOut[i * W2], t1[i * W], RoundMode::CAST_RINT, W);
      Cast(dxOut[i * W2 + W], t2[i * W], RoundMode::CAST_RINT, W);
    }
  }

  // Both the generic tile and the full-row specialization round only at the
  // BF16 boundary. A large up value must not change an adjacent lane's precision.
  __aicore__ inline void BackwardLimited(LocalTensor<bfloat16_t>& input, LocalTensor<bfloat16_t>& result,
                                        int rows, int columns, float gate, float up) {
    int count = rows * columns;
    auto gf = bufGf.Get<float>();
    auto uf = bufUf.Get<float>();
    auto dg = bufT1.Get<float>();
    auto du = bufT2.Get<float>();
    auto sig = bufSig.Get<float>();
    auto dy = bufDy.Get<float>();
    Sigmoid(sig, gf, count);
    PipeBarrier<PIPE_V>();
    Mul(dg, gf, sig, count);
    PipeBarrier<PIPE_V>();
    Mul(du, dy, dg, count);
    Mul(dy, dy, uf, count);
    Mul(gf, sig, dg, count);
    PipeBarrier<PIPE_V>();
    Sub(dg, dg, gf, count);
    PipeBarrier<PIPE_V>();
    Add(dg, dg, sig, count);
    PipeBarrier<PIPE_V>();
    Mul(dg, dy, dg, count);
    // Read the original BF16 lanes before releasing the input lease.
    for (int i = 0; i < rows; ++i) {
      Cast(gf[i * W], input[i * W2], RoundMode::CAST_NONE, columns);
      Cast(uf[i * W], input[i * W2 + W], RoundMode::CAST_NONE, columns);
    }
    PipeBarrier<PIPE_V>();
    ComputeLimitSlope(gf, sig, dy, gate, 1.0f / gate, count);
    Mul(dg, dg, sig, count);
    PipeBarrier<PIPE_V>();
    if (up > 0.0f) {
      ComputeLimitSlope(uf, sig, dy, up, 1.0f / up, count);
      Mul(du, du, sig, count);
      PipeBarrier<PIPE_V>();
    }
    for (int i = 0; i < rows; ++i) {
      Cast(result[i * W2], dg[i * W], RoundMode::CAST_RINT, columns);
      Cast(result[i * W2 + W], du[i * W], RoundMode::CAST_RINT, columns);
    }
  }

  __aicore__ inline void ForwardLimited(LocalTensor<bfloat16_t>& result, int count) {
    auto gf = bufGf.Get<float>();
    auto uf = bufUf.Get<float>();
    auto silu = bufT1.Get<float>();
    auto sig = bufT2.Get<float>();
    Sigmoid(sig, gf, count);
    PipeBarrier<PIPE_V>();
    Mul(silu, gf, sig, count);
    PipeBarrier<PIPE_V>();
    Mul(silu, silu, uf, count);
    PipeBarrier<PIPE_V>();
    Cast(result, silu, RoundMode::CAST_RINT, count);
  }

  __aicore__ inline void LimitTile(int count, float gate, float up) {
    auto gf = bufGf.Get<float>();
    auto uf = bufUf.Get<float>();
    auto t1 = bufT1.Get<float>();
    auto t2 = bufT2.Get<float>();
    ApplyLimitValue(gf, t1, t2, gate, 1.0f / gate, count);
    if (up > 0.0f) ApplyLimitValue(uf, t1, t2, up, 1.0f / up, count);
  }

  // A tile is contained in one row. The two halves have independent GM
  // offsets even when the intermediate width is larger than the UB tile.
  __aicore__ inline void ProcessTile(int64_t x, int64_t y, int64_t width, int count, float gate, float up) {
    auto input = qIn.AllocTensor<bfloat16_t>();
    DataCopy(input, xG[x], count);
    DataCopy(input[W], xG[x + width], count);
    qIn.EnQue(input);
    if constexpr (Back) {
      auto grad = qD.AllocTensor<bfloat16_t>();
      DataCopy(grad, dG[y], count);
      qD.EnQue(grad);
    }
    auto values = qIn.DeQue<bfloat16_t>();
    Cast(bufGf.Get<float>(), values, RoundMode::CAST_NONE, count);
    Cast(bufUf.Get<float>(), values[W], RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    LimitTile(count, gate, up);
    auto result = qOut.AllocTensor<bfloat16_t>();
    if constexpr (Back) {
      auto grad = qD.DeQue<bfloat16_t>();
      Cast(bufDy.Get<float>(), grad, RoundMode::CAST_NONE, count);
      PipeBarrier<PIPE_V>();
      qD.FreeTensor(grad);
      BackwardLimited(values, result, 1, count, gate, up);
    } else {
      ForwardLimited(result, count);
    }
    qIn.FreeTensor(values);
    qOut.EnQue(result);
    auto output = qOut.DeQue<bfloat16_t>();
    if constexpr (Back) {
      DataCopy(dxG[x], output, count);
      DataCopy(dxG[x + width], output[W], count);
    } else {
      DataCopy(yG[y], output, count);
    }
    qOut.FreeTensor(output);
  }

  __aicore__ inline void ProcessTiles(int64_t width, float gate, float up) {
    for (int64_t row = 0; row < rEnd; ++row) {
      for (int64_t col = 0; col < width; col += W) {
        int count = width - col < W ? static_cast<int>(width - col) : W;
        ProcessTile(row * 2 * width + col, row * width + col, width, count, gate, up);
      }
    }
  }

  __aicore__ inline void ComputeAndEnque(int64_t tIdx) {
    int64_t r = rStart + tIdx * R;
    int curR = (r + R <= rEnd) ? R : static_cast<int>(rEnd - r);
    int curN = curR * W;

    auto gf = bufGf.Get<float>();
    auto uf = bufUf.Get<float>();
    auto t1 = bufT1.Get<float>();
    auto t2 = bufT2.Get<float>();
    auto red = bufRed.Get<float>();

    auto xIn = qIn.DeQue<bfloat16_t>();
    for (int i = 0; i < curR; ++i) {
      Cast(gf[i * W], xIn[i * W2], RoundMode::CAST_NONE, W);
      Cast(uf[i * W], xIn[i * W2 + W], RoundMode::CAST_NONE, W);
    }
    PipeBarrier<PIPE_V>();

    Abs(t1, gf, curN);
    Abs(t2, uf, curN);
    PipeBarrier<PIPE_V>();
    int curB = curR * (W / 64);
    WholeReduceMax(red, t1, 64, curB, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMax(red[128], t2, 64, curB, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    auto mGU8 = red[256].ReinterpretCast<uint8_t>();
    auto mUU8 = red[264].ReinterpretCast<uint8_t>();
    Compares(mGU8, red, 4.0f, CMPMODE::LE, 128);
    Compares(mUU8, red[128], 25.0f, CMPMODE::LE, 128);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    LocalTensor<bfloat16_t> dInPre;
    if constexpr (Back) {
      dInPre = qD.DeQue<bfloat16_t>();
      Cast(bufDy.Get<float>(), dInPre, RoundMode::CAST_NONE, curN);
    }
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    auto mGU64 = red[256].ReinterpretCast<uint64_t>();
    auto mUU64 = red[264].ReinterpretCast<uint64_t>();
    uint64_t vLo = (curB >= 64) ? ~0ULL : ((1ULL << curB) - 1ULL);
    uint64_t vHi = (curB > 64) ? ((1ULL << (curB - 64)) - 1ULL) : 0ULL;
    uint64_t maskG0 = (~mGU64.GetValue(0)) & vLo;
    uint64_t maskG1 = (~mGU64.GetValue(1)) & vHi;
    uint64_t maskU0 = (~mUU64.GetValue(0)) & vLo;
    uint64_t maskU1 = (~mUU64.GetValue(1)) & vHi;
    bool anySlowG = ((maskG0 | maskG1) != 0ULL);
    bool anySlowU = ((maskU0 | maskU1) != 0ULL);

    if constexpr (!Back) {
      qIn.FreeTensor(xIn);
      auto yOut = qOut.AllocTensor<bfloat16_t>();
      if (anySlowG) LimitBlocks(gf, t1, t2, maskG0, maskG1, 4.0f, 0.25f, curN);
      if (anySlowU) LimitBlocks(uf, t1, t2, maskU0, maskU1, 25.0f, 0.04f, curN);
      ForwardLimited(yOut, curN);
      qOut.EnQue(yOut);
    } else {
      auto sig = bufSig.Get<float>();
      auto dyf = bufDy.Get<float>();
      auto dxOut = qOut.AllocTensor<bfloat16_t>();

      if (!anySlowG && !anySlowU) {
        // Fast path: 0 Tanh calls
        qIn.FreeTensor(xIn);
        Sigmoid(sig, gf, curN);
        PipeBarrier<PIPE_V>();
        qD.FreeTensor(dInPre);

        Mul(t1, gf, sig, curN);
        PipeBarrier<PIPE_V>();
        Mul(t2, dyf, t1, curN);
        Mul(dyf, dyf, uf, curN);
        Mul(gf, sig, t1, curN);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < curR; ++i) {
          Cast(dxOut[i * W2 + W], t2[i * W], RoundMode::CAST_RINT, W);
        }
        Sub(t1, t1, gf, curN);
        PipeBarrier<PIPE_V>();
        Add(t1, t1, sig, curN);
        PipeBarrier<PIPE_V>();
        Mul(t1, dyf, t1, curN);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < curR; ++i) {
          Cast(dxOut[i * W2], t1[i * W], RoundMode::CAST_RINT, W);
        }
      } else if (anySlowG && !anySlowU) {
        BackwardGate(xIn, dInPre, dxOut, maskG0, maskG1, curR);
      } else {
        qD.FreeTensor(dInPre);
        LimitTile(curN, 4.0f, 25.0f);
        BackwardLimited(xIn, dxOut, curR, W, 4.0f, 25.0f);
        qIn.FreeTensor(xIn);
      }
      qOut.EnQue(dxOut);
    }
  }

  __aicore__ inline void CopyOut(int64_t tIdx) {
    int64_t r = rStart + tIdx * R;
    int curR = (r + R <= rEnd) ? R : static_cast<int>(rEnd - r);
    auto outT = qOut.DeQue<bfloat16_t>();
    if constexpr (Back) {
      DataCopy(dxG[r * W2], outT, curR * W2);
    } else {
      DataCopy(yG[r * W], outT, curR * W);
    }
    qOut.FreeTensor(outT);
  }

  __aicore__ inline void Process() {
    static_assert(N >= 4096 && N <= 8192 && W % 64 == 0, "Invalid packed activation tile");
    if (nTiles <= 0) return;
    CopyIn(0);
    for (int64_t t = 0; t < nTiles; ++t) {
      if (t + 1 < nTiles) CopyIn(t + 1);
      ComputeAndEnque(t);
      CopyOut(t);
    }
  }

 private:
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> qIn, qD;
  TQue<QuePosition::VECOUT, 2> qOut;
  TBuf<QuePosition::VECCALC> bufGf, bufUf, bufT1, bufT2, bufRed, bufSig, bufDy;
  GlobalTensor<bfloat16_t> xG, dG, yG, dxG;
  int64_t rStart{0};
  int64_t rEnd{0};
  int64_t nTiles{0};
};
}  // namespace PackedActivation
#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_PACKED_ACTIVATION_H_
