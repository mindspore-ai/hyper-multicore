// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_REDUCE_H
#define HYPER_MEGA_KDA_BWD_REDUCE_H

#include "bwd_conv.h"

namespace MulticoreKdaBwd {

struct B3EpilogueUb {
  LocalTensor<float> tmp;
  LocalTensor<float> acc;
  LocalTensor<bfloat16_t> bf;
  LocalTensor<uint32_t> gOffs;
};

__aicore__ inline void RunB3EpilogueNorm(
    uint32_t wid, uint32_t numAiv, uint32_t d,
    GM_ADDR ws, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3EpilogueUb &ep) {
  // 1. Reduce d_o_norm_weight [numAiv, d] -> [d] (batched load + tree reduction)
  if (wid == 0U) {
    __gm__ float *pnBase = reinterpret_cast<__gm__ float *>(ws + t->wsPartialNormOff);
    if (numAiv * d <= 8192U) {
      GlobalTensor<float> sGm;
      sGm.SetGlobalBuffer(pnBase, numAiv * d);
      DataCopy(ep.tmp, sGm, numAiv * d);
      PipeBarrier<PIPE_ALL>();
      uint32_t rem = numAiv;
      while (rem > 1U) {
        const uint32_t half = rem >> 1;
        const uint32_t odd = rem & 1U;
        Add(ep.tmp, ep.tmp, ep.tmp[(half + odd) * d], half * d);
        PipeBarrier<PIPE_V>();
        rem = half + odd;
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> dGm;
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DO_NORM_W]), d);
      DataCopy(dGm, ep.tmp, d);
      PipeBarrier<PIPE_ALL>();
    } else {
      Duplicate(ep.acc, 0.0f, d);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t a = 0; a < numAiv; ++a) {
        GlobalTensor<float> sGm;
        sGm.SetGlobalBuffer(pnBase + a * d, d);
        DataCopy(ep.tmp, sGm, d);
        PipeBarrier<PIPE_ALL>();
        Add(ep.acc, ep.acc, ep.tmp, d);
        PipeBarrier<PIPE_ALL>();
      }
      GlobalTensor<float> dGm;
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DO_NORM_W]), d);
      DataCopy(dGm, ep.acc, d);
      PipeBarrier<PIPE_ALL>();
    }
  }
}

__aicore__ inline void RunB3EpilogueALog(
    uint32_t wid, uint32_t numAiv, uint32_t H,
    GM_ADDR ws, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3EpilogueUb &ep) {
  const auto layout = GetParamGradLayout(t);
  // 2. Gather or Reduce d_a_log -> [H]
  if (wid == 1U || numAiv == 1U) {
    if (layout.owned) {
      const uint32_t headsPerAiv = layout.SlotCount(0U);
      const uint32_t totalSlots = numAiv * 8U;
      GlobalTensor<float> srcAll;
      srcAll.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsPartialALogOff), totalSlots);
      DataCopy(ep.tmp, srcAll, totalSlots);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t a = 0; a < numAiv; ++a) {
        const uint32_t cId = a >> 1;
        const uint32_t lId = a & 1U;
        for (uint32_t hs = 0; hs < headsPerAiv; ++hs) {
          const uint32_t hOwn = ParamHead(cId, layout.cubes, hs, lId);
          ep.acc.SetValue(hOwn, ep.tmp.GetValue(a * 8U + hs));
        }
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> output;
      output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DA_LOG]), H);
      DataCopyExtParams copy{1, H * 4U, 0, 0, 0};
      DataCopyPad(output, ep.acc, copy);
      PipeBarrier<PIPE_ALL>();
    } else if (layout.contiguous) {
      const uint32_t numCube = t->numCubeCores;
      const uint32_t totalSlots = numAiv * 8U;
      const uint32_t alignedH = (H + 7U) & ~7U;
      GlobalTensor<float> srcAll;
      srcAll.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsPartialALogOff), totalSlots);
      DataCopy(ep.tmp, srcAll, totalSlots);
      Duplicate(ep.acc, 0.0f, alignedH);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t cCore = 0; cCore < numCube; ++cCore) {
        const uint32_t slots = layout.SlotCount(cCore);
        const uint32_t fp = layout.FirstPair(cCore);
        for (uint32_t lId = 0; lId < 2U; ++lId) {
          const uint32_t a = (cCore << 1) + lId;
          for (uint32_t hs = 0; hs < slots; ++hs) {
            const uint32_t hOwn = ParamHead(fp, 1U, hs, lId);
            ep.acc.SetValue(hOwn, ep.acc.GetValue(hOwn) + ep.tmp.GetValue(a * 8U + hs));
          }
        }
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> output;
      output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DA_LOG]), H);
      DataCopyExtParams copy{1, H * 4U, 0, 0, 0};
      DataCopyPad(output, ep.acc, copy);
      PipeBarrier<PIPE_ALL>();
    } else {
      const uint32_t aStride = (H + 7U) & ~7U;
      __gm__ float *base = reinterpret_cast<__gm__ float *>(ws + t->wsPartialALogOff);
      for (uint32_t h0 = 0; h0 < H; h0 += 64U) {
        const uint32_t count = (H - h0 < 64U) ? H - h0 : 64U;
        const uint32_t aligned = (count + 7U) & ~7U;
        Duplicate(ep.acc, 0.0f, aligned);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t a = 0; a < numAiv; ++a) {
          GlobalTensor<float> source;
          source.SetGlobalBuffer(base + static_cast<uint64_t>(a) * aStride + h0, aligned);
          DataCopy(ep.tmp, source, aligned);
          PipeBarrier<PIPE_ALL>();
          Add(ep.acc, ep.acc, ep.tmp, aligned);
          PipeBarrier<PIPE_ALL>();
        }
        GlobalTensor<float> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DA_LOG]) + h0, count);
        DataCopyExtParams copy{1, count * 4U, 0, 0, 0};
        DataCopyPad(output, ep.acc, copy);
        PipeBarrier<PIPE_ALL>();
      }
    }
  }
}

__aicore__ inline void RunB3EpilogueDtBiasAndWConv(
    uint32_t wid, uint32_t numAiv, uint32_t H, uint32_t d, uint32_t D, uint32_t numChunks,
    uint32_t slicesPerGroup, GM_ADDR ws, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3EpilogueUb &ep) {
  (void)H; (void)d; (void)numChunks;
  auto &tmp = ep.tmp; (void)tmp;
  auto &acc = ep.acc; (void)acc;
  // Exclusive owners already wrote d_dt_bias in B2.
  const auto layout = GetParamGradLayout(t);
  if (layout.contiguous) {
    __gm__ float *pbBase = reinterpret_cast<__gm__ float *>(ws + t->wsPartialDtBiasOff);
    for (uint32_t h = wid; h < H; h += numAiv) {
      const uint32_t pair = h >> 1;
      const uint32_t lane = h & 1U;
      const uint32_t firstC = layout.CoreForJob(pair * numChunks);
      const uint32_t lastC = layout.CoreForJob((pair + 1U) * numChunks - 1U);
      Duplicate(acc, 0.0f, d);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t cCore = firstC; cCore <= lastC; ++cCore) {
        const uint32_t fp = layout.FirstPair(cCore);
        const uint32_t hs = pair - fp;
        const uint32_t srcWid = (cCore << 1) + lane;
        GlobalTensor<float> sGm;
        sGm.SetGlobalBuffer(pbBase + ParamBiasSlot(srcWid, hs) * d, d);
        DataCopy(tmp, sGm, d);
        PipeBarrier<PIPE_ALL>();
        Add(acc, acc, tmp, d);
        PipeBarrier<PIPE_ALL>();
      }
      GlobalTensor<float> dGm;
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DDT_BIAS]) + static_cast<uint64_t>(h) * d, d);
      DataCopy(dGm, acc, d);
      PipeBarrier<PIPE_ALL>();
    }
  } else if (!layout.owned) {
    __gm__ float *pbBase = reinterpret_cast<__gm__ float *>(ws + t->wsPartialDtBiasOff);
    for (uint32_t h = wid; h < H; h += numAiv) {
      Duplicate(acc, 0.0f, d);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t a = 0; a < numAiv; ++a) {
        GlobalTensor<float> sGm;
        sGm.SetGlobalBuffer(pbBase + static_cast<uint64_t>(a) * D + static_cast<uint64_t>(h) * d, d);
        DataCopy(tmp, sGm, d);
        PipeBarrier<PIPE_ALL>();
        Add(acc, acc, tmp, d);
        PipeBarrier<PIPE_ALL>();
      }
      GlobalTensor<float> dGm;
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DDT_BIAS]) + static_cast<uint64_t>(h) * d, d);
      DataCopy(dGm, acc, d);
      PipeBarrier<PIPE_ALL>();
    }
  }
  // 4. Reduce d_w_conv [slicesPerGroup, 3*D*4] -> [3*D*4] (skipped when slicesPerGroup == 1)
  if (slicesPerGroup > 1U) {
  const uint64_t totalWConv = 3ULL * D * 4ULL;
  const uint64_t wTile = 2048ULL;
  const uint64_t nWTiles = (totalWConv + wTile - 1ULL) / wTile;
  __gm__ float *pwBase = reinterpret_cast<__gm__ float *>(ws + t->wsPartialWConvOff);
  for (uint64_t ti = wid; ti < nWTiles; ti += numAiv) {
    const uint64_t off = ti * wTile;
    const uint32_t cur = static_cast<uint32_t>((off + wTile <= totalWConv) ? wTile : (totalWConv - off));
    Duplicate(acc, 0.0f, cur);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t s = 0; s < slicesPerGroup; ++s) {
      GlobalTensor<float> sGm;
      sGm.SetGlobalBuffer(pwBase + static_cast<uint64_t>(s) * totalWConv + off, cur);
      DataCopy(tmp, sGm, cur);
      PipeBarrier<PIPE_ALL>();
      Add(acc, acc, tmp, cur);
      PipeBarrier<PIPE_ALL>();
    }
    GlobalTensor<float> dGm;
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DW_CONV]) + off, cur);
    DataCopy(dGm, acc, cur);
    PipeBarrier<PIPE_ALL>();
  }
  }
}

__aicore__ inline void RunB3EpilogueBetaTranspose(
    uint32_t wid, uint32_t numAiv, uint32_t S, uint32_t H,
    GM_ADDR ws, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3EpilogueUb &ep) {
  auto &tmp = ep.tmp; (void)tmp;
  auto &acc = ep.acc; (void)acc;
  auto &bf = ep.bf; (void)bf;
  auto &gOffs = ep.gOffs; (void)gOffs;
  // 5. Vectorized 48-AIV Transpose d_beta_in [H, S] FP32 -> [S, H] BF16
  const uint32_t C = t->chunkSize;
  const uint32_t numChunks = t->numChunks;
  __gm__ float *dbHeadBase = reinterpret_cast<__gm__ float *>(ws + t->wsDbHeadOff);
  __gm__ bfloat16_t *dbOutBase = reinterpret_cast<__gm__ bfloat16_t *>(io[B_DBETA_IN]);
  constexpr uint32_t betaHeadTile = 16U;
  const uint32_t numHeadBlks = (H + betaHeadTile - 1U) / betaHeadTile;
  const uint32_t totalBetaTasks = numChunks * numHeadBlks;
  if (wid < totalBetaTasks) {
    auto gIdxI = gOffs.ReinterpretCast<int32_t>();
    auto rTmp  = acc.ReinterpretCast<uint32_t>();
    CreateVecIndex(gIdxI, int32_t{0}, C * betaHeadTile);
    PipeBarrier<PIPE_V>();
    ShiftRight(rTmp, gOffs, uint32_t{4}, C * betaHeadTile);
    ShiftLeft(gOffs, gOffs, uint32_t{28}, C * betaHeadTile);
    PipeBarrier<PIPE_V>();
    ShiftLeft(rTmp, rTmp, uint32_t{2}, C * betaHeadTile);
    ShiftRight(gOffs, gOffs, uint32_t{20}, C * betaHeadTile);
    PipeBarrier<PIPE_V>();
    Add(gIdxI, gIdxI, rTmp.ReinterpretCast<int32_t>(), C * betaHeadTile);
    PipeBarrier<PIPE_V>();

    for (uint32_t task = wid; task < totalBetaTasks; task += numAiv) {
      const uint32_t c = task / numHeadBlks;
      const uint32_t h0 = (task % numHeadBlks) * betaHeadTile;
      const uint32_t heads = (H - h0 < betaHeadTile) ? (H - h0) : betaHeadTile;
      const uint64_t tStart = static_cast<uint64_t>(c) * C;
      for (uint32_t h = 0; h < heads; ++h) {
        GlobalTensor<float> source;
        source.SetGlobalBuffer(dbHeadBase + static_cast<uint64_t>(h0 + h) * S + tStart, C);
        DataCopy(tmp[h * C], source, C);
      }
      PipeBarrier<PIPE_ALL>();
      Gather(acc, tmp, gOffs, 0U, C * betaHeadTile);
      PipeBarrier<PIPE_V>();
      Cast(bf, acc, RoundMode::CAST_RINT, C * betaHeadTile);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<bfloat16_t> output;
      output.SetGlobalBuffer(dbOutBase + tStart * H + h0, (C - 1U) * H + heads);
      DataCopyExtParams copy{static_cast<uint16_t>(C), heads * 2U, 0, (H - heads) * 2U, 0};
      DataCopyPad(output, bf, copy);
      PipeBarrier<PIPE_ALL>();
    }
  }
}

__aicore__ inline void RunB3HaloExchange(
    uint32_t wid, uint32_t rank, uint32_t activeAivs, uint32_t numGroups, uint32_t slicesPerGroup,
    bool multiSlice, bool branchParallel, uint32_t cols, uint32_t S, uint32_t D, int32_t gen, GM_ADDR ws, GM_ADDR bc,
    const MegaKdaCache::Layout &cacheL, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if (rank > 0U) {
    if (branchParallel) {
      const uint32_t numAiv = 2U * t->numCubeCores;
      const uint32_t totalTasks = 3U * numGroups;
      for (uint32_t task = wid; task < totalTasks; task += numAiv) {
        const uint32_t which = task / numGroups;
        const uint32_t g = task % numGroups;
        RunB3HaloRange(g, which, which + 1U, cols, S, D, ws, bc, cacheL, io, t);
      }
    } else if (wid < activeAivs && (!multiSlice || (wid % slicesPerGroup) == 0U)) {
      const uint32_t gStart = multiSlice ? (wid / slicesPerGroup) : wid;
      const uint32_t gStep = multiSlice ? numGroups : (2U * t->numCubeCores);
      for (uint32_t g4 = gStart; g4 < numGroups; g4 += gStep) {
        RunB3HaloRange(g4, 0U, 3U, cols, S, D, ws, bc, cacheL, io, t);
      }
    }
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (wid == 0U && rank > 0U) {
    const uint32_t elems3 = 3U * D;
    BwdShmemPutSet(io[B_RECV_BUF], io[B_SEND_BUF], io[B_EVENT], 0, gen,
                   static_cast<int64_t>(t->recvHaloOff), static_cast<int64_t>(t->sendHaloOff),
                   static_cast<int64_t>(3ULL * elems3 * 2ULL), static_cast<int64_t>(rank - 1U), true);
  }
#endif
  PipeBarrier<PIPE_ALL>();
  SyncAll();
}

__aicore__ inline bool UseConvBranchParallel(uint32_t H, uint32_t d, uint32_t C, uint32_t numAiv) {
  return (H & 1U) == 0U && d == 128U && C == 64U &&
         3U * (H / 2U) >= numAiv && (3U * (H / 2U)) % numAiv == 0U;
}

__aicore__ inline void RunPhaseB3ConvBwdAndReduce(uint32_t wid, int32_t gen, GM_ADDR *io,
                                                  const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t numAiv = 2U * t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t D = H * d;
    const uint32_t cp = t->cpSize;
    const uint32_t rank = t->cpRank;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);
    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];

    const bool branchParallel = UseConvBranchParallel(H, d, C, numAiv);
    const uint32_t hTile = branchParallel ? 2U : (((H & 3U) == 0U && (H / 4U) <= numAiv) ? 4U : 1U);
    const uint32_t numGroups = H / hTile;
    const bool multiSlice = !branchParallel && (numAiv >= numGroups);
    const uint32_t slicesPerGroup = branchParallel ? 1U : (multiSlice ? (numAiv / numGroups) : 1U);
    const uint32_t activeAivs = branchParallel ? numAiv : (multiSlice ? (numGroups * slicesPerGroup) : numAiv);
    const uint32_t cols = hTile * d;

    if (cp > 1U) {
      RunB3HaloExchange(wid, rank, activeAivs, numGroups, slicesPerGroup, multiSlice, branchParallel, cols, S, D,
                        gen, ws, bc, cacheL, io, t);
    } else {
      SyncAll();
    }

    if (wid < activeAivs) {
      RunB3ActiveConvGroups(wid, numAiv, hTile, numGroups, slicesPerGroup, multiSlice, branchParallel, cols,
                            gen, ws, bc, cacheL, io, t);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();

    {
      TPipe pipe;
      TBuf<TPosition::VECCALC> buf;
      pipe.InitBuffer(buf, 8192U * 4U + 4096U * 4U + 4096U * 2U + 1024U * 4U + 64U);
      LocalTensor<float> tmp      = buf.GetWithOffset<float>(8192U, 0);
      LocalTensor<float> acc      = buf.GetWithOffset<float>(4096U, 8192U * 4U);
      LocalTensor<bfloat16_t> bf  = buf.GetWithOffset<bfloat16_t>(4096U, 12288U * 4U);
      LocalTensor<uint32_t> gOffs = buf.GetWithOffset<uint32_t>(1024U, 12288U * 4U + 4096U * 2U);
      B3EpilogueUb ep{tmp, acc, bf, gOffs};
      RunB3EpilogueNorm(wid, numAiv, d, ws, io, t, ep);
      RunB3EpilogueALog(wid, numAiv, H, ws, io, t, ep);
      RunB3EpilogueDtBiasAndWConv(wid, numAiv, H, d, D, numChunks, slicesPerGroup, ws, io, t, ep);
      RunB3EpilogueBetaTranspose(wid, numAiv, S, H, ws, io, t, ep);
      pipe.Destroy();
    }
  }
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_REDUCE_H
