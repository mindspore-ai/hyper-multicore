// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_CP_H
#define HYPER_MEGA_KDA_BWD_CP_H

#include "bwd_state_split.h"
#include "bwd_state_merge.h"

namespace MulticoreKdaBwd {

__aicore__ inline uint32_t BwdPrefixSignal(const HyperMegaKdaGradTilingData *t,
                                           uint32_t round, uint32_t h, uint32_t sub) {
  return 16U * (BwdPrefixSignalBase(t) + 2U * (round * t->numHeads + h) + sub);
}

__aicore__ inline void CopyBwdPrefixHead(GM_ADDR src, GM_ADDR dst, uint64_t off, uint32_t half,
                                         uint64_t scanHalfBytes, uint32_t matrices = 2U) {
  if ASCEND_IS_AIV {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, half * sizeof(float));
    auto temp = buf.GetWithOffset<float>(half, 0);
    for (uint32_t matrix = 0; matrix < matrices; ++matrix) {
      const uint64_t byteOff = off + matrix * scanHalfBytes;
      GlobalTensor<float> input, output;
      input.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src + byteOff), half);
      output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst + byteOff), half);
      DataCopy(temp, input, half);
      PipeBarrier<PIPE_ALL>();
      DataCopy(output, temp, half);
      PipeBarrier<PIPE_ALL>();
    }
    pipe.Destroy();
  }
}

__aicore__ inline bool KeepBwdPrefixExclA(const HyperMegaKdaGradTilingData *t, uint32_t round) {
  return round + 1U < t->scanRounds && (t->cpRank + (2U << round) < t->cpSize);
}

__aicore__ inline bool KeepBwdPrefixSelfA(const HyperMegaKdaGradTilingData *t, uint32_t round) {
  return round + 2U < t->scanRounds && (t->cpRank + (2U << round) < t->cpSize);
}

__aicore__ inline bool UpdateBwdPrefixSelf(const HyperMegaKdaGradTilingData *t, uint32_t round) {
  return round + 1U < t->scanRounds && t->cpRank >= (2U << round);
}

__aicore__ inline void SendBwdPrefixRound(GM_ADDR rb, GM_ADDR sb, GM_ADDR ev,
                                          const HyperMegaKdaGradTilingData *t, int32_t gen,
                                          uint32_t sub, uint32_t head, uint32_t round,
                                          uint64_t off, uint64_t halfBytes) {
  const uint32_t distance = 1U << round;
  const uint32_t rank = t->cpRank;
  if (rank >= distance) {
    const uint32_t signal = BwdPrefixSignal(t, round, head, sub);
    const uint64_t src = t->sendScanOff + off;
    const uint64_t dst = t->recvScanOff + round * t->scanSlotBytes + off;
    const uint32_t peer = rank - distance;
    const bool sendA = (round + 1U < t->scanRounds) && (peer + 2U * distance < t->cpSize);
    BwdShmemPutSet(rb, sb, ev, signal, gen, dst, src, halfBytes, peer, !sendA);
    if (sendA) {
      BwdShmemPutSet(rb, sb, ev, signal, gen, dst + t->scanHalfBytes, src + t->scanHalfBytes,
                     halfBytes, peer, true);
    }
  }
}

__aicore__ inline void RunBwdPrefixHeadScanAiv(uint32_t wid, int32_t gen, uint32_t h, uint32_t sub,
                                               GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                               GM_ADDR self, GM_ADDR excl, uint32_t half,
                                               uint64_t halfBytes) {
  const uint32_t rank = t->cpRank;
  const uint32_t cp = t->cpSize;
  GM_ADDR ev = io[B_EVENT];
  GM_ADDR sb = io[B_SEND_BUF];
  GM_ADDR rb = io[B_RECV_BUF];
  const uint64_t off = (2ULL * h + sub) * halfBytes;
  for (uint32_t k = 0; k < t->scanRounds; ++k) {
    SendBwdPrefixRound(rb, sb, ev, t, gen, sub, h, k, off, halfBytes);
    if (rank + (1U << k) < cp) {
      hyper_multicore::shmem::data_plane::signal_wait(
          reinterpret_cast<__gm__ int32_t *>(ev) + BwdPrefixSignal(t, k, h, sub),
          hyper_multicore::shmem::data_plane::CompareOp::GreaterEqual, gen);
      GM_ADDR peer = rb + t->recvScanOff + k * t->scanSlotBytes;
      if (k == 0U) {
        CopyBwdPrefixHead(peer, excl, off, half, t->scanHalfBytes, KeepBwdPrefixExclA(t, k) ? 2U : 1U);
      } else {
        MergeBwdPrefixStateAiv(wid, io, t, excl, peer, h, KeepBwdPrefixExclA(t, k), true);
      }
      if (UpdateBwdPrefixSelf(t, k)) {
        MergeBwdPrefixStateAiv(wid, io, t, self, peer, h, KeepBwdPrefixSelfA(t, k), true);
      }
    }
  }
}

__aicore__ inline void RunBwdPrefixWavesAiv(uint32_t wid, int32_t gen, GM_ADDR *io,
                                            const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t rank = t->cpRank;
    const uint32_t cp = t->cpSize;
    const uint32_t core = wid >> 1U;
    const uint32_t sub = wid & 1U;
    const uint32_t half = t->headDim * t->headDim / 2U;
    const uint32_t cores = t->numCubeCores;
    GM_ADDR self = io[B_SEND_BUF] + t->sendScanOff;
    GM_ADDR excl = io[B_WORKSPACE] + t->wsRevExclOff;
    const uint64_t halfBytes = half * sizeof(float);
    if (UseB1SplitTail(t, true)) {
      const uint32_t excess = t->numHeads - cores;
      const uint32_t splitBase = cores - 2U * excess;
      // Phase A: cores [splitBase..cores-1] run 2-slot INTERLEAVED (full + half) Pass 1;
      // cores [0..excess-1] run 1 full head then overlap PrefixScan(0..excess-1)!
      if (core >= splitBase) {
        if (rank > 0U) {
          const uint32_t tailH = cores + ((core - splitBase) >> 1U);
          const uint32_t tailHalf = (core - splitBase) & 1U;
          RunPhaseB1FullHalfAiv(wid, core, tailH, tailHalf, io, t, false, true, rank + 1U < cp, nullptr, true);
        }
      } else {
        if (rank > 0U) {
          RunPhaseB1BwdHAiv(wid, io, t, false, true, rank + 1U < cp, false, core, true, nullptr, true);
        }
        if (core < excess) {
          RunBwdPrefixHeadScanAiv(wid, gen, core, sub, io, t, self, excl, half, halfBytes);
        }
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();
      // Phase B: ALL 24 cores scan 1 head in parallel (0..excess-1 scan tail heads, rest scan own head)
      const uint32_t scanH = (core < excess) ? (cores + core) : core;
      RunBwdPrefixHeadScanAiv(wid, gen, scanH, sub, io, t, self, excl, half, halfBytes);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
      // Phase C: Pass 2 Rescan with 2-slot INTERLEAVED (full + half) on cores [splitBase..cores-1]!
      if (rank + 1U < cp) {
        if (core >= splitBase) {
          const uint32_t tailH = cores + ((core - splitBase) >> 1U);
          const uint32_t tailHalf = (core - splitBase) & 1U;
          RunPhaseB1FullHalfAiv(wid, core, tailH, tailHalf, io, t, true, false, false, excl);
        } else {
          RunPhaseB1BwdHAiv(wid, io, t, true, false, false, false, core, true, excl);
        }
      }
      return;
    }
    const uint32_t headsPerGroup = 2U * cores;
    for (uint32_t base = core; base < t->numHeads; base += headsPerGroup) {
      const bool twoHeads = base + cores < t->numHeads;
      const uint32_t slots = twoHeads ? 2U : 1U;
      if (rank > 0U) {
        RunPhaseB1BwdHAiv(wid, io, t, false, true, rank + 1U < cp, twoHeads, base, true, nullptr, true);
      }
      for (uint32_t slot = 0; slot < slots; ++slot) {
        RunBwdPrefixHeadScanAiv(wid, gen, base + slot * cores, sub, io, t, self, excl, half, halfBytes);
      }
      if (rank + 1U < cp) {
        RunPhaseB1BwdHAiv(wid, io, t, true, false, false, twoHeads, base, true, excl);
      }
    }
  }
}

__aicore__ inline void RunBwdPrefixWavesAic(uint32_t core, GM_ADDR *io,
                                            const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIC {
    const uint32_t rank = t->cpRank;
    const uint32_t cp = t->cpSize;
    const uint32_t cores = t->numCubeCores;
    GM_ADDR self = io[B_SEND_BUF] + t->sendScanOff;
    GM_ADDR excl = io[B_WORKSPACE] + t->wsRevExclOff;
    GM_ADDR rb = io[B_RECV_BUF];
    if (UseB1SplitTail(t, true)) {
      const uint32_t excess = t->numHeads - cores;
      const uint32_t splitBase = cores - 2U * excess;
      // Phase A: cores [splitBase..cores-1] run 2-slot INTERLEAVED (full + half) Pass 1;
      // cores [0..excess-1] run 1 full head then overlap PrefixScan(0..excess-1)!
      if (core >= splitBase) {
        if (rank > 0U) {
          const uint32_t tailH = cores + ((core - splitBase) >> 1U);
          const uint32_t tailHalf = (core - splitBase) & 1U;
          RunPhaseB1FullHalfAic(core, core, tailH, tailHalf, io, t, rank + 1U < cp);
        }
      } else {
        if (rank > 0U) {
          RunPhaseB1BwdHAic(core, io, t, rank + 1U < cp, false, core);
        }
        if (core < excess) {
          for (uint32_t k = 0; k < t->scanRounds; ++k) {
            if (rank + (1U << k) >= cp) {
              continue;
            }
            GM_ADDR peer = rb + t->recvScanOff + k * t->scanSlotBytes;
            if (k != 0U) {
              MergeBwdPrefixStateAic(core, io, t, excl, peer, core, KeepBwdPrefixExclA(t, k), true, nullptr);
            }
            if (UpdateBwdPrefixSelf(t, k)) {
              MergeBwdPrefixStateAic(core, io, t, self, peer, core, KeepBwdPrefixSelfA(t, k), true, nullptr);
            }
          }
        }
      }
      SyncAll();
      // Phase B: ALL 24 cores scan 1 head in parallel (0..excess-1 scan tail heads, rest scan own head)
      {
        const uint32_t scanH = (core < excess) ? (cores + core) : core;
        for (uint32_t k = 0; k < t->scanRounds; ++k) {
          if (rank + (1U << k) >= cp) {
            continue;
          }
          GM_ADDR peer = rb + t->recvScanOff + k * t->scanSlotBytes;
          if (k != 0U) {
            MergeBwdPrefixStateAic(core, io, t, excl, peer, scanH, KeepBwdPrefixExclA(t, k), true, nullptr);
          }
          if (UpdateBwdPrefixSelf(t, k)) {
            MergeBwdPrefixStateAic(core, io, t, self, peer, scanH, KeepBwdPrefixSelfA(t, k), true, nullptr);
          }
        }
      }
      SyncAll();
      // Phase C: Pass 2 Rescan with 2-slot INTERLEAVED (full + half) on cores [splitBase..cores-1]!
      if (rank + 1U < cp) {
        if (core >= splitBase) {
          const uint32_t tailH = cores + ((core - splitBase) >> 1U);
          const uint32_t tailHalf = (core - splitBase) & 1U;
          RunPhaseB1FullHalfAic(core, core, tailH, tailHalf, io, t, false);
        } else {
          RunPhaseB1BwdHAic(core, io, t, false, false, core);
          if (core < excess) {
            RunPhaseB1TailDAqkAic(cores + core, io, t);
          }
        }
      } else if (rank > 0U && core < excess) {
        RunPhaseB1TailDAqkAic(cores + core, io, t);
      }
      return;
    }
    const uint32_t headsPerGroup = 2U * cores;
    for (uint32_t base = core; base < t->numHeads; base += headsPerGroup) {
      const bool twoHeads = base + cores < t->numHeads;
      const uint32_t slots = twoHeads ? 2U : 1U;
      if (rank > 0U) {
        RunPhaseB1BwdHAic(core, io, t, rank + 1U < cp, twoHeads, base);
      }
      for (uint32_t slot = 0; slot < slots; ++slot) {
        const uint32_t h = base + slot * cores;
        for (uint32_t k = 0; k < t->scanRounds; ++k) {
          if (rank + (1U << k) >= cp) {
            continue;
          }
          GM_ADDR peer = rb + t->recvScanOff + k * t->scanSlotBytes;
          if (k != 0U) {
            MergeBwdPrefixStateAic(core, io, t, excl, peer, h, KeepBwdPrefixExclA(t, k), true, nullptr);
          }
          if (UpdateBwdPrefixSelf(t, k)) {
            MergeBwdPrefixStateAic(core, io, t, self, peer, h, KeepBwdPrefixSelfA(t, k), true, nullptr);
          }
        }
      }
      if (rank + 1U < cp) {
        RunPhaseB1BwdHAic(core, io, t, false, twoHeads, base);
      }
    }
  }
}

__aicore__ inline void RunGradAllGatherB1Aiv(uint32_t wid, int32_t gen, GM_ADDR *io,
                                             const HyperMegaKdaGradTilingData *t,
                                             uint32_t stripes, bool checkZero,
                                             GM_ADDR *initialStateOut) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t numAiv = 2U * t->numCubeCores;
  GM_ADDR ws = io[B_WORKSPACE];
  GM_ADDR sb = io[B_SEND_BUF];
  GM_ADDR rb = io[B_RECV_BUF];
  GM_ADDR ev = io[B_EVENT];
  const uint64_t stateFloats = static_cast<uint64_t>(H) * d * d;

  const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAiv(
      ev, sb + t->sendScanOff, t->eventCounterBytes, wid, numAiv, rank, cp, gen,
      H, d, H, t->scanHalfBytes, rank > 0U, rank + 1U < cp);
  const uint32_t first = (zeroTransition && rank + 1U < cp) ? (rank + 1U) : (cp - 1U);
  if (rank > 0U) {
    const uint32_t numDests = zeroTransition ? 1U : rank;
    const uint32_t firstDst = zeroTransition ? (rank - 1U) : 0U;
    const uint32_t totalTasks = numDests * stripes;
    const bool hasA = (rank + 1U < cp) && !zeroTransition;
    const int64_t nBytes = static_cast<int64_t>(hasA ? t->scanSlotBytes : t->scanHalfBytes);
    for (uint32_t task = wid; task < totalTasks; task += numAiv) {
      const uint32_t dst = firstDst + (task / stripes);
      const uint32_t stripe = task % stripes;
      const int64_t sigOff = MegaKdaStateStripe::Signal(rank, stripe, cp);
      const uint64_t begin = MegaKdaStateStripe::Offset(nBytes, stripe, stripes);
      const uint64_t end = MegaKdaStateStripe::Offset(nBytes, stripe + 1U, stripes);
      BwdShmemPutSet(rb, sb, ev, sigOff, gen,
                     t->recvScanOff + rank * t->scanSlotBytes + begin,
                     t->sendScanOff + begin, end - begin, static_cast<int64_t>(dst), true);
    }
  }
  if (rank + 1U < cp) {
    for (uint32_t src = rank + 1U; src <= first; ++src) {
      MegaKdaStateStripe::WaitProducer(ev, src, cp, stripes, gen, wid, numAiv);
    }
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();

  if (rank + 1U < cp) {
    GM_ADDR lastD = rb + t->recvScanOff + first * t->scanSlotBytes;
    if (first == rank + 1U) {
      *initialStateOut = lastD;
    } else {
      RunBwdCopyStateAiv(wid, lastD, ws + t->wsRevExclOff, stateFloats, numAiv);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
      for (int32_t src = static_cast<int32_t>(cp) - 2; src >= static_cast<int32_t>(rank) + 1; --src) {
        GM_ADDR slotBase = rb + t->recvScanOff + static_cast<uint64_t>(src) * t->scanSlotBytes;
        RunBwdMatmul128Aiv(wid, io, t, slotBase + t->scanHalfBytes, ws + t->wsRevExclOff,
                           slotBase, ws + t->wsRevExclOff);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
      }
      *initialStateOut = ws + t->wsRevExclOff;
    }
  }
}

__aicore__ inline void RunGradPrefixFallbackRoundSendWait(
    uint32_t wid, int32_t gen, uint32_t k, uint32_t dist, uint32_t stripes,
    GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  GM_ADDR sb = io[B_SEND_BUF];
  GM_ADDR rb = io[B_RECV_BUF];
  GM_ADDR ev = io[B_EVENT];
  if (rank >= dist && wid < stripes) {
    const uint32_t dst = rank - dist;
    const bool sendHasA = (rank + dist < cp);
    const uint64_t sendBytes = sendHasA ? t->scanSlotBytes : t->scanHalfBytes;
    const int64_t sigOff = MegaKdaStateStripe::Signal(k, wid, t->scanRounds);
    const int64_t srcOff = static_cast<int64_t>(t->sendScanOff);
    const int64_t dstOff = static_cast<int64_t>(t->recvScanOff + k * t->scanSlotBytes);
    const uint64_t begin = MegaKdaStateStripe::Offset(sendBytes, wid, stripes);
    const uint64_t end = MegaKdaStateStripe::Offset(sendBytes, wid + 1U, stripes);
    BwdShmemPutSet(rb, sb, ev, sigOff, gen, dstOff + begin, srcOff + begin, end - begin,
                   static_cast<int64_t>(dst), true);
  }
  if (rank + dist < cp && wid < stripes) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
    const auto sigOff = MegaKdaStateStripe::Signal(k, wid, t->scanRounds);
    hyper_multicore::shmem::data_plane::signal_wait(reinterpret_cast<__gm__ int32_t *>(ev) + sigOff, hyper_multicore::shmem::data_plane::CompareOp::GreaterEqual, gen);
#endif
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
}

__aicore__ inline void RunGradPrefixFallbackB1Aiv(uint32_t wid, int32_t gen, GM_ADDR *io,
                                                  const HyperMegaKdaGradTilingData *t,
                                                  uint32_t stripes) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t numAiv = 2U * t->numCubeCores;
  GM_ADDR ws = io[B_WORKSPACE];
  GM_ADDR sb = io[B_SEND_BUF];
  GM_ADDR rb = io[B_RECV_BUF];
  const uint64_t stateFloats = static_cast<uint64_t>(H) * d * d;
  bool hasExcl = false;

  for (uint32_t k = 0; k < t->scanRounds; ++k) {
    const uint32_t dist = 1U << k;
    RunGradPrefixFallbackRoundSendWait(wid, gen, k, dist, stripes, io, t);
    if (rank + dist < cp) {
      GM_ADDR peerSlot = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
      const bool peerHasA = (rank + 2U * dist < cp);
      const uint64_t copyFloats = peerHasA ? (2ULL * stateFloats) : stateFloats;
      if (!hasExcl) {
        RunBwdCopyStateAiv(wid, peerSlot, ws + t->wsRevExclOff, copyFloats, numAiv);
        hasExcl = true;
      } else {
        RunBwdMatmul128Aiv(wid, io, t, ws + t->wsRevExclOff + t->scanHalfBytes, peerSlot,
                           ws + t->wsRevExclOff, ws + t->wsRevExclOff);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        if (k + 1U < t->scanRounds && peerHasA) {
          RunBwdMatmul128Aiv(wid, io, t, peerSlot + t->scanHalfBytes,
                             ws + t->wsRevExclOff + t->scanHalfBytes, nullptr,
                             ws + t->wsRevExclOff + t->scanHalfBytes);
        }
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();

      if (k + 1U < t->scanRounds && rank > 0U) {
        RunBwdMatmul128Aiv(wid, io, t, ws + t->wsRevSelfOff + t->scanHalfBytes, peerSlot,
                           ws + t->wsRevSelfOff, ws + t->wsRevSelfOff);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        if (peerHasA) {
          RunBwdMatmul128Aiv(wid, io, t, peerSlot + t->scanHalfBytes,
                             ws + t->wsRevSelfOff + t->scanHalfBytes, nullptr,
                             ws + t->wsRevSelfOff + t->scanHalfBytes);
          PipeBarrier<PIPE_ALL>();
          SyncAll();
        }
        RunBwdCopyStateAiv(wid, ws + t->wsRevSelfOff, sb + t->sendScanOff, copyFloats, numAiv);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
      }
    }
  }
}

__aicore__ inline void RunGradPrefixFallbackB1Aic(uint32_t core, GM_ADDR *io,
                                                  const HyperMegaKdaGradTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  GM_ADDR ws = io[B_WORKSPACE];
  GM_ADDR rb = io[B_RECV_BUF];
  bool hasExcl = false;
  for (uint32_t k = 0; k < t->scanRounds; ++k) {
    const uint32_t dist = 1U << k;
    SyncAll();
    if (rank + dist < cp) {
      GM_ADDR peerSlot = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
      const bool peerHasA = (rank + 2U * dist < cp);
      if (!hasExcl) {
        hasExcl = true;
      } else {
        RunBwdMatmul128Aic(core, io, t, ws + t->wsRevExclOff + t->scanHalfBytes, peerSlot, true);
        SyncAll();
        if (k + 1U < t->scanRounds && peerHasA) {
          RunBwdMatmul128Aic(core, io, t, peerSlot + t->scanHalfBytes,
                             ws + t->wsRevExclOff + t->scanHalfBytes, false);
        }
      }
      SyncAll();
      if (k + 1U < t->scanRounds && rank > 0U) {
        RunBwdMatmul128Aic(core, io, t, ws + t->wsRevSelfOff + t->scanHalfBytes, peerSlot, true);
        SyncAll();
        if (peerHasA) {
          RunBwdMatmul128Aic(core, io, t, peerSlot + t->scanHalfBytes,
                             ws + t->wsRevSelfOff + t->scanHalfBytes, false);
          SyncAll();
        }
        SyncAll();
      }
    }
  }
}

__aicore__ inline void RunGradCpFallbackB1Aic(uint32_t core, GM_ADDR *io,
                                              const HyperMegaKdaGradTilingData *t,
                                              bool isPrefix, bool checkZero) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t numAiv = 2U * t->numCubeCores;
  GM_ADDR ev = io[B_EVENT];
  GM_ADDR ws = io[B_WORKSPACE];
  GM_ADDR rb = io[B_RECV_BUF];

  if (rank + 1U == cp) {
    RunPhaseB1BwdHAic(core, io, t, false);
  } else if (rank > 0U) {
    RunPhaseB1BwdHAic(core, io, t, true);
  }
  SyncAll();

  if (!isPrefix) {
    const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAic(ev, t->eventCounterBytes, cp, numAiv);
    SyncAll();
    if (rank + 1U < cp && !zeroTransition && (cp - 1U) > (rank + 1U)) {
      SyncAll();
      for (int32_t src = static_cast<int32_t>(cp) - 2; src >= static_cast<int32_t>(rank) + 1; --src) {
        GM_ADDR slotBase = rb + t->recvScanOff + static_cast<uint64_t>(src) * t->scanSlotBytes;
        RunBwdMatmul128Aic(core, io, t, slotBase + t->scanHalfBytes, ws + t->wsRevExclOff, true);
        SyncAll();
      }
    }
  } else {
    RunGradPrefixFallbackB1Aic(core, io, t);
  }
  if (rank + 1U < cp) {
    RunPhaseB1BwdHAic(core, io, t, false);
  }
  SyncAll();
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_CP_H
