// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Zero-SyncAll Ascend 950DT (arch35 / DAV_3510) SHMEM Context Parallelism (CP) kernels:
//   - Covers CP = 2 / 4 / 8 / 16 / 32 / 64 / 128 via O(log CP) doubling PrefixSum (up to 7 rounds)
//   - Head-Group sliceable ([headOffset, headOffset + headCount)) for Compute || SHMEM || dW overlap
//   - Native 950DT FP32xFP32->FP32 Cube GEMM via CATLASS BlockMmadTla (zero BF16 rounding across rounds)
//   - Double-buffered SHMEM recv halves (fwd/bwd physically isolated, 2 banks per direction + per-slot ack)
//   - ZERO SyncAll() anywhere: all intra-rank synchronization uses AIMix GM Events
#ifndef HYPER_MULTICORE_KDA950_CP_SHMEM_H_
#define HYPER_MULTICORE_KDA950_CP_SHMEM_H_

#include <cstdint>
#include "kernel_operator.h"
#include "common/mega_kda/kda950_launch_descriptor.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

#ifdef __DAV_CUBE__
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#else
#include "data_plane/rma.h"
#endif

namespace MulticoreKda950 {

constexpr uint32_t KDA950_CP_MAX_SCAN_ROUNDS = 8U;     // 8 slots for CP<=8 direct-AG & up to CP=128 (7 doubling rounds)
constexpr uint32_t KDA950_CP_SIG_STRIDE_INTS = 16U;    // 64B cache-line per signal slot
constexpr uint32_t KDA950_CP_MAX_PARAM_WORKERS = 64U;  // 64 AIVs on Ascend 950DT

struct Kda950CpCommLayout {
  uint64_t matBytes;          // H * 128 * 128 * 4B (aligned 512)
  uint64_t haloBytes;         // H * 3 * 3 * 128 * 4B (aligned 512; covers BF16 fwd & FP32 bwd)
  uint64_t paramFloats;       // aligned to 512 floats
  uint64_t paramBytes;        // paramFloats * 4B (aligned 512)

  // commSend offsets
  uint64_t sendM0Off;
  uint64_t sendM1Off;
  uint64_t sendBOff;
  uint64_t sendHaloOff;
  uint64_t sendParamOff;
  uint64_t sendTotalBytes;

  // commRecv: 2 physically isolated direction halves (fwd=0, bwd=1); each half has 2 banks (gen & 1) + signals
  uint64_t bankRoundsOff;     // 7 * 2 * matBytes (round r: recvM, recvB)
  uint64_t bankShiftBOff;     // matBytes
  uint64_t bankHaloOff;       // haloBytes
  uint64_t bankParamOff;      // 7 * paramBytes
  uint64_t bankStride;
  uint64_t halfSigOff;        // offset of signal array within each direction half
  uint64_t halfSigBytes;
  uint64_t halfStride;        // total bytes of one direction half (2 banks + signals)
  uint64_t recvTotalBytes;    // 2 * halfStride
};

__aicore__ inline uint64_t AlignUp512U64(uint64_t v) {
  return (v + 511ULL) & ~511ULL;
}

__aicore__ inline Kda950CpCommLayout ComputeKda950CpCommLayout(uint32_t H) {
  Kda950CpCommLayout cl{};
  cl.matBytes = AlignUp512U64(static_cast<uint64_t>(H) * 128ULL * 128ULL * 4ULL);
  cl.haloBytes = AlignUp512U64(static_cast<uint64_t>(H) * 3ULL * 3ULL * 128ULL * 4ULL);
  const uint64_t rawFlatParamF = 3ULL * H * 128ULL * 4ULL + H + H * 128ULL + 128ULL;
  const uint64_t rawPerHeadParamF = static_cast<uint64_t>(H) * 1856ULL;
  const uint64_t rawParamF = (rawFlatParamF > rawPerHeadParamF) ? rawFlatParamF : rawPerHeadParamF;
  cl.paramFloats = (rawParamF + 511ULL) & ~511ULL;
  cl.paramBytes = AlignUp512U64(cl.paramFloats * 4ULL);

  cl.sendM0Off = 0ULL;
  cl.sendM1Off = cl.sendM0Off + cl.matBytes;
  cl.sendBOff = cl.sendM1Off + cl.matBytes;
  cl.sendHaloOff = cl.sendBOff + cl.matBytes;
  cl.sendParamOff = cl.sendHaloOff + cl.haloBytes;
  cl.sendTotalBytes = cl.sendParamOff + cl.paramBytes;

  cl.bankRoundsOff = 0ULL;
  cl.bankShiftBOff = cl.bankRoundsOff + static_cast<uint64_t>(KDA950_CP_MAX_SCAN_ROUNDS) * 2ULL * cl.matBytes;
  cl.bankHaloOff = cl.bankShiftBOff + cl.matBytes;
  cl.bankParamOff = cl.bankHaloOff + cl.haloBytes;
  cl.bankStride = cl.bankParamOff + static_cast<uint64_t>(KDA950_CP_MAX_SCAN_ROUNDS) * cl.paramBytes;

  const uint64_t sigSlots =
      (6ULL + 4ULL * KDA950_CP_MAX_SCAN_ROUNDS) * static_cast<uint64_t>(H) +
      2ULL * KDA950_CP_MAX_SCAN_ROUNDS * KDA950_CP_MAX_PARAM_WORKERS;
  cl.halfSigOff = 2ULL * cl.bankStride;
  cl.halfSigBytes = AlignUp512U64(sigSlots * KDA950_CP_SIG_STRIDE_INTS * sizeof(int32_t));
  cl.halfStride = cl.halfSigOff + cl.halfSigBytes;
  cl.recvTotalBytes = 2ULL * cl.halfStride;
  return cl;
}

__aicore__ inline uint64_t CpRecvBankBase(const Kda950CpCommLayout &cl, bool isBwd, uint32_t gen) {
  return (isBwd ? cl.halfStride : 0ULL) + static_cast<uint64_t>(gen & 1U) * cl.bankStride;
}

__aicore__ inline uint32_t CpSigHaloData(uint32_t /*H*/, uint32_t h) { return h; }
__aicore__ inline uint32_t CpSigHaloAck(uint32_t H, uint32_t h) { return H + h; }
__aicore__ inline uint32_t CpSigShiftData(uint32_t H, uint32_t slot) { return 2U * H + slot; }
__aicore__ inline uint32_t CpSigShiftAck(uint32_t H, uint32_t slot) { return 4U * H + slot; }
__aicore__ inline uint32_t CpSigScanData(uint32_t H, uint32_t r, uint32_t slot) {
  return 6U * H + r * (2U * H) + slot;
}
__aicore__ inline uint32_t CpSigScanAck(uint32_t H, uint32_t r, uint32_t slot) {
  return (6U + 2U * KDA950_CP_MAX_SCAN_ROUNDS) * H + r * (2U * H) + slot;
}
__aicore__ inline uint32_t CpSigParamData(uint32_t H, uint32_t r, uint32_t wid) {
  return (6U + 4U * KDA950_CP_MAX_SCAN_ROUNDS) * H + r * KDA950_CP_MAX_PARAM_WORKERS + wid;
}
__aicore__ inline uint32_t CpSigParamAck(uint32_t H, uint32_t r, uint32_t wid) {
  return (6U + 4U * KDA950_CP_MAX_SCAN_ROUNDS) * H +
         KDA950_CP_MAX_SCAN_ROUNDS * KDA950_CP_MAX_PARAM_WORKERS +
         r * KDA950_CP_MAX_PARAM_WORKERS + wid;
}

__aicore__ inline uint32_t CpRankMParity(uint32_t cpSize, uint32_t cpRank, uint32_t roundIdx, bool isBwd) {
  uint32_t count = 0U;
  for (uint32_t k = 0U; k < roundIdx; ++k) {
    const uint32_t d = 1U << k;
    const bool recvd = isBwd ? (cpRank > 0U && cpRank + d < cpSize) : (cpRank >= d && cpRank + 1U < cpSize);
    if (recvd) {
      ++count;
    }
  }
  return count & 1U;
}

#ifdef __DAV_CUBE__

// Native Ascend 950DT FP32xFP32->FP32 Cube GEMM (128x128 @ 128x128) via CATLASS BlockMmadTla.
// Runs pure AIC on Head-Group [headOffset, headOffset + headCount), writing tmpB = curM @ recvB
// and (when needM) nextM = curM @ recvM directly into opposite ping-pong M bank (zero M copy).
__aicore__ __attribute__((noinline)) void RunKda950CpScanGemmCube(
    GM_ADDR commSend, GM_ADDR commRecv, GM_ADDR cpScanTmpB,
    const Kda950CpShmemTiling &t, bool isBwd,
    uint32_t logicalCore, uint32_t logicalCount) {
  using namespace AscendC;
  if (logicalCount == 0U || logicalCore >= logicalCount || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }
  const uint32_t dist = 1U << t.roundIdx;
  const bool canRecv = isBwd
      ? (t.cpRank > 0U && t.cpRank + dist < t.cpSize)
      : (t.cpRank >= dist && t.cpRank + 1U < t.cpSize);
  if (!canRecv) {
    return;
  }
  const bool needM = (t.roundIdx + 1U) < t.numRounds;

  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, isBwd, t.gen);
  const uint64_t rOff = bankOff + cl.bankRoundsOff + static_cast<uint64_t>(t.roundIdx) * 2ULL * cl.matBytes;
  const uint32_t mParity = CpRankMParity(t.cpSize, t.cpRank, t.roundIdx, isBwd);
  const uint64_t curMOff = (mParity == 0U) ? cl.sendM0Off : cl.sendM1Off;
  const uint64_t nextMOff = (mParity == 0U) ? cl.sendM1Off : cl.sendM0Off;

  __gm__ float *curMBase = reinterpret_cast<__gm__ float *>(commSend + curMOff);
  __gm__ float *nextMBase = reinterpret_cast<__gm__ float *>(commSend + nextMOff);
  __gm__ float *recvMBase = reinterpret_cast<__gm__ float *>(commRecv + rOff);
  __gm__ float *recvBBase = reinterpret_cast<__gm__ float *>(commRecv + rOff + cl.matBytes);
  __gm__ float *tmpBBase = reinterpret_cast<__gm__ float *>(cpScanTmpB);

  using ArchTag = Catlass::Arch::Ascend950;
  using DispatchPolicy = Catlass::Gemm::MmadPingpongTlaMulti<ArchTag, true, false>;
  using L1Shape = tla::Shape<tla::Int<128>, tla::Int<128>, tla::Int<128>>;
  using L0ShapeF32 = tla::Shape<tla::Int<128>, tla::Int<128>, tla::Int<32>>;
  using TileCopyFF = Catlass::Gemm::Tile::PackedTileCopyTla<
      ArchTag, float, Catlass::layout::RowMajor, float, Catlass::layout::RowMajor,
      float, Catlass::layout::RowMajor>;
  using BlockFF = Catlass::Gemm::Block::BlockMmadTla<
      DispatchPolicy, L1Shape, L0ShapeF32, float, float, float, void, TileCopyFF>;

  constexpr uint32_t D = 128U;
  constexpr uint64_t MAT = static_cast<uint64_t>(D) * D;
  auto layout = tla::MakeLayout<float, Catlass::layout::RowMajor>(D, D);
  Catlass::GemmCoord shape{D, D, D};
  Catlass::Arch::Resource<ArchTag> resource;
  BlockFF mm(resource);
  mm.preSetFlags();

  for (uint32_t hi = logicalCore; hi < t.headCount; hi += logicalCount) {
    const uint32_t h = t.headOffset + hi;
    const uint64_t hOff = static_cast<uint64_t>(h) * MAT;

    // 1. tmpB[h] = curM[h] @ recvB[h]
    {
      GlobalTensor<float> gA, gB, gC;
      gA.SetGlobalBuffer(curMBase + hOff, MAT);
      gB.SetGlobalBuffer(recvBBase + hOff, MAT);
      gC.SetGlobalBuffer(tmpBBase + hOff, MAT);
      auto tA = tla::MakeTensor(gA[0], layout, Catlass::Arch::PositionGM{});
      auto tB = tla::MakeTensor(gB[0], layout, Catlass::Arch::PositionGM{});
      auto tC = tla::MakeTensor(gC[0], layout, Catlass::Arch::PositionGM{});
      auto bA = GetTile(tA, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.k()));
      auto bB = GetTile(tB, tla::MakeCoord(0, 0), tla::MakeShape(shape.k(), shape.n()));
      auto bC = GetTile(tC, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.n()));
      mm(bA, bB, bC, shape);
    }

    // 2. nextM[h] = curM[h] @ recvM[h] (direct ping-pong M bank writeback)
    if (needM) {
      GlobalTensor<float> gA, gB, gC;
      gA.SetGlobalBuffer(curMBase + hOff, MAT);
      gB.SetGlobalBuffer(recvMBase + hOff, MAT);
      gC.SetGlobalBuffer(nextMBase + hOff, MAT);
      auto tA = tla::MakeTensor(gA[0], layout, Catlass::Arch::PositionGM{});
      auto tB = tla::MakeTensor(gB[0], layout, Catlass::Arch::PositionGM{});
      auto tC = tla::MakeTensor(gC[0], layout, Catlass::Arch::PositionGM{});
      auto bA = GetTile(tA, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.k()));
      auto bB = GetTile(tB, tla::MakeCoord(0, 0), tla::MakeShape(shape.k(), shape.n()));
      auto bC = GetTile(tC, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.n()));
      mm(bA, bB, bC, shape);
    }
  }
  mm.finalWaitFlags();
  PipeBarrier<PIPE_ALL>();
}

#else  // !__DAV_CUBE__ (AIV kernels)

__aicore__ inline __gm__ int32_t *CpSigPtr950(
    GM_ADDR commRecv, const Kda950CpCommLayout &cl, bool isBwd, uint32_t slot) {
  const uint64_t sigBase = (isBwd ? cl.halfStride : 0ULL) + cl.halfSigOff;
  return reinterpret_cast<__gm__ int32_t *>(commRecv + sigBase) +
         static_cast<uint64_t>(slot) * KDA950_CP_SIG_STRIDE_INTS;
}

// Multi-AIV-safe symmetric PUT: prefers double-buffered MTE direct remote GM write via caller-owned UB
// (100% lock-free across all 64 AIVs without touching shared UDMA QP0 and without full-cache dcci_entire_cache()),
// with fallback to tp::put for non-MTE peers.
// Note: MTE3 writes bypass scalar DCache; PipeBarrier<PIPE_ALL>() guarantees MTE3 completion before signal_set.
__aicore__ inline void CpPutBytesMteIntoPipe950(
    __gm__ uint8_t *rDst, __gm__ uint8_t *lSrc, uint32_t bytes,
    __ubuf__ uint8_t *ubPing, __ubuf__ uint8_t *ubPong, uint32_t halfBlk) {
  using namespace AscendC;
  namespace cann_dev = hyper_multicore::shmem::cann::device;
  if (bytes <= halfBlk) {
    cann_dev::copy_gm_to_ub(ubPing, lSrc, bytes);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    cann_dev::copy_ub_to_gm(rDst, ubPing, bytes);
    return;
  }
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
  uint32_t blkIdx = 0U;
  for (uint32_t off = 0U; off < bytes; off += halfBlk, ++blkIdx) {
    const uint32_t chunk = (bytes - off < halfBlk) ? (bytes - off) : halfBlk;
    const TEventID ev = (blkIdx & 1U) ? EVENT_ID1 : EVENT_ID0;
    __ubuf__ uint8_t *ub = (blkIdx & 1U) ? ubPong : ubPing;
    WaitFlag<HardEvent::MTE3_MTE2>(ev);
    cann_dev::copy_gm_to_ub(ub, lSrc + off, chunk);
    SetFlag<HardEvent::MTE2_MTE3>(ev);
    WaitFlag<HardEvent::MTE2_MTE3>(ev);
    cann_dev::copy_ub_to_gm(rDst + off, ub, chunk);
    SetFlag<HardEvent::MTE3_MTE2>(ev);
  }
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

__aicore__ inline void CpPutBytes950(
    __gm__ void *remoteDst, __gm__ const void *localSrc, uint32_t bytes, int32_t targetPe) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  namespace cann_dev = hyper_multicore::shmem::cann::device;
  if (bytes == 0U) {
    return;
  }
  uint64_t ubAddr = 0ULL;
  uint64_t ubBytes = 0ULL;
  if (cann_dev::query_mte_resources(targetPe, ubAddr, ubBytes)) {
    __gm__ uint8_t *rDst = reinterpret_cast<__gm__ uint8_t *>(cann_dev::remote_ptr(remoteDst, targetPe));
    __gm__ uint8_t *lSrc = reinterpret_cast<__gm__ uint8_t *>(const_cast<__gm__ void *>(localSrc));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    constexpr uint32_t HALF_BLK = 32768U;  // 32 KiB ping + 32 KiB pong = 64 KiB UB (2 bursts for 64 KiB mat)
    pipe.InitBuffer(buf, 2U * HALF_BLK);
    auto pingT = buf.GetWithOffset<uint8_t>(HALF_BLK, 0U);
    auto pongT = buf.GetWithOffset<uint8_t>(HALF_BLK, HALF_BLK);
    __ubuf__ uint8_t *ubPing = reinterpret_cast<__ubuf__ uint8_t *>(pingT.GetPhyAddr());
    __ubuf__ uint8_t *ubPong = reinterpret_cast<__ubuf__ uint8_t *>(pongT.GetPhyAddr());
    CpPutBytesMteIntoPipe950(rDst, lSrc, bytes, ubPing, ubPong, HALF_BLK);
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
    return;
  }
  tp::put(remoteDst, localSrc, bytes, targetPe);
}

__aicore__ inline void CpPutSignal950(
    __gm__ void *remoteDst, __gm__ const void *localSrc, uint32_t bytes,
    __gm__ int32_t *remoteSig, int32_t sigVal, int32_t targetPe) {
  CpPutBytes950(remoteDst, localSrc, bytes, targetPe);
  hyper_multicore::shmem::data_plane::signal_set(remoteSig, sigVal, targetPe);
}

// Single-TPipe fused M+B PUT + signal (halves TPipe/barrier overhead on multi-round doubling scan).
__aicore__ inline void CpPutTwoSignals950(
    __gm__ void *remoteDst1, __gm__ const void *localSrc1, uint32_t bytes1,
    __gm__ void *remoteDst2, __gm__ const void *localSrc2, uint32_t bytes2,
    __gm__ int32_t *remoteSig, int32_t sigVal, int32_t targetPe) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  namespace cann_dev = hyper_multicore::shmem::cann::device;
  uint64_t ubAddr = 0ULL;
  uint64_t ubBytes = 0ULL;
  if (cann_dev::query_mte_resources(targetPe, ubAddr, ubBytes)) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    constexpr uint32_t HALF_BLK = 32768U;
    pipe.InitBuffer(buf, 2U * HALF_BLK);
    auto pingT = buf.GetWithOffset<uint8_t>(HALF_BLK, 0U);
    auto pongT = buf.GetWithOffset<uint8_t>(HALF_BLK, HALF_BLK);
    __ubuf__ uint8_t *ubPing = reinterpret_cast<__ubuf__ uint8_t *>(pingT.GetPhyAddr());
    __ubuf__ uint8_t *ubPong = reinterpret_cast<__ubuf__ uint8_t *>(pongT.GetPhyAddr());
    if (bytes1 > 0U) {
      CpPutBytesMteIntoPipe950(
          reinterpret_cast<__gm__ uint8_t *>(cann_dev::remote_ptr(remoteDst1, targetPe)),
          reinterpret_cast<__gm__ uint8_t *>(const_cast<__gm__ void *>(localSrc1)),
          bytes1, ubPing, ubPong, HALF_BLK);
    }
    if (bytes2 > 0U) {
      CpPutBytesMteIntoPipe950(
          reinterpret_cast<__gm__ uint8_t *>(cann_dev::remote_ptr(remoteDst2, targetPe)),
          reinterpret_cast<__gm__ uint8_t *>(const_cast<__gm__ void *>(localSrc2)),
          bytes2, ubPing, ubPong, HALF_BLK);
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  } else {
    if (bytes1 > 0U) tp::put(remoteDst1, localSrc1, bytes1, targetPe);
    if (bytes2 > 0U) tp::put(remoteDst2, localSrc2, bytes2, targetPe);
  }
  tp::signal_set(remoteSig, sigVal, targetPe);
}

// 1. Zero-SyncAll Forward 3-token Causal ShortConv Halo exchange (per-head put_signal, Head-Group sliceable).
__aicore__ __attribute__((noinline)) void RunKda950CpConvHaloFwdAiv(
    GM_ADDR qInAddr, GM_ADDR kInAddr, GM_ADDR vInAddr,
    GM_ADDR cpConvStateDstAddr, GM_ADDR commSend, GM_ADDR commRecv,
    const Kda950CpShmemTiling &t, bool hasInPrefix,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t HEAD_HALO_ELEMS = 9U * D;  // [3 (q,k,v), 3 (taps), 128] BF16
  constexpr uint32_t HEAD_HALO_BYTES = HEAD_HALO_ELEMS * sizeof(bfloat16_t);
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, false, t.gen);
  __gm__ bfloat16_t *sendHalo = reinterpret_cast<__gm__ bfloat16_t *>(commSend + cl.sendHaloOff);
  __gm__ bfloat16_t *recvHalo = reinterpret_cast<__gm__ bfloat16_t *>(commRecv + bankOff + cl.bankHaloOff);
  __gm__ bfloat16_t *dstConv = reinterpret_cast<__gm__ bfloat16_t *>(cpConvStateDstAddr);
  GM_ADDR srcAddrs[3] = {qInAddr, kInAddr, vInAddr};
  const uint32_t lastSegStart = t.boundaryEnd;
  const int32_t gen = static_cast<int32_t>(t.gen);

  for (uint32_t hi = logicalWorker; hi < t.headCount; hi += logicalWorkers) {
    const uint32_t h = t.headOffset + hi;
    const uint64_t hOff = static_cast<uint64_t>(h) * HEAD_HALO_ELEMS;

    // Pack & send tail 3 tokens to cpRank + 1
    if (t.cpRank + 1U < t.cpSize) {
      const int32_t dstPeer = static_cast<int32_t>(t.cpRank + 1U);
      uint64_t mteUbAddr = 0ULL;
      uint64_t mteUbBytes = 0ULL;
      const bool useMteDirect = hyper_multicore::shmem::cann::device::query_mte_resources(dstPeer, mteUbAddr, mteUbBytes);
      if (gen >= 3) {
        tp::signal_wait(CpSigPtr950(commRecv, cl, false, CpSigHaloAck(t.totalHeads, h)),
                        tp::CompareOp::GreaterEqual, gen - 2);
      }
      {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buf;
        pipe.InitBuffer(buf, HEAD_HALO_BYTES);
        auto rowBuf = buf.Get<bfloat16_t>();
        Duplicate(rowBuf, static_cast<bfloat16_t>(0), HEAD_HALO_ELEMS);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t w = 0U; w < 3U; ++w) {
          __gm__ bfloat16_t *srcBase = reinterpret_cast<__gm__ bfloat16_t *>(srcAddrs[w]);
          for (uint32_t k = 0U; k < 3U; ++k) {
            const int64_t tok = static_cast<int64_t>(t.seqLen) - 3LL + static_cast<int64_t>(k);
            if (tok >= static_cast<int64_t>(lastSegStart) && tok < static_cast<int64_t>(t.seqLen)) {
              GlobalTensor<bfloat16_t> sGm;
              sGm.SetGlobalBuffer(
                  srcBase + (static_cast<uint64_t>(tok) * t.totalHeads + h) * D, D);
              DataCopy(rowBuf[(w * 3U + k) * D], sGm, D);
            }
          }
        }
        PipeBarrier<PIPE_ALL>();
        if (useMteDirect) {
          __gm__ uint8_t *rDst = reinterpret_cast<__gm__ uint8_t *>(
              hyper_multicore::shmem::cann::device::remote_ptr(recvHalo + hOff, dstPeer));
          __ubuf__ uint8_t *ubPtr = reinterpret_cast<__ubuf__ uint8_t *>(rowBuf.GetPhyAddr());
          hyper_multicore::shmem::cann::device::copy_ub_to_gm(rDst, ubPtr, HEAD_HALO_BYTES);
          PipeBarrier<PIPE_ALL>();
        } else {
          GlobalTensor<bfloat16_t> shGm;
          shGm.SetGlobalBuffer(sendHalo + hOff, HEAD_HALO_ELEMS);
          DataCopy(shGm, rowBuf, HEAD_HALO_ELEMS);
          PipeBarrier<PIPE_ALL>();
        }
        pipe.Destroy();
      }
      if (useMteDirect) {
        tp::signal_set(CpSigPtr950(commRecv, cl, false, CpSigHaloData(t.totalHeads, h)), gen, dstPeer);
      } else {
        CpPutSignal950(
            recvHalo + hOff, sendHalo + hOff, HEAD_HALO_BYTES,
            CpSigPtr950(commRecv, cl, false, CpSigHaloData(t.totalHeads, h)),
            gen, dstPeer);
      }
    }

    // Receive from cpRank - 1 and materialize cpConvState[h]
    if (t.cpRank > 0U) {
      tp::signal_wait(CpSigPtr950(commRecv, cl, false, CpSigHaloData(t.totalHeads, h)),
                      tp::CompareOp::GreaterEqual, gen);
      {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buf;
        pipe.InitBuffer(buf, HEAD_HALO_BYTES);
        auto rowBuf = buf.Get<bfloat16_t>();
        if (hasInPrefix) {
          GlobalTensor<bfloat16_t> rhGm;
          rhGm.SetGlobalBuffer(recvHalo + hOff, HEAD_HALO_ELEMS);
          DataCopy(rowBuf, rhGm, HEAD_HALO_ELEMS);
        } else {
          Duplicate(rowBuf, static_cast<bfloat16_t>(0), HEAD_HALO_ELEMS);
        }
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<bfloat16_t> dcGm;
        dcGm.SetGlobalBuffer(dstConv + hOff, HEAD_HALO_ELEMS);
        DataCopy(dcGm, rowBuf, HEAD_HALO_ELEMS);
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
      }
      tp::signal_set(CpSigPtr950(commRecv, cl, false, CpSigHaloAck(t.totalHeads, h)),
                     gen, static_cast<int32_t>(t.cpRank - 1U));
    } else if (dstConv != nullptr) {
      TPipe pipe;
      TBuf<TPosition::VECCALC> buf;
      pipe.InitBuffer(buf, HEAD_HALO_BYTES);
      auto rowBuf = buf.Get<bfloat16_t>();
      Duplicate(rowBuf, static_cast<bfloat16_t>(0), HEAD_HALO_ELEMS);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<bfloat16_t> dcGm;
      dcGm.SetGlobalBuffer(dstConv + hOff, HEAD_HALO_ELEMS);
      DataCopy(dcGm, rowBuf, HEAD_HALO_ELEMS);
      PipeBarrier<PIPE_ALL>();
      pipe.Destroy();
    }
  }
}

// 2. Zero-SyncAll Backward 3-token Causal ShortConv Halo gradient exchange (per-head put_signal).
// Rank > 0 computes exact 3-token left-boundary dx_tail[0..2] (FP32) from (convStateIn, x[0..2], dy[0..2], w)
// and sends to cpRank - 1; cpRank < cpSize - 1 adds recv_dx_tail[0..2] onto dq/dk/dv[S-3..S-1].
__aicore__ __attribute__((noinline)) void RunKda950CpConvHaloBwdAiv(
    GM_ADDR qRawAddr, GM_ADDR kRawAddr, GM_ADDR vRawAddr,
    GM_ADDR dqConvAddr, GM_ADDR dkConvAddr, GM_ADDR dvConvAddr,
    GM_ADDR wConvQAddr, GM_ADDR wConvKAddr, GM_ADDR wConvVAddr,
    GM_ADDR cpConvStateInAddr,
    GM_ADDR dqOutAddr, GM_ADDR dkOutAddr, GM_ADDR dvOutAddr,
    GM_ADDR commSend, GM_ADDR commRecv,
    const Kda950CpShmemTiling &t, bool hasInPrefix, bool hasOutSuffix,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t HEAD_HALO_ELEMS = 9U * D;  // [3 (q,k,v), 3 (tail tokens S-3..S-1), 128] FP32
  constexpr uint32_t HEAD_HALO_BYTES = HEAD_HALO_ELEMS * sizeof(float);
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, true, t.gen);
  __gm__ float *sendHalo = reinterpret_cast<__gm__ float *>(commSend + cl.sendHaloOff);
  __gm__ float *recvHalo = reinterpret_cast<__gm__ float *>(commRecv + bankOff + cl.bankHaloOff);
  GM_ADDR xAddrs[3] = {qRawAddr, kRawAddr, vRawAddr};
  GM_ADDR dyAddrs[3] = {dqConvAddr, dkConvAddr, dvConvAddr};
  GM_ADDR wAddrs[3] = {wConvQAddr, wConvKAddr, wConvVAddr};
  GM_ADDR dxAddrs[3] = {dqOutAddr, dkOutAddr, dvOutAddr};
  const uint32_t firstSegEnd = (t.boundaryEnd > 0U && t.boundaryEnd <= t.seqLen) ? t.boundaryEnd : t.seqLen;
  const uint32_t validLead = (firstSegEnd < 3U) ? firstSegEnd : 3U;
  const int32_t gen = static_cast<int32_t>(t.gen);

  for (uint32_t hi = logicalWorker; hi < t.headCount; hi += logicalWorkers) {
    const uint32_t h = t.headOffset + hi;
    const uint64_t hOff = static_cast<uint64_t>(h) * HEAD_HALO_ELEMS;

    // Rank > 0: compute exact 3-token dxTail for cpRank - 1 and send
    if (t.cpRank > 0U) {
      const int32_t dstPeer = static_cast<int32_t>(t.cpRank - 1U);
      uint64_t mteUbAddr = 0ULL;
      uint64_t mteUbBytes = 0ULL;
      const bool useMteDirect = hyper_multicore::shmem::cann::device::query_mte_resources(dstPeer, mteUbAddr, mteUbBytes);
      if (gen >= 3) {
        tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigHaloAck(t.totalHeads, h)),
                        tp::CompareOp::GreaterEqual, gen - 2);
      }
      {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buf;
        const uint32_t uOut = 0U;                           // 9 * 128 * 4B = 4608B
        const uint32_t uX = uOut + 4608U;                   // 6 * 128 * 4B = 3072B (halo[0..2] + x[0..2])
        const uint32_t uDy = uX + 3072U;                    // 3 * 128 * 4B = 1536B
        const uint32_t uDz = uDy + 1536U;                   // 3 * 128 * 4B = 1536B
        const uint32_t uW = uDz + 1536U;                    // 4 * 128 * 4B = 2048B
        const uint32_t uWRaw = uW + 2048U;                  // 4 * 128 * 4B = 2048B
        const uint32_t uBf = uWRaw + 2048U;                 // 6 * 128 * 2B = 1536B
        const uint32_t uTmp = uBf + 1536U;                  // 3 * 128 * 4B = 1536B
        const uint32_t uGIdx = uTmp + 1536U;                // 128 * 4B = 512B
        pipe.InitBuffer(buf, uGIdx + 512U + 512U);

        auto outFp = buf.GetWithOffset<float>(HEAD_HALO_ELEMS, uOut);
        auto xFp = buf.GetWithOffset<float>(6U * D, uX);
        auto dyFp = buf.GetWithOffset<float>(3U * D, uDy);
        auto dzFp = buf.GetWithOffset<float>(3U * D, uDz);
        auto wTap = buf.GetWithOffset<float>(4U * D, uW);
        auto wRaw = buf.GetWithOffset<float>(4U * D, uWRaw);
        auto bfTmp = buf.GetWithOffset<bfloat16_t>(6U * D, uBf);
        auto t0 = buf.GetWithOffset<float>(3U * D, uTmp);
        auto t1 = buf.GetWithOffset<float>(D, uTmp + D * sizeof(float));
        auto gIdx = buf.GetWithOffset<uint32_t>(D, uGIdx);

        Duplicate(outFp, 0.0f, HEAD_HALO_ELEMS);
        for (uint32_t i = 0U; i < D; ++i) {
          gIdx.SetValue(i, i * 4U * static_cast<uint32_t>(sizeof(float)));
        }
        PipeBarrier<PIPE_ALL>();

        if (hasInPrefix && cpConvStateInAddr != nullptr && validLead > 0U) {
          for (uint32_t which = 0U; which < 3U; ++which) {
            // Load weights [128, 4] BF16 -> wTap[4, 128] FP32
            GlobalTensor<bfloat16_t> wGm;
            wGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t *>(wAddrs[which]) + static_cast<uint64_t>(h) * 4ULL * D,
                4U * D);
            DataCopy(bfTmp, wGm, 4U * D);
            PipeBarrier<PIPE_ALL>();
            Cast(wRaw, bfTmp, RoundMode::CAST_NONE, 4U * D);
            PipeBarrier<PIPE_V>();
            for (uint32_t tap = 0U; tap < 4U; ++tap) {
              Gather(wTap[tap * D], wRaw, gIdx, tap * static_cast<uint32_t>(sizeof(float)), D);
            }
            PipeBarrier<PIPE_ALL>();

            // Load halo[0..2] from cpConvStateIn[h, which, 0..2] and x[0..validLead-1]
            GlobalTensor<bfloat16_t> cGm;
            cGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t *>(cpConvStateInAddr) +
                ((static_cast<uint64_t>(h) * 3ULL + which) * 3ULL) * D,
                3U * D);
            DataCopy(bfTmp, cGm, 3U * D);
            __gm__ bfloat16_t *xBase = reinterpret_cast<__gm__ bfloat16_t *>(xAddrs[which]);
            __gm__ bfloat16_t *dyBase = reinterpret_cast<__gm__ bfloat16_t *>(dyAddrs[which]);
            for (uint32_t r = 0U; r < validLead; ++r) {
              GlobalTensor<bfloat16_t> xGm;
              xGm.SetGlobalBuffer(xBase + (static_cast<uint64_t>(r) * t.totalHeads + h) * D, D);
              DataCopy(bfTmp[(3U + r) * D], xGm, D);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(xFp, bfTmp, RoundMode::CAST_NONE, (3U + validLead) * D);
            PipeBarrier<PIPE_ALL>();

            for (uint32_t r = 0U; r < validLead; ++r) {
              GlobalTensor<bfloat16_t> dyGm;
              dyGm.SetGlobalBuffer(dyBase + (static_cast<uint64_t>(r) * t.totalHeads + h) * D, D);
              DataCopy(bfTmp[r * D], dyGm, D);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(dyFp, bfTmp, RoundMode::CAST_NONE, validLead * D);
            PipeBarrier<PIPE_V>();

            // Compute dz[0..validLead-1] = dy * silu'(z) in batched vector ops (3x fewer PipeBarriers)
            const uint32_t vLen = validLead * D;
            Duplicate(dzFp, 0.0f, 3U * D);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0U; r < validLead; ++r) {
              Mul(dzFp[r * D], xFp[(r + 0U) * D], wTap[0U * D], D);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t tap = 1U; tap < 4U; ++tap) {
              for (uint32_t r = 0U; r < validLead; ++r) {
                Mul(t0[r * D], xFp[(r + tap) * D], wTap[tap * D], D);
              }
              PipeBarrier<PIPE_V>();
              Add(dzFp, dzFp, t0, vLen);
              PipeBarrier<PIPE_V>();
            }
            // dzFp[0..vLen-1] holds z; compute t0 = sigmoid(clamp(z, -80, 80)), out-of-place via t0/t1
            Muls(t0, dzFp, -1.0f, vLen);
            PipeBarrier<PIPE_V>();
            Mins(t0, t0, 80.0f, vLen);
            PipeBarrier<PIPE_V>();
            Maxs(t0, t0, -80.0f, vLen);
            PipeBarrier<PIPE_V>();
            Exp(t0, t0, vLen);
            PipeBarrier<PIPE_V>();
            Adds(t0, t0, 1.0f, vLen);
            PipeBarrier<PIPE_V>();
            // Reuse xFp[0..vLen-1] as scratch for 1.0f / (1 + exp(-z)) since xFp is no longer needed
            Duplicate(xFp, 1.0f, vLen);
            PipeBarrier<PIPE_V>();
            Div(t0, xFp, t0, vLen);  // t0 = s
            PipeBarrier<PIPE_V>();
            Sub(xFp, xFp, t0, vLen);  // xFp = 1 - s
            PipeBarrier<PIPE_V>();
            Mul(dzFp, dzFp, xFp, vLen);  // dzFp = z * (1 - s)
            PipeBarrier<PIPE_V>();
            Adds(dzFp, dzFp, 1.0f, vLen);  // dzFp = 1 + z * (1 - s)
            PipeBarrier<PIPE_V>();
            Mul(dzFp, dzFp, t0, vLen);     // dzFp = silu'(z)
            PipeBarrier<PIPE_V>();
            Mul(dzFp, dzFp, dyFp, vLen);   // dzFp = dy * silu'(z)
            PipeBarrier<PIPE_V>();

            // dxTail[0] (for S-3) = w[0] * dz[0]
            // dxTail[1] (for S-2) = w[1] * dz[0] + w[0] * dz[1]
            // dxTail[2] (for S-1) = w[2] * dz[0] + w[1] * dz[1] + w[0] * dz[2]
            const uint32_t wOff = which * 3U * D;
            Mul(outFp[wOff + 0U * D], wTap[0U * D], dzFp[0U * D], D);
            Mul(outFp[wOff + 1U * D], wTap[1U * D], dzFp[0U * D], D);
            Mul(outFp[wOff + 2U * D], wTap[2U * D], dzFp[0U * D], D);
            PipeBarrier<PIPE_V>();
            if (validLead >= 2U) {
              Mul(t0, wTap[0U * D], dzFp[1U * D], D);
              Mul(t1, wTap[1U * D], dzFp[1U * D], D);
              PipeBarrier<PIPE_V>();
              Add(outFp[wOff + 1U * D], outFp[wOff + 1U * D], t0, D);
              Add(outFp[wOff + 2U * D], outFp[wOff + 2U * D], t1, D);
              PipeBarrier<PIPE_V>();
            }
            if (validLead >= 3U) {
              Mul(t0, wTap[0U * D], dzFp[2U * D], D);
              PipeBarrier<PIPE_V>();
              Add(outFp[wOff + 2U * D], outFp[wOff + 2U * D], t0, D);
              PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
          }
        }

        if (useMteDirect) {
          __gm__ uint8_t *rDst = reinterpret_cast<__gm__ uint8_t *>(
              hyper_multicore::shmem::cann::device::remote_ptr(recvHalo + hOff, dstPeer));
          __ubuf__ uint8_t *ubPtr = reinterpret_cast<__ubuf__ uint8_t *>(outFp.GetPhyAddr());
          hyper_multicore::shmem::cann::device::copy_ub_to_gm(rDst, ubPtr, HEAD_HALO_BYTES);
          PipeBarrier<PIPE_ALL>();
        } else {
          GlobalTensor<float> shGm;
          shGm.SetGlobalBuffer(sendHalo + hOff, HEAD_HALO_ELEMS);
          DataCopy(shGm, outFp, HEAD_HALO_ELEMS);
          PipeBarrier<PIPE_ALL>();
        }
        pipe.Destroy();
      }
      if (useMteDirect) {
        tp::signal_set(CpSigPtr950(commRecv, cl, true, CpSigHaloData(t.totalHeads, h)), gen, dstPeer);
      } else {
        CpPutSignal950(
            recvHalo + hOff, sendHalo + hOff, HEAD_HALO_BYTES,
            CpSigPtr950(commRecv, cl, true, CpSigHaloData(t.totalHeads, h)),
            gen, dstPeer);
      }
    }

    // Rank < cpSize - 1: receive dxTail from cpRank + 1 and add onto dq/dk/dv[S-3..S-1]
    if (t.cpRank + 1U < t.cpSize) {
      tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigHaloData(t.totalHeads, h)),
                      tp::CompareOp::GreaterEqual, gen);
      if (hasOutSuffix) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buf;
        const uint32_t uRecv = 0U;                // 9 * 128 * 4B = 4608B
        const uint32_t uCur = uRecv + 4608U;      // 3 * 128 * 4B = 1536B
        const uint32_t uBf = uCur + 1536U;        // 3 * 128 * 2B = 768B
        pipe.InitBuffer(buf, uBf + 768U + 512U);
        auto rFp = buf.GetWithOffset<float>(HEAD_HALO_ELEMS, uRecv);
        auto curFp = buf.GetWithOffset<float>(3U * D, uCur);
        auto curBf = buf.GetWithOffset<bfloat16_t>(3U * D, uBf);

        GlobalTensor<float> rhGm;
        rhGm.SetGlobalBuffer(recvHalo + hOff, HEAD_HALO_ELEMS);
        DataCopy(rFp, rhGm, HEAD_HALO_ELEMS);
        PipeBarrier<PIPE_ALL>();

        for (uint32_t which = 0U; which < 3U; ++which) {
          __gm__ bfloat16_t *dxBase = reinterpret_cast<__gm__ bfloat16_t *>(dxAddrs[which]);
          for (uint32_t k = 0U; k < 3U; ++k) {
            const int64_t tok = static_cast<int64_t>(t.seqLen) - 3LL + static_cast<int64_t>(k);
            if (tok >= static_cast<int64_t>(t.lastSegStart) && tok < static_cast<int64_t>(t.seqLen)) {
              GlobalTensor<bfloat16_t> dGm;
              dGm.SetGlobalBuffer(dxBase + (static_cast<uint64_t>(tok) * t.totalHeads + h) * D, D);
              DataCopy(curBf[k * D], dGm, D);
              PipeBarrier<PIPE_ALL>();
              Cast(curFp[k * D], curBf[k * D], RoundMode::CAST_NONE, D);
              PipeBarrier<PIPE_V>();
              Add(curFp[k * D], curFp[k * D], rFp[(which * 3U + k) * D], D);
              PipeBarrier<PIPE_V>();
              Cast(curBf[k * D], curFp[k * D], RoundMode::CAST_RINT, D);
              PipeBarrier<PIPE_ALL>();
              DataCopy(dGm, curBf[k * D], D);
              PipeBarrier<PIPE_ALL>();
            }
          }
        }
        pipe.Destroy();
      }
      tp::signal_set(CpSigPtr950(commRecv, cl, true, CpSigHaloAck(t.totalHeads, h)),
                     gen, static_cast<int32_t>(t.cpRank + 1U));
    }
  }
}

// 3. Zero-SyncAll 64-AIV Half-Head Unpack pre_process_{fwd,bwd} output hm/dhm [H, 128, 256] FP32 -> commSend (sendB, sendM0).
// Handles zero_trans (M=0) and inactive boundary ranks (B=0, M=0).
__aicore__ __attribute__((noinline)) void RunKda950CpUnpackSummaryAiv(
    GM_ADDR hmAddr, GM_ADDR commSend,
    const Kda950CpShmemTiling &t, bool hasActive, bool zeroTrans,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.headCount == 0U) {
    return;
  }
  constexpr uint32_t D = 128U;
  constexpr uint32_t HALF_R = 64U;
  constexpr uint64_t MAT = static_cast<uint64_t>(D) * D;
  constexpr uint32_t HALF_MAT = HALF_R * D;  // 8192 floats = 32 KiB
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  __gm__ float *hmBase = reinterpret_cast<__gm__ float *>(hmAddr);
  __gm__ float *sendM0 = reinterpret_cast<__gm__ float *>(commSend + cl.sendM0Off);
  __gm__ float *sendB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 2U * HALF_MAT * sizeof(float));  // 64 KiB
  auto tileB = buf.GetWithOffset<float>(HALF_MAT, 0U);
  auto tileM = buf.GetWithOffset<float>(HALF_MAT, HALF_MAT * sizeof(float));

  const DataCopyParams stridedRead{
      static_cast<uint16_t>(HALF_R),
      static_cast<uint16_t>((D * sizeof(float)) / 32U),
      static_cast<uint16_t>((D * sizeof(float)) / 32U),
      0U};

  const uint32_t numWork = 2U * t.headCount;
  for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
    const uint32_t h = t.headOffset + (wi >> 1U);
    const uint32_t half = wi & 1U;
    const uint32_t r0 = half * HALF_R;
    const uint64_t hHalfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(half) * HALF_MAT;
    const uint64_t hmHeadOff = static_cast<uint64_t>(h) * D * (2U * D);
    if (hasActive && hmBase != nullptr) {
      GlobalTensor<float> hmBGm;
      hmBGm.SetGlobalBuffer(hmBase + hmHeadOff + static_cast<uint64_t>(r0) * (2U * D),
                            static_cast<uint64_t>(HALF_R) * (2U * D));
      DataCopy(tileB, hmBGm, stridedRead);
    } else {
      Duplicate(tileB, 0.0f, HALF_MAT);
    }
    if (hasActive && !zeroTrans && hmBase != nullptr) {
      GlobalTensor<float> hmMGm;
      hmMGm.SetGlobalBuffer(hmBase + hmHeadOff + static_cast<uint64_t>(r0) * (2U * D) + D,
                            static_cast<uint64_t>(HALF_R) * (2U * D));
      DataCopy(tileM, hmMGm, stridedRead);
    } else {
      Duplicate(tileM, 0.0f, HALF_MAT);
    }
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> sbGm, smGm;
    sbGm.SetGlobalBuffer(sendB + hHalfOff, HALF_MAT);
    smGm.SetGlobalBuffer(sendM0 + hHalfOff, HALF_MAT);
    DataCopy(sbGm, tileB, HALF_MAT);
    DataCopy(smGm, tileM, HALF_MAT);
    PipeBarrier<PIPE_ALL>();
  }
  pipe.Destroy();
}

// Helper: materialize one 64x128 half-head from recvShiftB into outState (FP32 h0 or BF16 dht) across all seqNum segs.
__aicore__ inline void CpMaterializeHalfState950(
    GM_ADDR outStateAddr, __gm__ float *recvShiftB,
    AscendC::LocalTensor<float> fBuf, AscendC::LocalTensor<bfloat16_t> bBuf,
    uint32_t h, uint32_t half, uint32_t totalHeads, uint32_t seqNum,
    bool isBwd, bool hasInPrefix, bool hasOutSuffix, GM_ADDR fp32Tail = nullptr) {
  using namespace AscendC;
  if (outStateAddr == nullptr) {
    return;
  }
  constexpr uint32_t D = 128U;
  constexpr uint64_t MAT = static_cast<uint64_t>(D) * D;
  constexpr uint32_t HALF_MAT = 64U * D;  // 8192 floats = 32 KiB
  const uint64_t hHalfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(half) * HALF_MAT;
  const uint32_t effSeq = (seqNum > 0U) ? seqNum : 1U;

  if (!isBwd) {
    __gm__ float *dstBase = reinterpret_cast<__gm__ float *>(outStateAddr);
    if (hasInPrefix) {
      GlobalTensor<float> srcGm;
      srcGm.SetGlobalBuffer(recvShiftB + hHalfOff, HALF_MAT);
      DataCopy(fBuf, srcGm, HALF_MAT);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> dstGm;
      dstGm.SetGlobalBuffer(dstBase + hHalfOff, HALF_MAT);
      DataCopy(dstGm, fBuf, HALF_MAT);
      PipeBarrier<PIPE_ALL>();
    }
    const uint32_t zeroStart = hasInPrefix ? 1U : 0U;
    if (zeroStart < effSeq) {
      Duplicate(fBuf, 0.0f, HALF_MAT);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t seg = zeroStart; seg < effSeq; ++seg) {
        const uint64_t dstOff = (static_cast<uint64_t>(seg) * totalHeads + h) * MAT + static_cast<uint64_t>(half) * HALF_MAT;
        GlobalTensor<float> dstGm;
        dstGm.SetGlobalBuffer(dstBase + dstOff, HALF_MAT);
        DataCopy(dstGm, fBuf, HALF_MAT);
      }
      PipeBarrier<PIPE_ALL>();
    }
  } else {
    __gm__ bfloat16_t *dstBase = reinterpret_cast<__gm__ bfloat16_t *>(outStateAddr);
    if (hasOutSuffix) {
      GlobalTensor<float> srcGm;
      srcGm.SetGlobalBuffer(recvShiftB + hHalfOff, HALF_MAT);
      DataCopy(fBuf, srcGm, HALF_MAT);
      PipeBarrier<PIPE_ALL>();
      if (fp32Tail != nullptr) {
        GlobalTensor<float> tail;
        tail.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fp32Tail) + hHalfOff, HALF_MAT);
        DataCopy(tail, fBuf, HALF_MAT);
        PipeBarrier<PIPE_ALL>();
      }
      Cast(bBuf, fBuf, RoundMode::CAST_RINT, HALF_MAT);
      PipeBarrier<PIPE_ALL>();
      const uint64_t dstOff =
          (static_cast<uint64_t>(effSeq - 1U) * totalHeads + h) * MAT + static_cast<uint64_t>(half) * HALF_MAT;
      GlobalTensor<bfloat16_t> dstGm;
      dstGm.SetGlobalBuffer(dstBase + dstOff, HALF_MAT);
      DataCopy(dstGm, bBuf, HALF_MAT);
      PipeBarrier<PIPE_ALL>();
    }
    const uint32_t zeroEnd = hasOutSuffix ? (effSeq - 1U) : effSeq;
    if (zeroEnd > 0U) {
      Duplicate(bBuf, static_cast<bfloat16_t>(0), HALF_MAT);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t seg = 0U; seg < zeroEnd; ++seg) {
        const uint64_t dstOff = (static_cast<uint64_t>(seg) * totalHeads + h) * MAT + static_cast<uint64_t>(half) * HALF_MAT;
        GlobalTensor<bfloat16_t> dstGm;
        dstGm.SetGlobalBuffer(dstBase + dstOff, HALF_MAT);
        DataCopy(dstGm, bBuf, HALF_MAT);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }
}

// Helper: UB-direct remote MTE write of one 32 KiB half-head (with non-MTE fallback via commSend).
__aicore__ inline void CpSendHalfFromUb950(
    __gm__ float *remoteDst, __gm__ float *localMirror,
    AscendC::LocalTensor<float> ubSrc, int32_t dstPeer) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  namespace cann_dev = hyper_multicore::shmem::cann::device;
  constexpr uint32_t HALF_MAT = 64U * 128U;
  constexpr uint32_t HALF_BYTES = HALF_MAT * sizeof(float);  // 32 KiB
  uint64_t ubAddr = 0ULL;
  uint64_t ubBytes = 0ULL;
  if (cann_dev::query_mte_resources(dstPeer, ubAddr, ubBytes)) {
    __gm__ uint8_t *rDst = reinterpret_cast<__gm__ uint8_t *>(cann_dev::remote_ptr(remoteDst, dstPeer));
    __ubuf__ uint8_t *uPtr = reinterpret_cast<__ubuf__ uint8_t *>(ubSrc.GetPhyAddr());
    cann_dev::copy_ub_to_gm(rDst, uPtr, HALF_BYTES);
  } else {
    GlobalTensor<float> lGm;
    lGm.SetGlobalBuffer(localMirror, HALF_MAT);
    DataCopy(lGm, ubSrc, HALF_MAT);
    PipeBarrier<PIPE_ALL>();
    tp::put(remoteDst, localMirror, HALF_BYTES, dstPeer);
  }
}

// 3b. Fused 64-AIV Half-Head Unpack + Round-0 Put/Wait (AND Source-Only Multi-Round Broadcast / CP=2 Direct Shift).
// Eliminates separate UnpackSummary GM round-trip & barrier, doubles AIV utilization (32 -> 64 AIVs),
// and lets source-only rank (rank 0 fwd / rank cpSize-1 bwd) broadcast all rounds from UB and jump straight to A2/A5.
__aicore__ __attribute__((noinline)) void RunKda950CpUnpackAndPut0Aiv(
    GM_ADDR hmAddr, GM_ADDR commSend, GM_ADDR commRecv, GM_ADDR outStateAddr,
    const Kda950CpShmemTiling &t, bool isBwd, bool hasActive, bool zeroTrans,
    bool hasInPrefix, bool hasOutSuffix,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t HALF_R = 64U;
  constexpr uint64_t MAT = static_cast<uint64_t>(D) * D;
  constexpr uint32_t HALF_MAT = HALF_R * D;  // 8192 floats = 32 KiB
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, isBwd, t.gen);
  const int32_t gen = static_cast<int32_t>(t.gen);
  const uint32_t numWork = 2U * t.headCount;

  __gm__ float *hmBase = reinterpret_cast<__gm__ float *>(hmAddr);
  __gm__ float *sendM0 = reinterpret_cast<__gm__ float *>(commSend + cl.sendM0Off);
  __gm__ float *sendB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);
  __gm__ float *recvShiftB = reinterpret_cast<__gm__ float *>(commRecv + bankOff + cl.bankShiftBOff);

  const DataCopyParams stridedRead{
      static_cast<uint16_t>(HALF_R),
      static_cast<uint16_t>((D * sizeof(float)) / 32U),
      static_cast<uint16_t>((D * sizeof(float)) / 32U),
      0U};

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uB = 0U;
  const uint32_t uM = uB + HALF_MAT * sizeof(float);
  const uint32_t uBf = uM + HALF_MAT * sizeof(float);
  pipe.InitBuffer(buf, uBf + HALF_MAT * sizeof(bfloat16_t));
  auto tileB = buf.GetWithOffset<float>(HALF_MAT, uB);
  auto tileM = buf.GetWithOffset<float>(HALF_MAT, uM);
  auto bfBuf = buf.GetWithOffset<bfloat16_t>(HALF_MAT, uBf);

  // Special fastpath: CP == 2 (numRounds == 0) -> single-stage Unpack + Direct Shift!
  if (t.numRounds == 0U) {
    const bool canSendShift = isBwd ? (t.cpRank > 0U) : (t.cpRank + 1U < t.cpSize);
    const bool canRecvShift = isBwd ? (t.cpRank + 1U < t.cpSize) : (t.cpRank > 0U);
    const int32_t peerSend = static_cast<int32_t>(isBwd ? (t.cpRank - 1U) : (t.cpRank + 1U));
    const int32_t peerRecv = static_cast<int32_t>(isBwd ? (t.cpRank + 1U) : (t.cpRank - 1U));
    if (canSendShift) {
      for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
        const uint32_t h = t.headOffset + (wi >> 1U);
        const uint32_t half = wi & 1U;
        const uint32_t r0 = half * HALF_R;
        const uint32_t sigIdx = 2U * h + half;
        const uint64_t hHalfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(half) * HALF_MAT;
        if (hasActive && hmBase != nullptr) {
          GlobalTensor<float> hmBGm;
          hmBGm.SetGlobalBuffer(
              hmBase + static_cast<uint64_t>(h) * D * (2U * D) + static_cast<uint64_t>(r0) * (2U * D),
              static_cast<uint64_t>(HALF_R) * (2U * D));
          DataCopy(tileB, hmBGm, stridedRead);
        } else {
          Duplicate(tileB, 0.0f, HALF_MAT);
        }
        PipeBarrier<PIPE_ALL>();
        if (gen >= 3) {
          tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, sigIdx)),
                          tp::CompareOp::GreaterEqual, gen - 2);
        }
        CpSendHalfFromUb950(recvShiftB + hHalfOff, sendB + hHalfOff, tileB, peerSend);
        PipeBarrier<PIPE_ALL>();
        tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, sigIdx)), gen, peerSend);
      }
    }
    if (canRecvShift) {
      for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
        const uint32_t h = t.headOffset + (wi >> 1U);
        const uint32_t half = wi & 1U;
        const uint32_t sigIdx = 2U * h + half;
        tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, sigIdx)),
                        tp::CompareOp::GreaterEqual, gen);
        CpMaterializeHalfState950(outStateAddr, recvShiftB, tileB, bfBuf, h, half,
                                  t.totalHeads, t.seqNum, isBwd, hasInPrefix, hasOutSuffix);
        tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, sigIdx)), gen, peerRecv);
      }
    }
    pipe.Destroy();
    return;
  }

  // CP >= 4 (numRounds >= 1)
  const bool isSourceOnly = (!isBwd && t.cpRank == 0U) || (isBwd && (t.cpRank + 1U == t.cpSize));
  const bool isSinkOnly = (!isBwd && (t.cpRank + 1U == t.cpSize)) || (isBwd && t.cpRank == 0U);
  if (isSinkOnly) {
    pipe.Destroy();
    return;
  }

  // Pass 1: Unpack into UB -> write local sendB/sendM0 (if needed) -> direct UB->remote_GM put
  const bool canSend0 = isBwd ? (t.cpRank > 1U) : (t.cpRank + 2U < t.cpSize);
  const bool canRecv0 = isBwd ? (t.cpRank > 0U && t.cpRank + 1U < t.cpSize)
                              : (t.cpRank >= 1U && t.cpRank + 1U < t.cpSize);
  const int32_t dstPeer0 = static_cast<int32_t>(isBwd ? (t.cpRank - 1U) : (t.cpRank + 1U));
  const bool needM0 = (t.numRounds > 1U);

  for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
    const uint32_t h = t.headOffset + (wi >> 1U);
    const uint32_t half = wi & 1U;
    const uint32_t r0 = half * HALF_R;
    const uint32_t sigIdx = 2U * h + half;
    const uint64_t hHalfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(half) * HALF_MAT;
    const uint64_t hmHeadOff = static_cast<uint64_t>(h) * D * (2U * D);

    if (hasActive && hmBase != nullptr) {
      GlobalTensor<float> hmBGm;
      hmBGm.SetGlobalBuffer(hmBase + hmHeadOff + static_cast<uint64_t>(r0) * (2U * D),
                            static_cast<uint64_t>(HALF_R) * (2U * D));
      DataCopy(tileB, hmBGm, stridedRead);
    } else {
      Duplicate(tileB, 0.0f, HALF_MAT);
    }
    if (hasActive && !zeroTrans && hmBase != nullptr) {
      GlobalTensor<float> hmMGm;
      hmMGm.SetGlobalBuffer(hmBase + hmHeadOff + static_cast<uint64_t>(r0) * (2U * D) + D,
                            static_cast<uint64_t>(HALF_R) * (2U * D));
      DataCopy(tileM, hmMGm, stridedRead);
    } else {
      Duplicate(tileM, 0.0f, HALF_MAT);
    }
    PipeBarrier<PIPE_ALL>();

    if (isSourceOnly) {
      // Source-only rank never receives: broadcast directly from UB to all rounds + final shift!
      for (uint32_t r = 0U; r < t.numRounds; ++r) {
        const uint32_t dist = 1U << r;
        const bool canSendR = isBwd ? (t.cpRank > dist) : (t.cpRank + dist + 1U < t.cpSize);
        if (!canSendR) {
          continue;
        }
        const int32_t dstPeerR = static_cast<int32_t>(isBwd ? (t.cpRank - dist) : (t.cpRank + dist));
        const uint64_t rOff = bankOff + cl.bankRoundsOff + static_cast<uint64_t>(r) * 2ULL * cl.matBytes;
        __gm__ float *recvMR = reinterpret_cast<__gm__ float *>(commRecv + rOff);
        __gm__ float *recvBR = reinterpret_cast<__gm__ float *>(commRecv + rOff + cl.matBytes);
        if (gen >= 3) {
          tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, r, sigIdx)),
                          tp::CompareOp::GreaterEqual, gen - 2);
        }
        if (r + 1U < t.numRounds) {
          CpSendHalfFromUb950(recvMR + hHalfOff, sendM0 + hHalfOff, tileM, dstPeerR);
        }
        CpSendHalfFromUb950(recvBR + hHalfOff, sendB + hHalfOff, tileB, dstPeerR);
        PipeBarrier<PIPE_ALL>();
        tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, r, sigIdx)), gen, dstPeerR);
      }
      // FinalShift from source-only rank -> immediate neighbor (rank 1 fwd / cpSize-2 bwd)
      const int32_t peerShift = static_cast<int32_t>(isBwd ? (t.cpRank - 1U) : (t.cpRank + 1U));
      if (gen >= 3) {
        tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, sigIdx)),
                        tp::CompareOp::GreaterEqual, gen - 2);
      }
      CpSendHalfFromUb950(recvShiftB + hHalfOff, sendB + hHalfOff, tileB, peerShift);
      PipeBarrier<PIPE_ALL>();
      tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, sigIdx)), gen, peerShift);
    } else {
      // Persist local sendB & sendM0 for round 0 Cube GEMM + Accum
      GlobalTensor<float> sbGm, smGm;
      sbGm.SetGlobalBuffer(sendB + hHalfOff, HALF_MAT);
      smGm.SetGlobalBuffer(sendM0 + hHalfOff, HALF_MAT);
      DataCopy(sbGm, tileB, HALF_MAT);
      DataCopy(smGm, tileM, HALF_MAT);
      if (canSend0) {
        const uint64_t r0Off = bankOff + cl.bankRoundsOff;
        __gm__ float *recvM0 = reinterpret_cast<__gm__ float *>(commRecv + r0Off);
        __gm__ float *recvB0 = reinterpret_cast<__gm__ float *>(commRecv + r0Off + cl.matBytes);
        if (gen >= 3) {
          tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, 0U, sigIdx)),
                          tp::CompareOp::GreaterEqual, gen - 2);
        }
        if (needM0) {
          CpSendHalfFromUb950(recvM0 + hHalfOff, sendM0 + hHalfOff, tileM, dstPeer0);
        }
        CpSendHalfFromUb950(recvB0 + hHalfOff, sendB + hHalfOff, tileB, dstPeer0);
        PipeBarrier<PIPE_ALL>();
        tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, 0U, sigIdx)), gen, dstPeer0);
      } else {
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

  // Pass 2: Wait for incoming Round 0 data
  if (!isSourceOnly && canRecv0) {
    for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
      const uint32_t h = t.headOffset + (wi >> 1U);
      const uint32_t half = wi & 1U;
      const uint32_t sigIdx = 2U * h + half;
      tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, 0U, sigIdx)),
                      tp::CompareOp::GreaterEqual, gen);
    }
  }
  pipe.Destroy();
}

// 5b. Fused 64-AIV Half-Head ScanAccum(r) + PutWait(r+1) [or FinalShift when r+1 == numRounds].
// Eliminates intermediate GM barriers & B re-reads across doubling rounds and fuses FinalShift into the last round.
__aicore__ __attribute__((noinline)) void RunKda950CpScanAccumAndNextPutAiv(
    GM_ADDR commSend, GM_ADDR commRecv, GM_ADDR cpScanTmpB, GM_ADDR outStateAddr,
    const Kda950CpShmemTiling &t, bool isBwd, bool hasInPrefix, bool hasOutSuffix,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t HALF_R = 64U;
  constexpr uint64_t MAT = static_cast<uint64_t>(D) * D;
  constexpr uint32_t HALF_MAT = HALF_R * D;  // 8192 floats = 32 KiB
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, isBwd, t.gen);
  const int32_t gen = static_cast<int32_t>(t.gen);
  const uint32_t numWork = 2U * t.headCount;

  const uint32_t r = t.roundIdx;
  const uint32_t distR = 1U << r;
  const bool canRecvR = isBwd
      ? (t.cpRank > 0U && t.cpRank + distR < t.cpSize)
      : (t.cpRank >= distR && t.cpRank + 1U < t.cpSize);
  const int32_t srcPeerR = static_cast<int32_t>(isBwd ? (t.cpRank + distR) : (t.cpRank - distR));

  const bool isLastRound = (r + 1U >= t.numRounds);
  const uint32_t nextR = r + 1U;
  const uint32_t distNext = isLastRound ? 1U : (1U << nextR);
  const bool canSendNext = isLastRound
      ? (isBwd ? (t.cpRank > 0U) : (t.cpRank + 1U < t.cpSize))
      : (isBwd ? (t.cpRank > distNext) : (t.cpRank + distNext + 1U < t.cpSize));
  const bool canRecvNext = isLastRound
      ? (isBwd ? (t.cpRank + 1U < t.cpSize) : (t.cpRank > 0U))
      : (isBwd ? (t.cpRank > 0U && t.cpRank + distNext < t.cpSize)
               : (t.cpRank >= distNext && t.cpRank + 1U < t.cpSize));
  const int32_t dstPeerNext = static_cast<int32_t>(isBwd ? (t.cpRank - distNext) : (t.cpRank + distNext));
  const int32_t peerRecvShift = static_cast<int32_t>(isBwd ? (t.cpRank + 1U) : (t.cpRank - 1U));
  const bool needMNext = (!isLastRound) && (nextR + 1U < t.numRounds);

  __gm__ float *sendB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);
  __gm__ float *tmpB = reinterpret_cast<__gm__ float *>(cpScanTmpB);
  __gm__ float *recvShiftB = reinterpret_cast<__gm__ float *>(commRecv + bankOff + cl.bankShiftBOff);
  const uint32_t nextMParity = isLastRound ? 0U : CpRankMParity(t.cpSize, t.cpRank, nextR, isBwd);
  __gm__ float *nextMBase = reinterpret_cast<__gm__ float *>(
      commSend + ((nextMParity == 0U) ? cl.sendM0Off : cl.sendM1Off));

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uCur = 0U;
  const uint32_t uTmp = uCur + HALF_MAT * sizeof(float);
  const uint32_t uBf = uTmp + HALF_MAT * sizeof(float);
  pipe.InitBuffer(buf, uBf + HALF_MAT * sizeof(bfloat16_t));
  auto curB = buf.GetWithOffset<float>(HALF_MAT, uCur);
  auto tmpUb = buf.GetWithOffset<float>(HALF_MAT, uTmp);
  auto bfBuf = buf.GetWithOffset<bfloat16_t>(HALF_MAT, uBf);

  // Pass 1: Accumulate round r (if canRecvR) + immediately send round r+1 (or FinalShift) directly from UB!
  if (canRecvR || canSendNext) {
    for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
      const uint32_t h = t.headOffset + (wi >> 1U);
      const uint32_t half = wi & 1U;
      const uint32_t sigIdx = 2U * h + half;
      const uint64_t hHalfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(half) * HALF_MAT;

      if (canRecvR) {
        GlobalTensor<float> sGm, tGm;
        sGm.SetGlobalBuffer(sendB + hHalfOff, HALF_MAT);
        tGm.SetGlobalBuffer(tmpB + hHalfOff, HALF_MAT);
        DataCopy(curB, sGm, HALF_MAT);
        DataCopy(tmpUb, tGm, HALF_MAT);
        PipeBarrier<PIPE_ALL>();
        Add(curB, curB, tmpUb, HALF_MAT);
        PipeBarrier<PIPE_ALL>();
        if (!isLastRound) {
          DataCopy(sGm, curB, HALF_MAT);
        }
        // Release round r recv buffer back to srcPeerR immediately (Cube GEMM already finished)
        tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, r, sigIdx)), gen, srcPeerR);
      } else {
        GlobalTensor<float> sGm;
        sGm.SetGlobalBuffer(sendB + hHalfOff, HALF_MAT);
        DataCopy(curB, sGm, HALF_MAT);
        PipeBarrier<PIPE_ALL>();
      }

      if (canSendNext) {
        if (!isLastRound) {
          const uint64_t nextOff = bankOff + cl.bankRoundsOff + static_cast<uint64_t>(nextR) * 2ULL * cl.matBytes;
          __gm__ float *recvMNext = reinterpret_cast<__gm__ float *>(commRecv + nextOff);
          __gm__ float *recvBNext = reinterpret_cast<__gm__ float *>(commRecv + nextOff + cl.matBytes);
          if (needMNext) {
            GlobalTensor<float> mGm;
            mGm.SetGlobalBuffer(nextMBase + hHalfOff, HALF_MAT);
            DataCopy(tmpUb, mGm, HALF_MAT);
            PipeBarrier<PIPE_ALL>();
          }
          if (gen >= 3) {
            tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, nextR, sigIdx)),
                            tp::CompareOp::GreaterEqual, gen - 2);
          }
          if (needMNext) {
            CpSendHalfFromUb950(recvMNext + hHalfOff, nextMBase + hHalfOff, tmpUb, dstPeerNext);
          }
          CpSendHalfFromUb950(recvBNext + hHalfOff, sendB + hHalfOff, curB, dstPeerNext);
          PipeBarrier<PIPE_ALL>();
          tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, nextR, sigIdx)),
                         gen, dstPeerNext);
        } else {
          if (gen >= 3) {
            tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, sigIdx)),
                            tp::CompareOp::GreaterEqual, gen - 2);
          }
          CpSendHalfFromUb950(recvShiftB + hHalfOff, sendB + hHalfOff, curB, dstPeerNext);
          PipeBarrier<PIPE_ALL>();
          tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, sigIdx)), gen, dstPeerNext);
        }
      } else if (canRecvR && !isLastRound) {
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

  // Pass 2: Wait for incoming round r+1 data (or FinalShift data -> materialize outState + send ShiftAck)
  if (canRecvNext) {
    for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
      const uint32_t h = t.headOffset + (wi >> 1U);
      const uint32_t half = wi & 1U;
      const uint32_t sigIdx = 2U * h + half;
      if (!isLastRound) {
        tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, nextR, sigIdx)),
                        tp::CompareOp::GreaterEqual, gen);
      } else {
        tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, sigIdx)),
                        tp::CompareOp::GreaterEqual, gen);
        CpMaterializeHalfState950(outStateAddr, recvShiftB, curB, bfBuf, h, half,
                                  t.totalHeads, t.seqNum, isBwd, hasInPrefix, hasOutSuffix);
        tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, sigIdx)), gen, peerRecvShift);
      }
    }
  }
  pipe.Destroy();
}

// 4b. Hardware Dual-QP UDMA Bulk Doubling Scan Put/Wait (SINGLE-AIV exclusive QP owner -> zero QP race,
// zero MTE3 HCCS contention, full 200+ GB/s hardware UDMA line rate, 1 signal per round).
// Supports:
//   - Source-only parallel multi-peer broadcast (rank 0 fwd / cpSize-1 bwd) across ALL rounds + FinalShift!
//   - Per-round Dual-QP bulk PUT (QP0 = M [2 MiB], QP1 = B [2 MiB]; or 50/50 split B across QP0+QP1).
//   - Automatic fallback to MTE / tp::put when UDMA dual-QP is unavailable (e.g. MTE-only or cross-node RoCE).
__aicore__ inline bool CpCanUseDualQpUdma950(int32_t dstPeer) {
  return (hyper_multicore::shmem::cann::device::udma_qp_count() >= 2U) &&
         (dstPeer != hyper_multicore::shmem::cann::device::my_pe());
}

__aicore__ inline bool CpUdmaPostDual950(
    __gm__ uint8_t *dst1, __gm__ uint8_t *src1, uint32_t bytes1,
    __gm__ uint8_t *dst2, __gm__ uint8_t *src2, uint32_t bytes2,
    int32_t dstPeer, __ubuf__ uint8_t *scratch0, __ubuf__ uint8_t *scratch1) {
  if (bytes1 > 0U && bytes2 > 0U) {
    aclshmemx_udma_qp_put_nbi<uint8_t>(dst1, src1, scratch0, bytes1, dstPeer, 0U, 0U);
    aclshmemx_udma_qp_put_nbi<uint8_t>(dst2, src2, scratch1, bytes2, dstPeer, 1U, 0U);
    return true;
  }
  if (bytes1 > 0U) {
    const uint32_t half1 = (bytes1 >> 1U) & ~511U;
    if (half1 > 0U && bytes1 > half1) {
      aclshmemx_udma_qp_put_nbi<uint8_t>(dst1, src1, scratch0, half1, dstPeer, 0U, 0U);
      aclshmemx_udma_qp_put_nbi<uint8_t>(dst1 + half1, src1 + half1, scratch1, bytes1 - half1, dstPeer, 1U, 0U);
      return true;
    }
    aclshmemx_udma_qp_put_nbi<uint8_t>(dst1, src1, scratch0, bytes1, dstPeer, 0U, 0U);
    return false;
  }
  return false;
}

__aicore__ __attribute__((noinline)) void RunKda950CpUdmaScanPutWaitAiv(
    GM_ADDR commSend, GM_ADDR commRecv,
    const Kda950CpShmemTiling &t, bool isBwd, bool isFinalShift,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorker != 0U || logicalWorkers == 0U || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint64_t MAT = static_cast<uint64_t>(D) * D;
  const uint32_t groupBytes = static_cast<uint32_t>(static_cast<uint64_t>(t.headCount) * MAT * sizeof(float));
  const uint64_t headByteOff = static_cast<uint64_t>(t.headOffset) * MAT * sizeof(float);
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, isBwd, t.gen);
  const int32_t gen = static_cast<int32_t>(t.gen);
  __gm__ uint8_t *sendB = reinterpret_cast<__gm__ uint8_t *>(commSend + cl.sendBOff + headByteOff);
  __gm__ uint8_t *recvShiftB = reinterpret_cast<__gm__ uint8_t *>(commRecv + bankOff + cl.bankShiftBOff + headByteOff);

  constexpr uint32_t SLOT_SZ = ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE;
  constexpr uint32_t MAX_SLOTS = (KDA950_CP_MAX_SCAN_ROUNDS + 1U) * 2U;  // 16 * 128B = 2048B
  TPipe pipe;
  TBuf<TPosition::VECOUT> staging;
  pipe.InitBuffer(staging, MAX_SLOTS * SLOT_SZ);
  __ubuf__ uint8_t *scratchBase = reinterpret_cast<__ubuf__ uint8_t *>(staging.Get<uint8_t>().GetPhyAddr());

  // Source-only parallel multi-peer broadcast (CP >= 4, non-FinalShift round 0):
  // Posts all scan rounds to distinct peers in parallel, quiets peer 0 first to chain FinalShift immediately!
  const bool isSourceOnly = (!isBwd && t.cpRank == 0U) || (isBwd && (t.cpRank + 1U == t.cpSize));
  if (!isFinalShift && t.numRounds > 0U && t.roundIdx == 0U && isSourceOnly) {
    __gm__ uint8_t *sendM0 = reinterpret_cast<__gm__ uint8_t *>(commSend + cl.sendM0Off + headByteOff);
    int32_t peers[KDA950_CP_MAX_SCAN_ROUNDS];
    bool usedUdma[KDA950_CP_MAX_SCAN_ROUNDS];
    bool usedQp1[KDA950_CP_MAX_SCAN_ROUNDS];
    uint32_t postedCount = 0U;

    for (uint32_t r = 0U; r < t.numRounds; ++r) {
      const uint32_t dist = 1U << r;
      const bool canSendR = isBwd ? (t.cpRank > dist) : (t.cpRank + dist + 1U < t.cpSize);
      if (!canSendR) {
        peers[r] = -1;
        usedUdma[r] = false;
        usedQp1[r] = false;
        continue;
      }
      const int32_t dstPeer = static_cast<int32_t>(isBwd ? (t.cpRank - dist) : (t.cpRank + dist));
      peers[r] = dstPeer;
      if (gen >= 3) {
        tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, r, 0U)),
                        tp::CompareOp::GreaterEqual, gen - 2);
      }
      const uint64_t rOff = bankOff + cl.bankRoundsOff + static_cast<uint64_t>(r) * 2ULL * cl.matBytes;
      __gm__ uint8_t *recvMR = reinterpret_cast<__gm__ uint8_t *>(commRecv + rOff + headByteOff);
      __gm__ uint8_t *recvBR = reinterpret_cast<__gm__ uint8_t *>(commRecv + rOff + cl.matBytes + headByteOff);
      const bool needMR = (r + 1U) < t.numRounds;
      if (CpCanUseDualQpUdma950(dstPeer)) {
        __ubuf__ uint8_t *s0 = scratchBase + (2U * r + 0U) * SLOT_SZ;
        __ubuf__ uint8_t *s1 = scratchBase + (2U * r + 1U) * SLOT_SZ;
        usedUdma[r] = true;
        usedQp1[r] = needMR
            ? CpUdmaPostDual950(recvMR, sendM0, groupBytes, recvBR, sendB, groupBytes, dstPeer, s0, s1)
            : CpUdmaPostDual950(recvBR, sendB, groupBytes, nullptr, nullptr, 0U, dstPeer, s0, s1);
      } else {
        usedUdma[r] = false;
        usedQp1[r] = false;
        if (needMR) {
          CpPutTwoSignals950(recvMR, sendM0, groupBytes, recvBR, sendB, groupBytes,
                             CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, r, 0U)), gen, dstPeer);
        } else {
          CpPutSignal950(recvBR, sendB, groupBytes,
                         CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, r, 0U)), gen, dstPeer);
        }
      }
      ++postedCount;
    }

    // Quiet round 0 first (peerShift == peers[0]) so FinalShift to peerShift can overlap with rounds 1..k!
    const int32_t peerShift = static_cast<int32_t>(isBwd ? (t.cpRank - 1U) : (t.cpRank + 1U));
    if (peers[0] >= 0 && usedUdma[0]) {
      aclshmemx_udma_qp_quiet(peers[0], 0U);
      if (usedQp1[0]) aclshmemx_udma_qp_quiet(peers[0], 1U);
      tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, 0U, 0U)), gen, peers[0]);
    }
    if (gen >= 3) {
      tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, 0U)),
                      tp::CompareOp::GreaterEqual, gen - 2);
    }
    bool shiftUdma = false;
    bool shiftQp1 = false;
    if (CpCanUseDualQpUdma950(peerShift)) {
      shiftUdma = true;
      __ubuf__ uint8_t *s0 = scratchBase + (2U * KDA950_CP_MAX_SCAN_ROUNDS + 0U) * SLOT_SZ;
      __ubuf__ uint8_t *s1 = scratchBase + (2U * KDA950_CP_MAX_SCAN_ROUNDS + 1U) * SLOT_SZ;
      shiftQp1 = CpUdmaPostDual950(recvShiftB, sendB, groupBytes, nullptr, nullptr, 0U, peerShift, s0, s1);
    } else {
      CpPutSignal950(recvShiftB, sendB, groupBytes,
                     CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, 0U)), gen, peerShift);
    }

    for (uint32_t r = 1U; r < t.numRounds; ++r) {
      if (peers[r] >= 0 && usedUdma[r]) {
        aclshmemx_udma_qp_quiet(peers[r], 0U);
        if (usedQp1[r]) aclshmemx_udma_qp_quiet(peers[r], 1U);
        tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, r, 0U)), gen, peers[r]);
      }
    }
    if (shiftUdma) {
      aclshmemx_udma_qp_quiet(peerShift, 0U);
      if (shiftQp1) aclshmemx_udma_qp_quiet(peerShift, 1U);
      tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, 0U)), gen, peerShift);
    }
    (void)postedCount;
    pipe.Destroy();
    return;
  }

  if (!isFinalShift) {
    const uint32_t dist = 1U << t.roundIdx;
    const bool canSend = isBwd ? (t.cpRank > dist) : (t.cpRank + dist + 1U < t.cpSize);
    const bool canRecv = isBwd ? (t.cpRank > 0U && t.cpRank + dist < t.cpSize)
                               : (t.cpRank >= dist && t.cpRank + 1U < t.cpSize);
    const bool needM = (t.roundIdx + 1U) < t.numRounds;
    const uint64_t rOff = bankOff + cl.bankRoundsOff + static_cast<uint64_t>(t.roundIdx) * 2ULL * cl.matBytes;
    const uint32_t mParity = CpRankMParity(t.cpSize, t.cpRank, t.roundIdx, isBwd);
    __gm__ uint8_t *curM = reinterpret_cast<__gm__ uint8_t *>(
        commSend + ((mParity == 0U) ? cl.sendM0Off : cl.sendM1Off) + headByteOff);
    __gm__ uint8_t *recvM = reinterpret_cast<__gm__ uint8_t *>(commRecv + rOff + headByteOff);
    __gm__ uint8_t *recvB = reinterpret_cast<__gm__ uint8_t *>(commRecv + rOff + cl.matBytes + headByteOff);

    if (canSend) {
      const int32_t dstPeer = static_cast<int32_t>(isBwd ? (t.cpRank - dist) : (t.cpRank + dist));
      if (gen >= 3) {
        tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, t.roundIdx, 0U)),
                        tp::CompareOp::GreaterEqual, gen - 2);
      }
      if (CpCanUseDualQpUdma950(dstPeer)) {
        const bool q1 = needM
            ? CpUdmaPostDual950(recvM, curM, groupBytes, recvB, sendB, groupBytes, dstPeer,
                                scratchBase, scratchBase + SLOT_SZ)
            : CpUdmaPostDual950(recvB, sendB, groupBytes, nullptr, nullptr, 0U, dstPeer,
                                scratchBase, scratchBase + SLOT_SZ);
        aclshmemx_udma_qp_quiet(dstPeer, 0U);
        if (q1) aclshmemx_udma_qp_quiet(dstPeer, 1U);
        tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, t.roundIdx, 0U)), gen, dstPeer);
      } else if (needM) {
        CpPutTwoSignals950(recvM, curM, groupBytes, recvB, sendB, groupBytes,
                           CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, t.roundIdx, 0U)), gen, dstPeer);
      } else {
        CpPutSignal950(recvB, sendB, groupBytes,
                       CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, t.roundIdx, 0U)), gen, dstPeer);
      }
    }
    if (canRecv) {
      tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, t.roundIdx, 0U)),
                      tp::CompareOp::GreaterEqual, gen);
    }
    pipe.Destroy();
    return;
  }

  // FinalShift Put+Wait (single AIV 0)
  const bool canSendShift = isBwd ? (t.cpRank > 0U) : (t.cpRank + 1U < t.cpSize);
  const bool canRecvShift = isBwd ? (t.cpRank + 1U < t.cpSize) : (t.cpRank > 0U);
  const int32_t peerSend = static_cast<int32_t>(isBwd ? (t.cpRank - 1U) : (t.cpRank + 1U));
  if (canSendShift) {
    if (gen >= 3) {
      tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, 0U)),
                      tp::CompareOp::GreaterEqual, gen - 2);
    }
    if (CpCanUseDualQpUdma950(peerSend)) {
      const bool q1 = CpUdmaPostDual950(recvShiftB, sendB, groupBytes, nullptr, nullptr, 0U, peerSend,
                                        scratchBase, scratchBase + SLOT_SZ);
      aclshmemx_udma_qp_quiet(peerSend, 0U);
      if (q1) aclshmemx_udma_qp_quiet(peerSend, 1U);
      tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, 0U)), gen, peerSend);
    } else {
      CpPutSignal950(recvShiftB, sendB, groupBytes,
                     CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, 0U)), gen, peerSend);
    }
  }
  if (canRecvShift) {
    tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, 0U)),
                    tp::CompareOp::GreaterEqual, gen);
  }
  pipe.Destroy();
}

// 4c. 64-AIV Half-Head FinalShift Materialization (recvShiftB -> outState FP32 h0 or BF16 dht).
__aicore__ __attribute__((noinline)) void RunKda950CpShiftMaterializeAiv(
    GM_ADDR commRecv, GM_ADDR outStateAddr, GM_ADDR fp32Tail,
    const Kda950CpShmemTiling &t, bool isBwd, bool hasInPrefix, bool hasOutSuffix,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }
  const bool canRecvShift = isBwd ? (t.cpRank + 1U < t.cpSize) : (t.cpRank > 0U);
  if (!canRecvShift || outStateAddr == nullptr) {
    return;
  }
  constexpr uint32_t HALF_MAT = 64U * 128U;
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, isBwd, t.gen);
  __gm__ float *recvShiftB = reinterpret_cast<__gm__ float *>(commRecv + bankOff + cl.bankShiftBOff);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, HALF_MAT * sizeof(float) + HALF_MAT * sizeof(bfloat16_t));
  auto fBuf = buf.GetWithOffset<float>(HALF_MAT, 0U);
  auto bBuf = buf.GetWithOffset<bfloat16_t>(HALF_MAT, HALF_MAT * sizeof(float));

  const uint32_t numWork = 2U * t.headCount;
  for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
    const uint32_t h = t.headOffset + (wi >> 1U);
    const uint32_t half = wi & 1U;
    CpMaterializeHalfState950(outStateAddr, recvShiftB, fBuf, bBuf, h, half,
                              t.totalHeads, t.seqNum, isBwd, hasInPrefix, hasOutSuffix, fp32Tail);
  }
  pipe.Destroy();
}

// 4d. Single-AIV ShiftAck release after all 64 AIVs finish RunKda950CpShiftMaterializeAiv.
__aicore__ __attribute__((noinline)) void RunKda950CpShiftAckAiv(
    GM_ADDR commRecv, const Kda950CpShmemTiling &t, bool isBwd, uint32_t logicalWorker) {
  if (logicalWorker != 0U || t.cpSize <= 1U) {
    return;
  }
  const bool canRecvShift = isBwd ? (t.cpRank + 1U < t.cpSize) : (t.cpRank > 0U);
  if (!canRecvShift) {
    return;
  }
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const int32_t peerRecv = static_cast<int32_t>(isBwd ? (t.cpRank + 1U) : (t.cpRank - 1U));
  hyper_multicore::shmem::data_plane::signal_set(
      CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, 0U)),
      static_cast<int32_t>(t.gen), peerRecv);
}

// 4e. 64-AIV Varlen Masking of commSend[0..2*matBytes] ([H, 128, 256] FP32) for CP <= 8 Direct-AG:
//   - !hasActive: zeros full B+M (cols 0..255)
//   - hasActive && zeroTrans: zeros only M half (cols 128..255), leaving B untouched
__aicore__ __attribute__((noinline)) void RunKda950CpDirectMaskHmAiv(
    GM_ADDR commSend, const Kda950CpShmemTiling &t, bool hasActive, bool zeroTrans,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.totalHeads == 0U) {
    return;
  }
  if (hasActive && !zeroTrans) {
    return;
  }
  constexpr uint32_t D = 128U;
  constexpr uint32_t HALF_R = 64U;
  constexpr uint32_t HALF_MAT = HALF_R * D;  // 8192 floats = 32 KiB
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  __gm__ float *sendHm = reinterpret_cast<__gm__ float *>(commSend + cl.sendM0Off);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, HALF_MAT * sizeof(float));
  auto zBuf = buf.Get<float>();
  Duplicate(zBuf, 0.0f, HALF_MAT);
  PipeBarrier<PIPE_ALL>();

  const DataCopyParams stridedWriteHalf{
      static_cast<uint16_t>(HALF_R),
      static_cast<uint16_t>((D * sizeof(float)) / 32U),
      0U,
      static_cast<uint16_t>((D * sizeof(float)) / 32U)};

  const uint32_t numWork = 2U * t.totalHeads;
  for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
    const uint32_t h = wi >> 1U;
    const uint32_t half = wi & 1U;
    const uint32_t r0 = half * HALF_R;
    const uint64_t rowBase = (static_cast<uint64_t>(h) * D + r0) * (2U * D);
    if (!hasActive) {
      GlobalTensor<float> bGm;
      bGm.SetGlobalBuffer(sendHm + rowBase, static_cast<uint64_t>(HALF_R) * (2U * D));
      DataCopy(bGm, zBuf, stridedWriteHalf);
    }
    GlobalTensor<float> mGm;
    mGm.SetGlobalBuffer(sendHm + rowBase + D, static_cast<uint64_t>(HALF_R) * (2U * D));
    DataCopy(mGm, zBuf, stridedWriteHalf);
    PipeBarrier<PIPE_ALL>();
  }
  pipe.Destroy();
}

// 4f. 1-Hop Parallel Multi-Peer Dual-QP UDMA Lower-Triangular Exchange (CP <= 8, vec_count == cpSize).
// AIV p (0..cpSize-1) exclusively owns peer p's Dual-QP UDMA (QP0+QP1):
//   - FWD: AIV p > cpRank sends 4 MiB hm to peer p (slot cpRank); AIV p < cpRank waits on peer p concurrently.
//   - BWD: AIV p < cpRank sends 4 MiB dhm to peer p (slot cpRank); AIV p > cpRank waits on peer p concurrently.
__aicore__ __attribute__((noinline)) void RunKda950CpDirectAllGatherAiv(
    GM_ADDR commSend, GM_ADDR commRecv, const Kda950CpShmemTiling &t, bool isBwd,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorkers == 0U || logicalWorker >= t.cpSize || t.cpSize <= 1U ||
      t.cpSize > KDA950_CP_MAX_SCAN_ROUNDS || t.totalHeads == 0U) {
    return;
  }
  const uint32_t p = logicalWorker;
  if (p == t.cpRank) {
    return;
  }
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, isBwd, t.gen);
  const int32_t gen = static_cast<int32_t>(t.gen);
  const uint32_t hmBytes = static_cast<uint32_t>(2ULL * cl.matBytes);
  __gm__ uint8_t *sendHm = reinterpret_cast<__gm__ uint8_t *>(commSend + cl.sendM0Off);
  __gm__ uint8_t *agHmBase = reinterpret_cast<__gm__ uint8_t *>(commRecv + bankOff + cl.bankRoundsOff);

  const bool isSendPeer = isBwd ? (p < t.cpRank) : (p > t.cpRank);
  if (isSendPeer) {
    const int32_t dstPeer = static_cast<int32_t>(p);
    if (gen >= 3) {
      tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, p, 0U)),
                      tp::CompareOp::GreaterEqual, gen - 2);
    }
    __gm__ uint8_t *dstSlot = agHmBase + static_cast<uint64_t>(t.cpRank) * hmBytes;
    if (CpCanUseDualQpUdma950(dstPeer)) {
      constexpr uint32_t SLOT_SZ = ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE;
      TPipe pipe;
      TBuf<TPosition::VECOUT> staging;
      pipe.InitBuffer(staging, 2U * SLOT_SZ);
      __ubuf__ uint8_t *scratch = reinterpret_cast<__ubuf__ uint8_t *>(staging.Get<uint8_t>().GetPhyAddr());
      const bool q1 = CpUdmaPostDual950(dstSlot, sendHm, hmBytes, nullptr, nullptr, 0U,
                                        dstPeer, scratch, scratch + SLOT_SZ);
      aclshmemx_udma_qp_quiet(dstPeer, 0U);
      if (q1) {
        aclshmemx_udma_qp_quiet(dstPeer, 1U);
      }
      pipe.Destroy();
      tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, t.cpRank, 0U)), gen, dstPeer);
    } else {
      CpPutSignal950(dstSlot, sendHm, hmBytes,
                     CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, t.cpRank, 0U)), gen, dstPeer);
    }
  } else {
    tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, p, 0U)),
                    tp::CompareOp::GreaterEqual, gen);
  }
}

// 4g. 1-Hop Multi-Peer Ack release after Kda950CpDirectMergeMix finishes reading agHmBase.
__aicore__ __attribute__((noinline)) void RunKda950CpDirectAllGatherAckAiv(
    GM_ADDR commRecv, const Kda950CpShmemTiling &t, bool isBwd, uint32_t logicalWorker) {
  if (logicalWorker >= t.cpSize || t.cpSize <= 1U || t.cpSize > KDA950_CP_MAX_SCAN_ROUNDS) {
    return;
  }
  const uint32_t p = logicalWorker;
  const bool isRecvPeer = isBwd ? (p > t.cpRank) : (p < t.cpRank);
  if (!isRecvPeer) {
    return;
  }
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  hyper_multicore::shmem::data_plane::signal_set(
      CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, t.cpRank, 0U)),
      static_cast<int32_t>(t.gen), static_cast<int32_t>(p));
}

// 5c. 64-AIV Half-Head ScanAccum for UDMA Scan: immediate single-signal ScanAck(r, 0) + 32 KiB half-head Add.
__aicore__ __attribute__((noinline)) void RunKda950CpUdmaScanAccumAiv(
    GM_ADDR commSend, GM_ADDR commRecv, GM_ADDR cpScanTmpB,
    const Kda950CpShmemTiling &t, bool isBwd,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }
  const uint32_t dist = 1U << t.roundIdx;
  const bool canRecv = isBwd
      ? (t.cpRank > 0U && t.cpRank + dist < t.cpSize)
      : (t.cpRank >= dist && t.cpRank + 1U < t.cpSize);
  if (!canRecv) {
    return;
  }
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  if (logicalWorker == 0U) {
    // Cube GEMM (ScanGemmCube) already finished reading recvM(r)/recvB(r) before this stage started.
    const int32_t srcPeer = static_cast<int32_t>(isBwd ? (t.cpRank + dist) : (t.cpRank - dist));
    hyper_multicore::shmem::data_plane::signal_set(
        CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, t.roundIdx, 0U)),
        static_cast<int32_t>(t.gen), srcPeer);
  }
  constexpr uint32_t D = 128U;
  constexpr uint64_t MAT = static_cast<uint64_t>(D) * D;
  constexpr uint32_t HALF_MAT = 64U * D;  // 8192 floats = 32 KiB
  __gm__ float *sendB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);
  __gm__ float *tmpB = reinterpret_cast<__gm__ float *>(cpScanTmpB);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 2U * HALF_MAT * sizeof(float));
  auto a = buf.GetWithOffset<float>(HALF_MAT, 0U);
  auto b = buf.GetWithOffset<float>(HALF_MAT, HALF_MAT * sizeof(float));

  const uint32_t numWork = 2U * t.headCount;
  for (uint32_t wi = logicalWorker; wi < numWork; wi += logicalWorkers) {
    const uint32_t h = t.headOffset + (wi >> 1U);
    const uint32_t half = wi & 1U;
    const uint64_t hHalfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(half) * HALF_MAT;
    GlobalTensor<float> sGm, tGm;
    sGm.SetGlobalBuffer(sendB + hHalfOff, HALF_MAT);
    tGm.SetGlobalBuffer(tmpB + hHalfOff, HALF_MAT);
    DataCopy(a, sGm, HALF_MAT);
    DataCopy(b, tGm, HALF_MAT);
    PipeBarrier<PIPE_ALL>();
    Add(a, a, b, HALF_MAT);
    PipeBarrier<PIPE_ALL>();
    DataCopy(sGm, a, HALF_MAT);
    PipeBarrier<PIPE_ALL>();
  }
  pipe.Destroy();
}

// 4. Zero-SyncAll SHMEM Doubling Scan Put/Wait (Round r) OR Final 1-Hop Shift (isFinalShift=true).
__aicore__ __attribute__((noinline)) void RunKda950CpScanPutWaitAiv(
    GM_ADDR commSend, GM_ADDR commRecv, GM_ADDR outStateAddr,
    const Kda950CpShmemTiling &t, bool isBwd, bool isFinalShift,
    bool hasInPrefix, bool hasOutSuffix,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint64_t MAT = static_cast<uint64_t>(D) * D;
  constexpr uint32_t MAT_BYTES = static_cast<uint32_t>(MAT * sizeof(float));  // 64 KiB
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, isBwd, t.gen);
  const int32_t gen = static_cast<int32_t>(t.gen);
  __gm__ float *sendB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);

  if (!isFinalShift) {
    const uint32_t dist = 1U << t.roundIdx;
    const bool canSend = isBwd
        ? (t.cpRank > dist)
        : (t.cpRank + dist + 1U < t.cpSize);
    const bool canRecv = isBwd
        ? (t.cpRank > 0U && t.cpRank + dist < t.cpSize)
        : (t.cpRank >= dist && t.cpRank + 1U < t.cpSize);
    const bool needM = (t.roundIdx + 1U) < t.numRounds;
    const uint64_t rOff = bankOff + cl.bankRoundsOff + static_cast<uint64_t>(t.roundIdx) * 2ULL * cl.matBytes;
    const uint32_t mParity = CpRankMParity(t.cpSize, t.cpRank, t.roundIdx, isBwd);
    const uint64_t curMOff = (mParity == 0U) ? cl.sendM0Off : cl.sendM1Off;
    __gm__ float *curM = reinterpret_cast<__gm__ float *>(commSend + curMOff);
    __gm__ float *recvM = reinterpret_cast<__gm__ float *>(commRecv + rOff);
    __gm__ float *recvB = reinterpret_cast<__gm__ float *>(commRecv + rOff + cl.matBytes);

    if (canSend) {
      const int32_t dstPeer = static_cast<int32_t>(isBwd ? (t.cpRank - dist) : (t.cpRank + dist));
      for (uint32_t hi = logicalWorker; hi < t.headCount; hi += logicalWorkers) {
        const uint32_t h = t.headOffset + hi;
        const uint64_t hOff = static_cast<uint64_t>(h) * MAT;
        if (gen >= 3) {
          tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, t.roundIdx, h)),
                          tp::CompareOp::GreaterEqual, gen - 2);
        }
        if (needM) {
          CpPutTwoSignals950(
              recvM + hOff, curM + hOff, MAT_BYTES,
              recvB + hOff, sendB + hOff, MAT_BYTES,
              CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, t.roundIdx, h)),
              gen, dstPeer);
        } else {
          CpPutSignal950(
              recvB + hOff, sendB + hOff, MAT_BYTES,
              CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, t.roundIdx, h)),
              gen, dstPeer);
        }
      }
    }
    if (canRecv) {
      for (uint32_t hi = logicalWorker; hi < t.headCount; hi += logicalWorkers) {
        const uint32_t h = t.headOffset + hi;
        tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigScanData(t.totalHeads, t.roundIdx, h)),
                        tp::CompareOp::GreaterEqual, gen);
      }
    }
    return;
  }

  // Final 1-hop shift: fwd (rank -> rank+1, FP32 initialState[0, h]), bwd (rank -> rank-1, BF16 dht[seqNum-1, h])
  const bool canSendShift = isBwd ? (t.cpRank > 0U) : (t.cpRank + 1U < t.cpSize);
  const bool canRecvShift = isBwd ? (t.cpRank + 1U < t.cpSize) : (t.cpRank > 0U);
  const int32_t peerSend = static_cast<int32_t>(isBwd ? (t.cpRank - 1U) : (t.cpRank + 1U));
  const int32_t peerRecv = static_cast<int32_t>(isBwd ? (t.cpRank + 1U) : (t.cpRank - 1U));
  __gm__ float *recvShiftB = reinterpret_cast<__gm__ float *>(commRecv + bankOff + cl.bankShiftBOff);
  const uint32_t seqNum = (t.seqNum > 0U) ? t.seqNum : 1U;

  if (canSendShift) {
    for (uint32_t hi = logicalWorker; hi < t.headCount; hi += logicalWorkers) {
      const uint32_t h = t.headOffset + hi;
      const uint64_t hOff = static_cast<uint64_t>(h) * MAT;
      if (gen >= 3) {
        tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, h)),
                        tp::CompareOp::GreaterEqual, gen - 2);
      }
      CpPutSignal950(
          recvShiftB + hOff, sendB + hOff, MAT_BYTES,
          CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, h)),
          gen, peerSend);
    }
  }

  if (canRecvShift) {
    for (uint32_t hi = logicalWorker; hi < t.headCount; hi += logicalWorkers) {
      const uint32_t h = t.headOffset + hi;
      const uint64_t hOff = static_cast<uint64_t>(h) * MAT;
      tp::signal_wait(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftData(t.totalHeads, h)),
                      tp::CompareOp::GreaterEqual, gen);

      if (outStateAddr != nullptr) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buf;
        constexpr uint32_t TILE = 4096U;
        pipe.InitBuffer(buf, TILE * sizeof(float) + TILE * sizeof(bfloat16_t));
        auto fBuf = buf.GetWithOffset<float>(TILE, 0U);
        auto bBuf = buf.GetWithOffset<bfloat16_t>(TILE, TILE * sizeof(float));

        if (!isBwd) {
          // Forward: FP32 [seqNum, totalHeads, 128, 128]; seg 0 gets recvShiftB if hasInPrefix else 0; segs 1.. = 0
          __gm__ float *dstBase = reinterpret_cast<__gm__ float *>(outStateAddr);
          for (uint32_t seg = 0U; seg < seqNum; ++seg) {
            const uint64_t dstOff = (static_cast<uint64_t>(seg) * t.totalHeads + h) * MAT;
            const bool copyVal = (seg == 0U) && hasInPrefix;
            if (!copyVal) {
              Duplicate(fBuf, 0.0f, TILE);
              PipeBarrier<PIPE_ALL>();
            }
            for (uint64_t o = 0ULL; o < MAT; o += TILE) {
              if (copyVal) {
                GlobalTensor<float> srcGm;
                srcGm.SetGlobalBuffer(recvShiftB + hOff + o, TILE);
                DataCopy(fBuf, srcGm, TILE);
                PipeBarrier<PIPE_ALL>();
              }
              GlobalTensor<float> dstGm;
              dstGm.SetGlobalBuffer(dstBase + dstOff + o, TILE);
              DataCopy(dstGm, fBuf, TILE);
              PipeBarrier<PIPE_ALL>();
            }
          }
        } else {
          // Backward: BF16 [seqNum, totalHeads, 128, 128]; seg seqNum-1 gets bf16(recvShiftB) if hasOutSuffix else 0
          __gm__ bfloat16_t *dstBase = reinterpret_cast<__gm__ bfloat16_t *>(outStateAddr);
          for (uint32_t seg = 0U; seg < seqNum; ++seg) {
            const uint64_t dstOff = (static_cast<uint64_t>(seg) * t.totalHeads + h) * MAT;
            const bool copyVal = (seg + 1U == seqNum) && hasOutSuffix;
            if (!copyVal) {
              Duplicate(bBuf, static_cast<bfloat16_t>(0), TILE);
              PipeBarrier<PIPE_ALL>();
            }
            for (uint64_t o = 0ULL; o < MAT; o += TILE) {
              if (copyVal) {
                GlobalTensor<float> srcGm;
                srcGm.SetGlobalBuffer(recvShiftB + hOff + o, TILE);
                DataCopy(fBuf, srcGm, TILE);
                PipeBarrier<PIPE_ALL>();
                Cast(bBuf, fBuf, RoundMode::CAST_RINT, TILE);
                PipeBarrier<PIPE_ALL>();
              }
              GlobalTensor<bfloat16_t> dstGm;
              dstGm.SetGlobalBuffer(dstBase + dstOff + o, TILE);
              DataCopy(dstGm, bBuf, TILE);
              PipeBarrier<PIPE_ALL>();
            }
          }
        }
        pipe.Destroy();
      }

      tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigShiftAck(t.totalHeads, h)), gen, peerRecv);
    }
  }
}

// 5. Zero-SyncAll Doubling Scan Vector Accumulation (curB += tmpB) + ack release to srcPeer.
__aicore__ __attribute__((noinline)) void RunKda950CpScanAccumAiv(
    GM_ADDR commSend, GM_ADDR commRecv, GM_ADDR cpScanTmpB,
    const Kda950CpShmemTiling &t, bool isBwd,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U || t.headCount == 0U) {
    return;
  }
  const uint32_t dist = 1U << t.roundIdx;
  const bool canRecv = isBwd
      ? (t.cpRank > 0U && t.cpRank + dist < t.cpSize)
      : (t.cpRank >= dist && t.cpRank + 1U < t.cpSize);
  if (!canRecv) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint64_t MAT = static_cast<uint64_t>(D) * D;
  constexpr uint32_t TILE = 4096U;
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const int32_t gen = static_cast<int32_t>(t.gen);
  const int32_t srcPeer = static_cast<int32_t>(isBwd ? (t.cpRank + dist) : (t.cpRank - dist));
  __gm__ float *sendB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);
  __gm__ float *tmpB = reinterpret_cast<__gm__ float *>(cpScanTmpB);

  for (uint32_t hi = logicalWorker; hi < t.headCount; hi += logicalWorkers) {
    const uint32_t h = t.headOffset + hi;
    const uint64_t hOff = static_cast<uint64_t>(h) * MAT;
    {
      TPipe pipe;
      TBuf<TPosition::VECCALC> buf;
      pipe.InitBuffer(buf, 2U * TILE * sizeof(float));
      auto a = buf.GetWithOffset<float>(TILE, 0U);
      auto b = buf.GetWithOffset<float>(TILE, TILE * sizeof(float));
      for (uint64_t o = 0ULL; o < MAT; o += TILE) {
        GlobalTensor<float> sGm, tGm;
        sGm.SetGlobalBuffer(sendB + hOff + o, TILE);
        tGm.SetGlobalBuffer(tmpB + hOff + o, TILE);
        DataCopy(a, sGm, TILE);
        DataCopy(b, tGm, TILE);
        PipeBarrier<PIPE_ALL>();
        Add(a, a, b, TILE);
        PipeBarrier<PIPE_ALL>();
        DataCopy(sGm, a, TILE);
        PipeBarrier<PIPE_ALL>();
      }
      pipe.Destroy();
    }
    tp::signal_set(CpSigPtr950(commRecv, cl, isBwd, CpSigScanAck(t.totalHeads, t.roundIdx, h)), gen, srcPeer);
  }
}

// 6. Zero-SyncAll Deterministic Parameter AllReduce (Pack -> GM Event -> Butterfly -> GM Event -> Unpack).
// Synchronizes dw_conv_{q,k,v} (BF16), dA_log (FP32), d_dt_bias (FP32), d_o_norm_w (BF16) across all CP ranks.
__aicore__ __attribute__((noinline)) void RunKda950CpParamAllReduceAiv(
    GM_ADDR dwConvQAddr, GM_ADDR dwConvKAddr, GM_ADDR dwConvVAddr,
    GM_ADDR dALogAddr, GM_ADDR dDtBiasAddr, GM_ADDR dONormWAddr,
    GM_ADDR commSend, GM_ADDR commRecv,
    const Kda950CpShmemTiling &t, uint32_t flags,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U || t.totalHeads == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  const uint32_t H = t.totalHeads;
  const uint32_t nConv = H * D * 4U;  // per Q/K/V conv weight
  const uint32_t nDt = H * D;
  const uint32_t nNorm = D;
  const uint32_t offQ = 0U;
  const uint32_t offK = offQ + nConv;
  const uint32_t offV = offK + nConv;
  const uint32_t offDt = offV + nConv;
  const uint32_t offNorm = offDt + nDt;
  const uint32_t offALog = offNorm + nNorm;
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(H);
  const uint32_t totalFloats = static_cast<uint32_t>(cl.paramFloats);
  __gm__ float *pSend = reinterpret_cast<__gm__ float *>(commSend + cl.sendParamOff);

  // Fast single-stage UB-resident per-head Butterfly AllReduce (zero Pack/Unpack GM barriers, H <= 64).
  if ((flags & KDA950_CP_FLAG_PARAM_FUSED) != 0U && H <= 64U) {
    namespace cann_dev = hyper_multicore::shmem::cann::device;
    constexpr uint32_t HEAD_FLOATS = 1856U;  // 512*3 (q,k,v) + 128 (dt) + 128 (norm_w) + 64 (a_log)
    constexpr uint32_t HEAD_BYTES = HEAD_FLOATS * sizeof(float);  // 7424 B
    constexpr uint32_t CONV_F = 512U;
    const uint64_t bankOff = CpRecvBankBase(cl, true, t.gen);
    const int32_t gen = static_cast<int32_t>(t.gen);
    GM_ADDR convAddrs[3] = {dwConvQAddr, dwConvKAddr, dwConvVAddr};

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uCur = 0U;
    const uint32_t uRecv = uCur + HEAD_BYTES;
    const uint32_t uBf = uRecv + HEAD_BYTES;
    pipe.InitBuffer(buf, uBf + CONV_F * sizeof(bfloat16_t));
    auto curUb = buf.GetWithOffset<float>(HEAD_FLOATS, uCur);
    auto recvUb = buf.GetWithOffset<float>(HEAD_FLOATS, uRecv);
    auto bfTmp = buf.GetWithOffset<bfloat16_t>(CONV_F, uBf);
    __ubuf__ uint8_t *curUbRaw = reinterpret_cast<__ubuf__ uint8_t *>(curUb.GetPhyAddr());

    for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
      // 1. Load & cast head h parameters directly into curUb[0..1855]
      for (uint32_t w = 0U; w < 3U; ++w) {
        GlobalTensor<bfloat16_t> cGm;
        cGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(convAddrs[w]) + static_cast<uint64_t>(h) * CONV_F, CONV_F);
        DataCopy(bfTmp, cGm, CONV_F);
        PipeBarrier<PIPE_ALL>();
        Cast(curUb[w * CONV_F], bfTmp, RoundMode::CAST_NONE, CONV_F);
        PipeBarrier<PIPE_ALL>();
      }
      {
        GlobalTensor<float> dtGm;
        dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dDtBiasAddr) + static_cast<uint64_t>(h) * D, D);
        DataCopy(curUb[1536U], dtGm, D);
      }
      Duplicate(curUb[1664U], 0.0f, 192U);
      PipeBarrier<PIPE_ALL>();
      if (h == 0U) {
        GlobalTensor<bfloat16_t> nGm;
        nGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dONormWAddr), nNorm);
        DataCopy(bfTmp, nGm, nNorm);
        GlobalTensor<float> aGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dALogAddr), H);
        DataCopyExtParams aExt{1U, static_cast<uint32_t>(H * sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> aPad{false, 0U, 0U, 0.0f};
        DataCopyPad(curUb[1792U], aGm, aExt, aPad);
        PipeBarrier<PIPE_ALL>();
        Cast(curUb[1664U], bfTmp, RoundMode::CAST_NONE, nNorm);
        PipeBarrier<PIPE_ALL>();
      }

      // 2. All butterfly rounds directly UB -> remote commRecv
      const uint64_t hSliceOff = static_cast<uint64_t>(h) * HEAD_FLOATS;
      for (uint32_t r = 0U; r < t.numRounds; ++r) {
        const uint32_t dist = 1U << r;
        const int32_t peer = static_cast<int32_t>(t.cpRank ^ dist);
        __gm__ float *pRecvR = reinterpret_cast<__gm__ float *>(
            commRecv + bankOff + cl.bankParamOff + static_cast<uint64_t>(r) * cl.paramBytes);
        if (gen >= 3) {
          tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigParamAck(H, r, h)),
                          tp::CompareOp::GreaterEqual, gen - 2);
        }
        uint64_t mteUbAddr = 0ULL;
        uint64_t mteUbBytes = 0ULL;
        if (cann_dev::query_mte_resources(peer, mteUbAddr, mteUbBytes)) {
          __gm__ uint8_t *rDst = reinterpret_cast<__gm__ uint8_t *>(cann_dev::remote_ptr(pRecvR + hSliceOff, peer));
          cann_dev::copy_ub_to_gm(rDst, curUbRaw, HEAD_BYTES);
          PipeBarrier<PIPE_ALL>();
          tp::signal_set(CpSigPtr950(commRecv, cl, true, CpSigParamData(H, r, h)), gen, peer);
        } else {
          GlobalTensor<float> sGm;
          sGm.SetGlobalBuffer(pSend + hSliceOff, HEAD_FLOATS);
          DataCopy(sGm, curUb, HEAD_FLOATS);
          PipeBarrier<PIPE_ALL>();
          tp::put_signal(
              pRecvR + hSliceOff, pSend + hSliceOff, HEAD_BYTES,
              CpSigPtr950(commRecv, cl, true, CpSigParamData(H, r, h)),
              gen, tp::SignalOp::Set, peer);
        }
        tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigParamData(H, r, h)),
                        tp::CompareOp::GreaterEqual, gen);
        GlobalTensor<float> rGm;
        rGm.SetGlobalBuffer(pRecvR + hSliceOff, HEAD_FLOATS);
        DataCopy(recvUb, rGm, HEAD_FLOATS);
        PipeBarrier<PIPE_ALL>();
        Add(curUb, curUb, recvUb, HEAD_FLOATS);
        PipeBarrier<PIPE_ALL>();
        tp::signal_set(CpSigPtr950(commRecv, cl, true, CpSigParamAck(H, r, h)), gen, peer);
      }

      // 3. Write reduced head h parameters directly back from curUb
      for (uint32_t w = 0U; w < 3U; ++w) {
        Cast(bfTmp, curUb[w * CONV_F], RoundMode::CAST_RINT, CONV_F);
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<bfloat16_t> cGm;
        cGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(convAddrs[w]) + static_cast<uint64_t>(h) * CONV_F, CONV_F);
        DataCopy(cGm, bfTmp, CONV_F);
        PipeBarrier<PIPE_ALL>();
      }
      {
        GlobalTensor<float> dtGm;
        dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dDtBiasAddr) + static_cast<uint64_t>(h) * D, D);
        DataCopy(dtGm, curUb[1536U], D);
        PipeBarrier<PIPE_ALL>();
      }
      if (h == 0U) {
        Cast(bfTmp, curUb[1664U], RoundMode::CAST_RINT, nNorm);
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<bfloat16_t> nGm;
        nGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dONormWAddr), nNorm);
        DataCopy(nGm, bfTmp, nNorm);
        GlobalTensor<float> aGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dALogAddr), H);
        DataCopyExtParams aExt{1U, static_cast<uint32_t>(H * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(aGm, curUb[1792U], aExt);
        PipeBarrier<PIPE_ALL>();
      }
    }
    pipe.Destroy();
    return;
  }

  if ((flags & KDA950_CP_FLAG_PARAM_PACK) != 0U) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    constexpr uint32_t TILE = 512U;  // 1 head of conv weight (4 * 128)
    pipe.InitBuffer(buf, TILE * sizeof(float) + TILE * sizeof(bfloat16_t));
    auto fBuf = buf.GetWithOffset<float>(TILE, 0U);
    auto bBuf = buf.GetWithOffset<bfloat16_t>(TILE, TILE * sizeof(float));

    GM_ADDR convAddrs[3] = {dwConvQAddr, dwConvKAddr, dwConvVAddr};
    const uint32_t convOffs[3] = {offQ, offK, offV};
    const uint32_t totalConvHeads = 3U * H;
    for (uint32_t idx = logicalWorker; idx < totalConvHeads; idx += logicalWorkers) {
      const uint32_t w = idx / H;
      const uint32_t h = idx % H;
      GlobalTensor<bfloat16_t> sGm;
      sGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(convAddrs[w]) + static_cast<uint64_t>(h) * TILE, TILE);
      DataCopy(bBuf, sGm, TILE);
      PipeBarrier<PIPE_ALL>();
      Cast(fBuf, bBuf, RoundMode::CAST_NONE, TILE);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> dGm;
      dGm.SetGlobalBuffer(pSend + convOffs[w] + static_cast<uint64_t>(h) * TILE, TILE);
      DataCopy(dGm, fBuf, TILE);
      PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
      GlobalTensor<float> sGm, dGm;
      sGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dDtBiasAddr) + static_cast<uint64_t>(h) * D, D);
      dGm.SetGlobalBuffer(pSend + offDt + static_cast<uint64_t>(h) * D, D);
      DataCopy(fBuf, sGm, D);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dGm, fBuf, D);
      PipeBarrier<PIPE_ALL>();
    }
    if (logicalWorker == 0U) {
      // d_o_norm_w BF16[128] -> FP32
      GlobalTensor<bfloat16_t> nSrc;
      nSrc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dONormWAddr), nNorm);
      DataCopy(bBuf, nSrc, nNorm);
      PipeBarrier<PIPE_ALL>();
      Cast(fBuf, bBuf, RoundMode::CAST_NONE, nNorm);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> nDst;
      nDst.SetGlobalBuffer(pSend + offNorm, nNorm);
      DataCopy(nDst, fBuf, nNorm);
      PipeBarrier<PIPE_ALL>();

      // dA_log FP32[H] + zero pad to totalFloats
      const uint32_t tailLen = totalFloats - offALog;
      Duplicate(fBuf, 0.0f, TILE);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> aSrc;
      aSrc.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dALogAddr), H);
      DataCopyExtParams aExt{1U, static_cast<uint32_t>(H * sizeof(float)), 0U, 0U, 0U};
      DataCopyPadExtParams<float> aPad{false, 0U, 0U, 0.0f};
      DataCopyPad(fBuf, aSrc, aExt, aPad);
      PipeBarrier<PIPE_ALL>();
      const uint32_t firstChunk = (tailLen < TILE) ? tailLen : TILE;
      GlobalTensor<float> aDst;
      aDst.SetGlobalBuffer(pSend + offALog, firstChunk);
      DataCopy(aDst, fBuf, firstChunk);
      PipeBarrier<PIPE_ALL>();
      if (tailLen > TILE) {
        Duplicate(fBuf, 0.0f, TILE);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t o = TILE; o < tailLen; o += TILE) {
          const uint32_t c = (tailLen - o < TILE) ? (tailLen - o) : TILE;
          GlobalTensor<float> zDst;
          zDst.SetGlobalBuffer(pSend + offALog + o, c);
          DataCopy(zDst, fBuf, c);
          PipeBarrier<PIPE_ALL>();
        }
      }
    }
    pipe.Destroy();
    return;
  }

  if ((flags & KDA950_CP_FLAG_PARAM_REDUCE) != 0U) {
    // Recursive-doubling butterfly AllReduce: each worker owns a disjoint 32B-aligned slice across ALL rounds.
    const uint32_t workers = (logicalWorkers > KDA950_CP_MAX_PARAM_WORKERS)
        ? KDA950_CP_MAX_PARAM_WORKERS : logicalWorkers;
    if (logicalWorker >= workers) {
      return;
    }
    const uint32_t sliceFloats = (((totalFloats + workers - 1U) / workers) + 7U) & ~7U;
    const uint32_t myStart = logicalWorker * sliceFloats;
    const uint32_t myCnt = (myStart < totalFloats)
        ? ((totalFloats - myStart < sliceFloats) ? (totalFloats - myStart) : sliceFloats)
        : 0U;
    if (myCnt == 0U) {
      return;
    }
    const uint64_t bankOff = CpRecvBankBase(cl, true, t.gen);
    const int32_t gen = static_cast<int32_t>(t.gen);
    constexpr uint32_t MAX_RESIDENT_FLOATS = 4096U;  // 16 KiB per buffer (32 KiB total UB)
    // Fast UB-resident MTE butterfly path: loads pSend once, writes UB->remote_GM directly across all rounds,
    // writes final reduced slice back to pSend once (eliminates 2*(numRounds-1) GM round-trips).
    uint64_t mteUbAddr = 0ULL;
    uint64_t mteUbBytes = 0ULL;
    const bool canResidentMte = (myCnt <= MAX_RESIDENT_FLOATS) && (t.numRounds > 0U) &&
        hyper_multicore::shmem::cann::device::query_mte_resources(static_cast<int32_t>(t.cpRank ^ 1U), mteUbAddr, mteUbBytes);
    if (canResidentMte) {
      namespace cann_dev = hyper_multicore::shmem::cann::device;
      TPipe pipe;
      TBuf<TPosition::VECCALC> buf;
      pipe.InitBuffer(buf, 2U * myCnt * sizeof(float));
      auto curUb = buf.GetWithOffset<float>(myCnt, 0U);
      auto recvUb = buf.GetWithOffset<float>(myCnt, myCnt * sizeof(float));
      GlobalTensor<float> sGm;
      sGm.SetGlobalBuffer(pSend + myStart, myCnt);
      DataCopy(curUb, sGm, myCnt);
      PipeBarrier<PIPE_ALL>();
      const uint32_t myBytes = myCnt * sizeof(float);
      __ubuf__ uint8_t *curUbRaw = reinterpret_cast<__ubuf__ uint8_t *>(curUb.GetPhyAddr());

      for (uint32_t r = 0U; r < t.numRounds; ++r) {
        const uint32_t dist = 1U << r;
        const int32_t peer = static_cast<int32_t>(t.cpRank ^ dist);
        __gm__ float *pRecvR = reinterpret_cast<__gm__ float *>(
            commRecv + bankOff + cl.bankParamOff + static_cast<uint64_t>(r) * cl.paramBytes);
        if (gen >= 3) {
          tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigParamAck(H, r, logicalWorker)),
                          tp::CompareOp::GreaterEqual, gen - 2);
        }
        if (cann_dev::query_mte_resources(peer, mteUbAddr, mteUbBytes)) {
          __gm__ uint8_t *rDst = reinterpret_cast<__gm__ uint8_t *>(cann_dev::remote_ptr(pRecvR + myStart, peer));
          cann_dev::copy_ub_to_gm(rDst, curUbRaw, myBytes);
          PipeBarrier<PIPE_ALL>();
          tp::signal_set(CpSigPtr950(commRecv, cl, true, CpSigParamData(H, r, logicalWorker)), gen, peer);
        } else {
          DataCopy(sGm, curUb, myCnt);
          PipeBarrier<PIPE_ALL>();
          tp::put_signal(
              pRecvR + myStart, pSend + myStart, myBytes,
              CpSigPtr950(commRecv, cl, true, CpSigParamData(H, r, logicalWorker)),
              gen, tp::SignalOp::Set, peer);
        }
        tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigParamData(H, r, logicalWorker)),
                        tp::CompareOp::GreaterEqual, gen);
        GlobalTensor<float> rGm;
        rGm.SetGlobalBuffer(pRecvR + myStart, myCnt);
        DataCopy(recvUb, rGm, myCnt);
        PipeBarrier<PIPE_ALL>();
        Add(curUb, curUb, recvUb, myCnt);
        PipeBarrier<PIPE_ALL>();
        tp::signal_set(CpSigPtr950(commRecv, cl, true, CpSigParamAck(H, r, logicalWorker)), gen, peer);
      }
      DataCopy(sGm, curUb, myCnt);
      PipeBarrier<PIPE_ALL>();
      pipe.Destroy();
      return;
    }

    for (uint32_t r = 0U; r < t.numRounds; ++r) {
      const uint32_t dist = 1U << r;
      const int32_t peer = static_cast<int32_t>(t.cpRank ^ dist);
      __gm__ float *pRecvR = reinterpret_cast<__gm__ float *>(
          commRecv + bankOff + cl.bankParamOff + static_cast<uint64_t>(r) * cl.paramBytes);
      if (gen >= 3) {
        tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigParamAck(H, r, logicalWorker)),
                        tp::CompareOp::GreaterEqual, gen - 2);
      }
      CpPutSignal950(
          pRecvR + myStart, pSend + myStart, myCnt * sizeof(float),
          CpSigPtr950(commRecv, cl, true, CpSigParamData(H, r, logicalWorker)),
          gen, peer);
      tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigParamData(H, r, logicalWorker)),
                      tp::CompareOp::GreaterEqual, gen);
      {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buf;
        const uint32_t tileF = (myCnt < 2048U) ? myCnt : 2048U;
        pipe.InitBuffer(buf, 2U * tileF * sizeof(float));
        auto a = buf.GetWithOffset<float>(tileF, 0U);
        auto b = buf.GetWithOffset<float>(tileF, tileF * sizeof(float));
        for (uint32_t o = 0U; o < myCnt; o += tileF) {
          const uint32_t c = (myCnt - o < tileF) ? (myCnt - o) : tileF;
          GlobalTensor<float> sGm, rGm;
          sGm.SetGlobalBuffer(pSend + myStart + o, c);
          rGm.SetGlobalBuffer(pRecvR + myStart + o, c);
          DataCopy(a, sGm, c);
          DataCopy(b, rGm, c);
          PipeBarrier<PIPE_ALL>();
          Add(a, a, b, c);
          PipeBarrier<PIPE_ALL>();
          DataCopy(sGm, a, c);
          PipeBarrier<PIPE_ALL>();
        }
        pipe.Destroy();
      }
      tp::signal_set(CpSigPtr950(commRecv, cl, true, CpSigParamAck(H, r, logicalWorker)), gen, peer);
    }
    return;
  }

  if ((flags & KDA950_CP_FLAG_PARAM_UNPACK) != 0U) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    constexpr uint32_t TILE = 512U;
    pipe.InitBuffer(buf, TILE * sizeof(float) + TILE * sizeof(bfloat16_t));
    auto fBuf = buf.GetWithOffset<float>(TILE, 0U);
    auto bBuf = buf.GetWithOffset<bfloat16_t>(TILE, TILE * sizeof(float));

    GM_ADDR convAddrs[3] = {dwConvQAddr, dwConvKAddr, dwConvVAddr};
    const uint32_t convOffs[3] = {offQ, offK, offV};
    const uint32_t totalConvHeads = 3U * H;
    for (uint32_t idx = logicalWorker; idx < totalConvHeads; idx += logicalWorkers) {
      const uint32_t w = idx / H;
      const uint32_t h = idx % H;
      GlobalTensor<float> sGm;
      sGm.SetGlobalBuffer(pSend + convOffs[w] + static_cast<uint64_t>(h) * TILE, TILE);
      DataCopy(fBuf, sGm, TILE);
      PipeBarrier<PIPE_ALL>();
      Cast(bBuf, fBuf, RoundMode::CAST_RINT, TILE);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<bfloat16_t> dGm;
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(convAddrs[w]) + static_cast<uint64_t>(h) * TILE, TILE);
      DataCopy(dGm, bBuf, TILE);
      PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
      GlobalTensor<float> sGm, dGm;
      sGm.SetGlobalBuffer(pSend + offDt + static_cast<uint64_t>(h) * D, D);
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dDtBiasAddr) + static_cast<uint64_t>(h) * D, D);
      DataCopy(fBuf, sGm, D);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dGm, fBuf, D);
      PipeBarrier<PIPE_ALL>();
    }
    if (logicalWorker == 0U) {
      GlobalTensor<float> nSrc;
      nSrc.SetGlobalBuffer(pSend + offNorm, nNorm);
      DataCopy(fBuf, nSrc, nNorm);
      PipeBarrier<PIPE_ALL>();
      Cast(bBuf, fBuf, RoundMode::CAST_RINT, nNorm);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<bfloat16_t> nDst;
      nDst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dONormWAddr), nNorm);
      DataCopy(nDst, bBuf, nNorm);
      PipeBarrier<PIPE_ALL>();

      GlobalTensor<float> aSrc, aDst;
      aSrc.SetGlobalBuffer(pSend + offALog, H);
      aDst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dALogAddr), H);
      DataCopyExtParams aExt{1U, static_cast<uint32_t>(H * sizeof(float)), 0U, 0U, 0U};
      DataCopyPadExtParams<float> aPad{false, 0U, 0U, 0.0f};
      DataCopyPad(fBuf, aSrc, aExt, aPad);
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(aDst, fBuf, aExt);
      PipeBarrier<PIPE_ALL>();
    }
    pipe.Destroy();
  }
}

// 6b. Fast 1-Hop Parallel Multi-Peer Dual-QP UDMA Param AllGather (CP <= 8, vec_count == cpSize).
// AIV p (p != cpRank) exclusively owns peer p's Dual-QP UDMA, pushes cl.paramBytes (~215 KiB) from
// commSend + sendParamOff to peer p's bankParamOff + cpRank * paramBytes, then waits on peer p.
__aicore__ __attribute__((noinline)) void RunKda950CpDirectParamAllGatherAiv(
    GM_ADDR commSend, GM_ADDR commRecv, const Kda950CpShmemTiling &t,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorkers == 0U || logicalWorker >= t.cpSize || t.cpSize <= 1U ||
      t.cpSize > KDA950_CP_MAX_SCAN_ROUNDS || t.totalHeads == 0U) {
    return;
  }
  const uint32_t p = logicalWorker;
  if (p == t.cpRank) {
    return;
  }
  const uint32_t H = t.totalHeads;
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(H);
  const uint64_t bankOff = CpRecvBankBase(cl, true, t.gen);
  const int32_t gen = static_cast<int32_t>(t.gen);
  const uint32_t paramBytes = static_cast<uint32_t>(cl.paramBytes);
  __gm__ uint8_t *pSend = reinterpret_cast<__gm__ uint8_t *>(commSend + cl.sendParamOff);
  __gm__ uint8_t *pRecvSlot = reinterpret_cast<__gm__ uint8_t *>(
      commRecv + bankOff + cl.bankParamOff + static_cast<uint64_t>(t.cpRank) * cl.paramBytes);
  const int32_t dstPeer = static_cast<int32_t>(p);

  if (gen >= 3) {
    tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigParamAck(H, p, 0U)),
                    tp::CompareOp::GreaterEqual, gen - 2);
  }
  if (CpCanUseDualQpUdma950(dstPeer)) {
    constexpr uint32_t SLOT_SZ = ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE;
    TPipe pipe;
    TBuf<TPosition::VECOUT> staging;
    pipe.InitBuffer(staging, 2U * SLOT_SZ);
    __ubuf__ uint8_t *scratch = reinterpret_cast<__ubuf__ uint8_t *>(staging.Get<uint8_t>().GetPhyAddr());
    const bool q1 = CpUdmaPostDual950(pRecvSlot, pSend, paramBytes, nullptr, nullptr, 0U,
                                      dstPeer, scratch, scratch + SLOT_SZ);
    aclshmemx_udma_qp_quiet(dstPeer, 0U);
    if (q1) {
      aclshmemx_udma_qp_quiet(dstPeer, 1U);
    }
    pipe.Destroy();
    tp::signal_set(CpSigPtr950(commRecv, cl, true, CpSigParamData(H, t.cpRank, 0U)), gen, dstPeer);
  } else {
    CpPutSignal950(pRecvSlot, pSend, paramBytes,
                   CpSigPtr950(commRecv, cl, true, CpSigParamData(H, t.cpRank, 0U)), gen, dstPeer);
  }
  tp::signal_wait(CpSigPtr950(commRecv, cl, true, CpSigParamData(H, p, 0U)),
                  tp::CompareOp::GreaterEqual, gen);
}

// 6c. Deterministic Ascending-Rank Local Sum & Unpack for CP <= 8 Direct Param AllGather.
// Sums ranks p = 0 .. cpSize - 1 in identical ascending order on every rank (0-ULP bit-exact),
// casts dw_conv_{q,k,v} and d_o_norm_w to BF16, and writes final output gradient tensors.
__aicore__ __attribute__((noinline)) void RunKda950CpDirectParamSumUnpackAiv(
    GM_ADDR dwConvQAddr, GM_ADDR dwConvKAddr, GM_ADDR dwConvVAddr,
    GM_ADDR dALogAddr, GM_ADDR dDtBiasAddr, GM_ADDR dONormWAddr,
    GM_ADDR commSend, GM_ADDR commRecv,
    const Kda950CpShmemTiling &t,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || t.cpSize <= 1U ||
      t.cpSize > KDA950_CP_MAX_SCAN_ROUNDS || t.totalHeads == 0U) {
    return;
  }
  constexpr uint32_t D = 128U;
  constexpr uint32_t CONV_F = 512U;
  const uint32_t H = t.totalHeads;
  const uint32_t nConv = H * CONV_F;
  const uint32_t offDt = 3U * nConv;
  const uint32_t offNorm = offDt + H * D;
  const uint32_t offALog = offNorm + D;
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(H);
  const uint64_t bankOff = CpRecvBankBase(cl, true, t.gen);
  __gm__ float *pSend = reinterpret_cast<__gm__ float *>(commSend + cl.sendParamOff);
  __gm__ uint8_t *pRecvBase = reinterpret_cast<__gm__ uint8_t *>(commRecv + bankOff + cl.bankParamOff);
  GM_ADDR convAddrs[3] = {dwConvQAddr, dwConvKAddr, dwConvVAddr};

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uAcc = 0U;                     // 512 * 4B = 2048B
  const uint32_t uTmp = uAcc + 2048U;           // 512 * 4B = 2048B
  const uint32_t uBf  = uTmp + 2048U;           // 512 * 2B = 1024B
  pipe.InitBuffer(buf, uBf + 1024U + 512U);
  auto accFp = buf.GetWithOffset<float>(CONV_F, uAcc);
  auto tmpFp = buf.GetWithOffset<float>(CONV_F, uTmp);
  auto outBf = buf.GetWithOffset<bfloat16_t>(CONV_F, uBf);

  __gm__ float *rankPtrs[KDA950_CP_MAX_SCAN_ROUNDS];
  for (uint32_t p = 0U; p < t.cpSize; ++p) {
    rankPtrs[p] = (p == t.cpRank)
        ? pSend
        : reinterpret_cast<__gm__ float *>(pRecvBase + static_cast<uint64_t>(p) * cl.paramBytes);
  }

  // Sum dw_conv_{q,k,v} across 3 * H head tasks
  const uint32_t totalConvHeads = 3U * H;
  for (uint32_t idx = logicalWorker; idx < totalConvHeads; idx += logicalWorkers) {
    const uint32_t w = idx / H;
    const uint32_t h = idx % H;
    const uint64_t fOff = static_cast<uint64_t>(w) * nConv + static_cast<uint64_t>(h) * CONV_F;
    {
      GlobalTensor<float> s0;
      s0.SetGlobalBuffer(rankPtrs[0U] + fOff, CONV_F);
      DataCopy(accFp, s0, CONV_F);
      PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t p = 1U; p < t.cpSize; ++p) {
      GlobalTensor<float> sp;
      sp.SetGlobalBuffer(rankPtrs[p] + fOff, CONV_F);
      DataCopy(tmpFp, sp, CONV_F);
      PipeBarrier<PIPE_ALL>();
      Add(accFp, accFp, tmpFp, CONV_F);
      PipeBarrier<PIPE_ALL>();
    }
    Cast(outBf, accFp, RoundMode::CAST_RINT, CONV_F);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<bfloat16_t> dGm;
    dGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t *>(convAddrs[w]) + static_cast<uint64_t>(h) * CONV_F, CONV_F);
    DataCopy(dGm, outBf, CONV_F);
    PipeBarrier<PIPE_ALL>();
  }

  // Sum d_dt_bias across H heads
  for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
    const uint64_t fOff = static_cast<uint64_t>(offDt) + static_cast<uint64_t>(h) * D;
    {
      GlobalTensor<float> s0;
      s0.SetGlobalBuffer(rankPtrs[0U] + fOff, D);
      DataCopy(accFp, s0, D);
      PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t p = 1U; p < t.cpSize; ++p) {
      GlobalTensor<float> sp;
      sp.SetGlobalBuffer(rankPtrs[p] + fOff, D);
      DataCopy(tmpFp, sp, D);
      PipeBarrier<PIPE_ALL>();
      Add(accFp, accFp, tmpFp, D);
      PipeBarrier<PIPE_ALL>();
    }
    GlobalTensor<float> dGm;
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dDtBiasAddr) + static_cast<uint64_t>(h) * D, D);
    DataCopy(dGm, accFp, D);
    PipeBarrier<PIPE_ALL>();
  }

  // Worker 0 sums d_o_norm_w (128 FP32 -> BF16) and dA_log (H FP32)
  if (logicalWorker == 0U) {
    {
      GlobalTensor<float> s0;
      s0.SetGlobalBuffer(rankPtrs[0U] + offNorm, D);
      DataCopy(accFp, s0, D);
      PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t p = 1U; p < t.cpSize; ++p) {
      GlobalTensor<float> sp;
      sp.SetGlobalBuffer(rankPtrs[p] + offNorm, D);
      DataCopy(tmpFp, sp, D);
      PipeBarrier<PIPE_ALL>();
      Add(accFp, accFp, tmpFp, D);
      PipeBarrier<PIPE_ALL>();
    }
    Cast(outBf, accFp, RoundMode::CAST_RINT, D);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<bfloat16_t> nGm;
    nGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dONormWAddr), D);
    DataCopy(nGm, outBf, D);
    PipeBarrier<PIPE_ALL>();

    const uint32_t hAligned = (H + 7U) & ~7U;
    DataCopyExtParams aExt{1U, static_cast<uint32_t>(H * sizeof(float)), 0U, 0U, 0U};
    DataCopyPadExtParams<float> aPad{true, 0U, 0U, 0.0f};
    {
      GlobalTensor<float> s0;
      s0.SetGlobalBuffer(rankPtrs[0U] + offALog, H);
      DataCopyPad(accFp, s0, aExt, aPad);
      PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t p = 1U; p < t.cpSize; ++p) {
      GlobalTensor<float> sp;
      sp.SetGlobalBuffer(rankPtrs[p] + offALog, H);
      DataCopyPad(tmpFp, sp, aExt, aPad);
      PipeBarrier<PIPE_ALL>();
      Add(accFp, accFp, tmpFp, hAligned);
      PipeBarrier<PIPE_ALL>();
    }
    GlobalTensor<float> aGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dALogAddr), H);
    DataCopyPad(aGm, accFp, aExt);
    PipeBarrier<PIPE_ALL>();
  }
  pipe.Destroy();
}

// 6d. 1-Hop Multi-Peer ParamAck release after DirectParamSumUnpack finishes reading bankParamOff.
__aicore__ __attribute__((noinline)) void RunKda950CpDirectParamAckAiv(
    GM_ADDR commRecv, const Kda950CpShmemTiling &t, uint32_t logicalWorker) {
  if (logicalWorker >= t.cpSize || t.cpSize <= 1U || t.cpSize > KDA950_CP_MAX_SCAN_ROUNDS) {
    return;
  }
  const uint32_t p = logicalWorker;
  if (p == t.cpRank) {
    return;
  }
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  hyper_multicore::shmem::data_plane::signal_set(
      CpSigPtr950(commRecv, cl, true, CpSigParamAck(t.totalHeads, t.cpRank, 0U)),
      static_cast<int32_t>(t.gen), static_cast<int32_t>(p));
}

#endif  // __DAV_CUBE__

}  // namespace MulticoreKda950

#endif  // __NPU_ARCH__ == 3510

#endif  // HYPER_MULTICORE_KDA950_CP_SHMEM_H_
