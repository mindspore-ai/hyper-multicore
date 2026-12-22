// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Zero-SyncAll Ascend 950DT (arch35 / DAV_3510) Direct-L0C-to-UB CP State Merge kernel.
// Adapted from arch35 MergeFwBwd for AIMix:
//   - Direct L0C -> AIV UB Fixpipe (zero GM round-trip for intermediate C = M @ H)
//   - Mode-4 per-head CV/VC/CUbFree with exact 1:1 balanced set/wait counts (zero stray flags)
//   - Templated DstT (float for FWD cp_h0, bfloat16_t for BWD cp_dht with in-UB cast)
//   - Native varlen multi-segment zeroing (seqNum > 1) and logicalCore parameterization
#ifndef HYPER_MULTICORE_KDA950_CP_MERGE_H_
#define HYPER_MULTICORE_KDA950_CP_MERGE_H_

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

#ifdef __DAV_CUBE__
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/gemm/tile/ascend950/copy_l0c_to_dst.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#endif

namespace MulticoreKda950 {

namespace CpMergeDetail {

constexpr uint32_t kKDim = 128U;
constexpr uint32_t kVDim = 128U;
constexpr uint32_t kTileM = 64U;
constexpr uint32_t kRowStride = kVDim + kKDim;  // 256
constexpr uint32_t kKvElems = kKDim * kVDim;    // 16384
constexpr uint32_t kKkElems = kKDim * kKDim;    // 16384
constexpr uint32_t kCTileElems = kTileM * kVDim;  // 8192

constexpr uint8_t kCrossCoreModeAiv = 0x4;
constexpr uint8_t kCvReadyFlag = 2;
constexpr uint8_t kCvC1ReadyFlag = 3;
constexpr uint8_t kVcReadyFlag = 4;
constexpr uint8_t kCUbFreeFlag = 5;
constexpr uint8_t kSubBlockFlagOffset = 16;

__aicore__ inline void CoreTaskRange(
    uint32_t coreIdx, uint32_t coreNum, uint64_t total, uint64_t &begin, uint64_t &end) {
  if (coreNum == 0U || coreIdx >= coreNum || total == 0ULL) {
    begin = 0ULL;
    end = 0ULL;
    return;
  }
  const uint64_t n = total / coreNum;
  const uint64_t r = total % coreNum;
  if (coreIdx < r) {
    begin = coreIdx * (n + 1ULL);
    end = begin + n + 1ULL;
  } else {
    begin = r * (n + 1ULL) + (coreIdx - r) * n;
    end = begin + n;
  }
}

__aicore__ inline int64_t SrcRank(int64_t rank, int64_t N, int64_t i, bool forward) {
  return forward ? (rank - N + i) : (rank + N - i);
}

__aicore__ inline uint64_t AgHmHeadOffset(int64_t src, uint64_t hv, uint64_t h) {
  return (static_cast<uint64_t>(src) * hv + h) * static_cast<uint64_t>(kKDim) *
         static_cast<uint64_t>(kRowStride);
}

__aicore__ inline uint64_t ScratchHElemOff(uint64_t h) {
  return h * static_cast<uint64_t>(kKvElems);
}

__aicore__ inline uint64_t ScratchMElemOff(uint64_t hv, uint64_t h, uint32_t mBank) {
  return (1ULL + static_cast<uint64_t>(mBank & 1U)) * hv * static_cast<uint64_t>(kKvElems) +
         h * static_cast<uint64_t>(kKvElems);
}

__aicore__ inline uint16_t MixFlag(uint8_t flag, uint64_t odd) {
  return static_cast<uint16_t>(flag + (odd ? kSubBlockFlagOffset : 0U));
}

__aicore__ inline void CubeSetCv0(uint64_t h) {
  AscendC::CrossCoreSetFlag<kCrossCoreModeAiv, PIPE_FIX>(MixFlag(kCvReadyFlag, h & 1U));
}
__aicore__ inline void CubeSetCv1(uint64_t h) {
  AscendC::CrossCoreSetFlag<kCrossCoreModeAiv, PIPE_FIX>(MixFlag(kCvC1ReadyFlag, h & 1U));
}
__aicore__ inline void CubeWaitVc(uint64_t h) {
  AscendC::CrossCoreWaitFlag<kCrossCoreModeAiv, PIPE_MTE2>(MixFlag(kVcReadyFlag, h & 1U));
}
__aicore__ inline void CubeWaitCUbFree(uint64_t h) {
  AscendC::CrossCoreWaitFlag<kCrossCoreModeAiv, PIPE_FIX>(MixFlag(kCUbFreeFlag, h & 1U));
}
__aicore__ inline void VecWaitCv0(uint32_t subIdx) {
  AscendC::CrossCoreWaitFlag<kCrossCoreModeAiv, PIPE_V>(MixFlag(kCvReadyFlag, subIdx));
}
__aicore__ inline void VecWaitCv1(uint32_t subIdx) {
  AscendC::CrossCoreWaitFlag<kCrossCoreModeAiv, PIPE_V>(MixFlag(kCvC1ReadyFlag, subIdx));
}
__aicore__ inline void VecSetVc(uint32_t subIdx) {
  AscendC::CrossCoreSetFlag<kCrossCoreModeAiv, PIPE_MTE3>(MixFlag(kVcReadyFlag, subIdx));
}
__aicore__ inline void VecSetCUbFree(uint32_t subIdx) {
  AscendC::CrossCoreSetFlag<kCrossCoreModeAiv, PIPE_MTE3>(MixFlag(kCUbFreeFlag, subIdx));
}

#ifdef __DAV_CUBE__
class Kda950CpMergeCube {
 public:
  using ArchTag = Catlass::Arch::Ascend950;
  using CubeT = float;
  using AccT = float;
  using LayoutTagA = Catlass::layout::RowMajor;
  using LayoutTagB = Catlass::layout::RowMajor;
  using LayoutTagC = Catlass::layout::RowMajor;
  using TileCopy = Catlass::Gemm::Tile::PackedTileCopyTla<
      ArchTag, CubeT, LayoutTagA, CubeT, LayoutTagB, AccT, LayoutTagC>;
  using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
  using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
  using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
  using LayoutTagL0B = typename TileCopy::LayoutTagL0B;
  using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
  using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
  using TileMmad = Catlass::Gemm::Tile::TileMmadTla<ArchTag, CubeT, LayoutTagL1A>;

  static constexpr int32_t kEventL1_0 = 0;
  static constexpr int32_t kEventL1_1 = 1;
  static constexpr int32_t kEventL1M1_0 = 2;
  static constexpr int32_t kEventL1M1_1 = 3;
  static constexpr int32_t kEventL0A0 = 0;
  static constexpr int32_t kEventL0A1 = 1;
  static constexpr int32_t kEventL0B0 = 2;
  static constexpr int32_t kEventL0B1 = 3;
  static constexpr int32_t kEventL0C0 = 0;
  static constexpr int32_t kEventL0C1 = 1;
  static constexpr int32_t kEventMte1M0 = 0;
  static constexpr int32_t kEventMte1M1 = 1;
  static constexpr uint32_t kL0CTileBytes = 128U * 1024U;
  static constexpr uint32_t kL0ATileElems = kTileM * kTileM;
  static constexpr uint32_t kL0BTileElems = kTileM * kVDim;
  static constexpr uint32_t kL1StageBytes = 256U * 1024U;
  static constexpr uint32_t kL1HOffset = 0U;
  static constexpr uint32_t kL1A0Offset = 128U * 1024U;
  static constexpr uint32_t kL1A1Offset = 192U * 1024U;
  static constexpr AscendC::FixpipeConfig kCfgRowMajorUb{AscendC::CO2Layout::ROW_MAJOR, true};

  __aicore__ inline void Run(
      GM_ADDR scratch, uint64_t hv, int64_t n, uint32_t logicalCore, uint32_t logicalCount) {
    if (n <= 1 || hv == 0ULL || logicalCount == 0U || logicalCore >= logicalCount) {
      return;
    }
    scratch_ = scratch;
    hv_ = hv;
    n_ = n;

    Catlass::Arch::Resource<ArchTag> resource;
    AscendC::LocalTensor<CubeT> l0A = resource.l0ABuf.template GetBufferByByte<CubeT>(0);
    AscendC::LocalTensor<CubeT> l0B = resource.l0BBuf.template GetBufferByByte<CubeT>(0);
    AscendC::LocalTensor<AccT> l0C0 = resource.l0CBuf.template GetBufferByByte<AccT>(0);
    AscendC::LocalTensor<AccT> l0C1 = resource.l0CBuf.template GetBufferByByte<AccT>(kL0CTileBytes);
    ubC_ = resource.ubBuf.template GetBufferByByte<float>(0);

    auto layoutL1A = tla::MakeLayout<CubeT, LayoutTagL1A>(kTileM, kKDim);
    auto layoutL1B = tla::MakeLayout<CubeT, LayoutTagL1B>(kKDim, kVDim);
    LayoutTagA tagMTile = LayoutTagA::template MakeLayout<CubeT>(kTileM, kKDim);
    LayoutTagB tagH = LayoutTagB::template MakeLayout<CubeT>(kKDim, kVDim);
    auto layoutMTile = tla::MakeLayoutFromTag(tagMTile);
    auto layoutH = tla::MakeLayoutFromTag(tagH);
    auto layoutL0C = tla::MakeLayoutL0C(kTileM, kVDim);
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    TileMmad tileMmad;

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kEventL1_0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kEventL1_1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kEventL0A0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kEventL0A1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kEventL0B0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kEventL0B1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kEventL0C0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kEventL0C1);
    AscendC::SetFixpipeNz2ndFlag(1, 1, 1);

    uint64_t hBegin = 0ULL;
    uint64_t hEnd = 0ULL;
    CoreTaskRange(logicalCore, logicalCount, hv_, hBegin, hEnd);

    auto tensorL0C0 = tla::MakeTensor(l0C0, layoutL0C, Catlass::Arch::PositionL0C{});
    auto tensorL0C1 = tla::MakeTensor(l0C1, layoutL0C, Catlass::Arch::PositionL0C{});
    AscendC::LocalTensor<CubeT> hL10 = resource.l1Buf.template GetBufferByByte<CubeT>(kL1HOffset);
    AscendC::LocalTensor<CubeT> a0L10 = resource.l1Buf.template GetBufferByByte<CubeT>(kL1A0Offset);
    AscendC::LocalTensor<CubeT> a1L10 = resource.l1Buf.template GetBufferByByte<CubeT>(kL1A1Offset);
    AscendC::LocalTensor<CubeT> hL11 =
        resource.l1Buf.template GetBufferByByte<CubeT>(kL1HOffset + kL1StageBytes);
    AscendC::LocalTensor<CubeT> a0L11 =
        resource.l1Buf.template GetBufferByByte<CubeT>(kL1A0Offset + kL1StageBytes);
    AscendC::LocalTensor<CubeT> a1L11 =
        resource.l1Buf.template GetBufferByByte<CubeT>(kL1A1Offset + kL1StageBytes);
    auto tensorL1B0 = tla::MakeTensor(hL10, layoutL1B, Catlass::Arch::PositionL1{});
    auto tensorL1A00 = tla::MakeTensor(a0L10, layoutL1A, Catlass::Arch::PositionL1{});
    auto tensorL1A10 = tla::MakeTensor(a1L10, layoutL1A, Catlass::Arch::PositionL1{});
    auto tensorL1B1 = tla::MakeTensor(hL11, layoutL1B, Catlass::Arch::PositionL1{});
    auto tensorL1A01 = tla::MakeTensor(a0L11, layoutL1A, Catlass::Arch::PositionL1{});
    auto tensorL1A11 = tla::MakeTensor(a1L11, layoutL1A, Catlass::Arch::PositionL1{});

    if (hBegin < hEnd) {
      CubeWaitVc(hBegin);
      LoadHM0ToL1(tensorL1B0, tensorL1A00, layoutH, layoutMTile, hBegin, 0U, kEventL1_0);
      uint32_t curStage = 0U;
      for (int64_t step = 1; step < n_; ++step) {
        const uint32_t mBank = static_cast<uint32_t>((step - 1) & 1);
        const uint32_t nextMBank = static_cast<uint32_t>(step & 1);
        for (uint64_t h = hBegin; h < hEnd; ++h) {
          const int32_t curEv = curStage ? kEventL1_1 : kEventL1_0;
          const int32_t curM1Ev = curStage ? kEventL1M1_1 : kEventL1M1_0;
          const uint32_t nxtStage = curStage ^ 1U;
          const int32_t nxtEv = nxtStage ? kEventL1_1 : kEventL1_0;
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(curEv);

          if (curStage == 0U) {
            IssueM1ToL1(tensorL1A10, layoutMTile, h, mBank, curM1Ev);
            MmadKSplit(copyL1ToL0A, copyL1ToL0B, tileMmad, l0A, l0B,
                       tensorL1A00, tensorL1B0, tensorL0C0, false, kEventL0C0, curEv);
          } else {
            IssueM1ToL1(tensorL1A11, layoutMTile, h, mBank, curM1Ev);
            MmadKSplit(copyL1ToL0A, copyL1ToL0B, tileMmad, l0A, l0B,
                       tensorL1A01, tensorL1B1, tensorL0C0, false, kEventL0C0, curEv);
          }
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(curM1Ev);
          DrainCopyC(tensorL0C0, h, 0, kEventL0C0);
          CubeSetCv0(h);

          uint64_t nextH = 0ULL;
          uint32_t nextBank = mBank;
          bool doPrefetch = false;
          if (h + 1ULL < hEnd) {
            nextH = h + 1ULL;
            nextBank = mBank;
            doPrefetch = true;
          } else if (step + 1 < n_) {
            nextH = hBegin;
            nextBank = nextMBank;
            doPrefetch = true;
          }
          if (doPrefetch) {
            CubeWaitVc(nextH);
            if (nxtStage == 0U) {
              LoadHM0ToL1(tensorL1B0, tensorL1A00, layoutH, layoutMTile, nextH, nextBank, nxtEv);
            } else {
              LoadHM0ToL1(tensorL1B1, tensorL1A01, layoutH, layoutMTile, nextH, nextBank, nxtEv);
            }
          }

          if (curStage == 0U) {
            MmadKSplit(copyL1ToL0A, copyL1ToL0B, tileMmad, l0A, l0B,
                       tensorL1A10, tensorL1B0, tensorL0C1, true, kEventL0C1, curEv);
            DrainCopyC(tensorL0C1, h, 1, kEventL0C1);
          } else {
            MmadKSplit(copyL1ToL0A, copyL1ToL0B, tileMmad, l0A, l0B,
                       tensorL1A11, tensorL1B1, tensorL0C1, true, kEventL0C1, curEv);
            DrainCopyC(tensorL0C1, h, 1, kEventL0C1);
          }
          CubeSetCv1(h);
          curStage = nxtStage;
        }
      }
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kEventL1_0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kEventL1_1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kEventL0A0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kEventL0A1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kEventL0B0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kEventL0B1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kEventL0C0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kEventL0C1);
  }

 private:
  template <typename TensorL1B, typename LayoutH>
  __aicore__ inline void LoadHToL1(TensorL1B const &tensorL1B, LayoutH const &layoutH, uint64_t h) {
    AscendC::GlobalTensor<CubeT> gmH;
    gmH.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    gmH.SetGlobalBuffer(reinterpret_cast<__gm__ CubeT *>(scratch_) + ScratchHElemOff(h));
    auto tensorHGm = tla::MakeTensor(gmH, layoutH, Catlass::Arch::PositionGM{});
    using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<decltype(tensorHGm)>;
    CopyGmToL1B copyGmToL1B;
    copyGmToL1B(tensorL1B, tensorHGm);
  }

  template <typename TensorL1A, typename LayoutM>
  __aicore__ inline void LoadATileToL1(
      TensorL1A const &tensorL1A, LayoutM const &layoutM, uint64_t h, uint32_t m0, uint32_t mBank) {
    AscendC::GlobalTensor<CubeT> gmM;
    gmM.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    gmM.SetGlobalBuffer(
        reinterpret_cast<__gm__ CubeT *>(scratch_) + ScratchMElemOff(hv_, h, mBank) +
        static_cast<uint64_t>(m0) * kKDim);
    auto tensorMGm = tla::MakeTensor(gmM, layoutM, Catlass::Arch::PositionGM{});
    using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<decltype(tensorMGm)>;
    CopyGmToL1A copyGmToL1A;
    copyGmToL1A(tensorL1A, tensorMGm);
  }

  template <typename TensorL1B, typename TensorL1A, typename LayoutH, typename LayoutM>
  __aicore__ inline void LoadHM0ToL1(
      TensorL1B const &tensorL1B, TensorL1A const &tensorL1A0, LayoutH const &layoutH,
      LayoutM const &layoutM, uint64_t h, uint32_t mBank, int32_t l1Event) {
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1Event);
    LoadHToL1(tensorL1B, layoutH, h);
    LoadATileToL1(tensorL1A0, layoutM, h, 0U, mBank);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1Event);
  }

  template <typename TensorL1A, typename LayoutM>
  __aicore__ inline void IssueM1ToL1(
      TensorL1A const &tensorL1A1, LayoutM const &layoutM, uint64_t h, uint32_t mBank, int32_t m1Event) {
    LoadATileToL1(tensorL1A1, layoutM, h, kTileM, mBank);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(m1Event);
  }

  template <typename TensorL1A, typename TensorL1B>
  __aicore__ inline void LoadABToL0(
      CopyL1ToL0A &copyL1ToL0A, CopyL1ToL0B &copyL1ToL0B,
      AscendC::LocalTensor<CubeT> &l0A, AscendC::LocalTensor<CubeT> &l0B,
      TensorL1A const &tensorL1A, TensorL1B const &tensorL1B, uint32_t k0, uint32_t slot) {
    auto layoutL0A = tla::MakeLayout<CubeT, LayoutTagL0A>(kTileM, kTileM);
    auto layoutL0B = tla::MakeLayout<CubeT, LayoutTagL0B>(kTileM, kVDim);
    auto tensorL0A = tla::MakeTensor(l0A[slot * kL0ATileElems], layoutL0A, Catlass::Arch::PositionL0A{});
    auto tensorL0B = tla::MakeTensor(l0B[slot * kL0BTileElems], layoutL0B, Catlass::Arch::PositionL0B{});
    auto tileA = tla::GetTile(tensorL1A, tla::MakeCoord(0, k0), tla::MakeShape(kTileM, kTileM));
    auto tileB = tla::GetTile(tensorL1B, tla::MakeCoord(k0, 0), tla::MakeShape(kTileM, kVDim));
    const int32_t evA = slot ? kEventL0A1 : kEventL0A0;
    const int32_t evB = slot ? kEventL0B1 : kEventL0B0;
    const int32_t evM = slot ? kEventMte1M1 : kEventMte1M0;
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evA);
    copyL1ToL0A(tensorL0A, tileA);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evB);
    copyL1ToL0B(tensorL0B, tileB);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(evM);
  }

  template <typename TensorL1A, typename TensorL1B, typename TensorL0C>
  __aicore__ inline void MmadKSplit(
      CopyL1ToL0A &copyL1ToL0A, CopyL1ToL0B &copyL1ToL0B, TileMmad &tileMmad,
      AscendC::LocalTensor<CubeT> &l0A, AscendC::LocalTensor<CubeT> &l0B,
      TensorL1A const &tensorL1A, TensorL1B const &tensorL1B, TensorL0C const &tensorL0C,
      bool releaseL1, int32_t l0cEvent, int32_t l1Event) {
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cEvent);
    LoadABToL0(copyL1ToL0A, copyL1ToL0B, l0A, l0B, tensorL1A, tensorL1B, 0U, 0U);
    for (uint32_t k0 = 0U; k0 < kKDim; k0 += kTileM) {
      const uint32_t slot = (k0 / kTileM) & 1U;
      const bool lastK = (k0 + kTileM >= kKDim);
      if (!lastK) {
        LoadABToL0(copyL1ToL0A, copyL1ToL0B, l0A, l0B, tensorL1A, tensorL1B, k0 + kTileM, slot ^ 1U);
      }
      const int32_t evM = slot ? kEventMte1M1 : kEventMte1M0;
      const int32_t evA = slot ? kEventL0A1 : kEventL0A0;
      const int32_t evB = slot ? kEventL0B1 : kEventL0B0;
      AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(evM);
      if (lastK && releaseL1) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1Event);
      }
      auto layoutL0A = tla::MakeLayout<CubeT, LayoutTagL0A>(kTileM, kTileM);
      auto layoutL0B = tla::MakeLayout<CubeT, LayoutTagL0B>(kTileM, kVDim);
      auto tensorL0A = tla::MakeTensor(l0A[slot * kL0ATileElems], layoutL0A, Catlass::Arch::PositionL0A{});
      auto tensorL0B = tla::MakeTensor(l0B[slot * kL0BTileElems], layoutL0B, Catlass::Arch::PositionL0B{});
      const uint8_t unitFlag = lastK ? static_cast<uint8_t>(0b11) : static_cast<uint8_t>(0b10);
      tileMmad(tensorL0C, tensorL0A, tensorL0B, kTileM, kVDim, kTileM, k0 == 0U, unitFlag);
      AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evA);
      AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evB);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cEvent);
  }

  template <typename TensorL0C>
  __aicore__ inline void DrainCopyC(TensorL0C const &tensorL0C, uint64_t h, int64_t tile, int32_t l0cEvent) {
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cEvent);
    if (tile == 0) {
      CubeWaitCUbFree(h);
    }
    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params;
    params.nSize = kVDim;
    params.mSize = kTileM;
    params.srcStride = tla::get<1, 1>(tensorL0C.stride()) / tla::get<0, 0>(tensorL0C.stride());
    params.dstStride = kVDim;
    params.quantPre = Catlass::Gemm::Tile::CopyL0CToDstQuantMode<
        ArchTag, AccT, float, Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT>::VALUE;
    params.reluEn = false;
    params.unitFlag = 0b11;
    params.dualDstCtl = 0;
    params.subBlockId = static_cast<uint8_t>(h & 1U);
    auto srcOffset = tensorL0C.layout()(tensorL0C.coord());
    AscendC::Fixpipe<float, float, kCfgRowMajorUb>(
        ubC_[static_cast<uint32_t>(tile) * kCTileElems],
        tensorL0C.data()[srcOffset],
        params);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cEvent);
  }

  GM_ADDR scratch_ = nullptr;
  AscendC::LocalTensor<float> ubC_;
  uint64_t hv_ = 1ULL;
  int64_t n_ = 1;
};

#else  // !__DAV_CUBE__

template <typename DstT>
class Kda950CpMergeVector {
 public:
  __aicore__ inline void Run(
      GM_ADDR agHm, GM_ADDR scratch, GM_ADDR outState,
      uint64_t hv, int64_t rank, int64_t n, uint32_t seqNum,
      bool forward, bool hasActiveOut,
      uint32_t logicalCore, uint32_t logicalCount, GM_ADDR suffixState = nullptr) {
    using namespace AscendC;
    if (n <= 0 || hv == 0ULL || logicalCount == 0U || logicalCore >= logicalCount) {
      return;
    }
    hv_ = hv;
    rank_ = rank;
    n_ = n;
    seqNum_ = (seqNum > 0U) ? seqNum : 1U;
    forward_ = forward;
    hasActiveOut_ = hasActiveOut;

    agHmTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(agHm));
    scratchTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch));
    outTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ DstT *>(outState));
    suffixState_ = reinterpret_cast<__gm__ float *>(suffixState);
    agHmTensor_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    scratchTensor_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    outTensor_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    TPipe pipe;
    pipe_ = &pipe;
    // fp32Buf_ MUST be allocated first at UB offset 0 to match Cube Direct Fixpipe ubC_!
    pipe_->InitBuffer(fp32Buf_, kKvElems * sizeof(float));
    pipe_->InitBuffer(hmmBuf_, kKvElems * sizeof(float));
    pipe_->InitBuffer(bf16Buf_, kKvElems * sizeof(bfloat16_t));
    mte2ToV_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
    vToMte3_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
    mte3ToMte2_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
    if constexpr (std::is_same<DstT, bfloat16_t>::value) {
      mte3ToV_ = pipe_->AllocEventID<HardEvent::MTE3_V>();
    }

    const uint32_t subIdx = GetSubBlockIdx();
    uint64_t hBegin = 0ULL;
    uint64_t hEnd = 0ULL;
    CoreTaskRange(logicalCore, logicalCount, hv_, hBegin, hEnd);

    if (n_ <= 1) {
      for (uint64_t h = hBegin; h < hEnd; ++h) {
        if ((h & 1ULL) != subIdx) {
          continue;
        }
        LoadHeFp32(SrcRank(rank_, n_, 0, forward_), h);
        StoreUserH(h);
      }
      PipeBarrier<PIPE_ALL>();
      ReleaseEvents();
      pipe.Destroy();
      return;
    }

    bool ownsHead = false;
    for (uint64_t h = hBegin; h < hEnd; ++h) {
      if ((h & 1ULL) == subIdx) {
        ownsHead = true;
        break;
      }
    }
    for (uint64_t h = hBegin; h < hEnd; ++h) {
      if ((h & 1ULL) != subIdx) {
        continue;
      }
      LoadHeFp32(SrcRank(rank_, n_, 0, forward_), h);
      StoreScratchH(h);
      StoreScratchM(SrcRank(rank_, n_, 1, forward_), h, 0U);
      VecSetVc(subIdx);
    }
    if (ownsHead) {
      VecSetCUbFree(subIdx);
    }

    for (int64_t i = 1; i < n_; ++i) {
      for (uint64_t h = hBegin; h < hEnd; ++h) {
        if ((h & 1ULL) != subIdx) {
          continue;
        }
        LoadHeToHmm(SrcRank(rank_, n_, i, forward_), h);
        VecWaitCv0(subIdx);
        {
          LocalTensor<float> acc = fp32Buf_.Get<float>();
          LocalTensor<float> he = hmmBuf_.Get<float>();
          Add(acc, acc, he, kCTileElems);
          PipeBarrier<PIPE_V>();
        }
        VecWaitCv1(subIdx);
        {
          LocalTensor<float> acc = fp32Buf_.Get<float>()[kCTileElems];
          LocalTensor<float> he = hmmBuf_.Get<float>()[kCTileElems];
          Add(acc, acc, he, kCTileElems);
          PipeBarrier<PIPE_V>();
        }
        if (i + 1 >= n_) {
          StoreUserH(h);
        } else {
          StoreScratchH(h);
          StoreScratchM(SrcRank(rank_, n_, i + 1, forward_), h, static_cast<uint32_t>(i & 1));
          VecSetVc(subIdx);
        }
        // Maintain exact 1:1 CubeWaitCUbFree / VecSetCUbFree balance (zero stray flags!)
        const bool isLastOwned = (i + 1 >= n_) && (h + 2ULL >= hEnd);
        if (!isLastOwned) {
          VecSetCUbFree(subIdx);
        }
      }
    }
    PipeBarrier<PIPE_ALL>();
    ReleaseEvents();
    pipe.Destroy();
  }

 private:
  __aicore__ inline void ReleaseEvents() {
    pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(mte2ToV_);
    pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(vToMte3_);
    pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2_);
    if constexpr (std::is_same<DstT, bfloat16_t>::value) {
      pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(mte3ToV_);
    }
  }

  __aicore__ inline void CopyStridedToUb(
      AscendC::LocalTensor<float> dst, int64_t srcRank, uint64_t h, uint32_t col) {
    using namespace AscendC;
    const uint64_t base = AgHmHeadOffset(srcRank, hv_, h) + col;
    DataCopyExtParams params;
    params.blockCount = static_cast<uint16_t>(kKDim);
    params.blockLen = static_cast<uint32_t>(kVDim * sizeof(float));
    params.srcStride = static_cast<uint32_t>((kRowStride - kVDim) * sizeof(float));
    params.dstStride = 0U;
    DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
    DataCopyPad(dst, agHmTensor_[base], params, pad);
  }

  __aicore__ inline void LoadHeFp32(int64_t srcRank, uint64_t h) {
    using namespace AscendC;
    // The first contributing rank has a zero input, so it sends tightly
    // packed B only. Other ranks retain the interleaved [B | M] layout.
    const uint64_t base = AgHmHeadOffset(srcRank, hv_, 0ULL) + h * kKvElems;
    DataCopy(fp32Buf_.Get<float>(), agHmTensor_[base], kKvElems);
    SetFlag<HardEvent::MTE2_V>(mte2ToV_);
    WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
  }

  __aicore__ inline void LoadHeToHmm(int64_t srcRank, uint64_t h) {
    using namespace AscendC;
    CopyStridedToUb(hmmBuf_.Get<float>(), srcRank, h, 0U);
    SetFlag<HardEvent::MTE2_V>(mte2ToV_);
    WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
  }

  __aicore__ inline void StoreScratchH(uint64_t h) {
    using namespace AscendC;
    SetFlag<HardEvent::V_MTE3>(vToMte3_);
    WaitFlag<HardEvent::V_MTE3>(vToMte3_);
    DataCopy(scratchTensor_[ScratchHElemOff(h)], fp32Buf_.Get<float>(), kKvElems);
    SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
    WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
  }

  __aicore__ inline void StoreScratchM(int64_t srcRank, uint64_t h, uint32_t mBank) {
    using namespace AscendC;
    LocalTensor<float> dst = hmmBuf_.Get<float>();
    CopyStridedToUb(dst, srcRank, h, kVDim);
    SetFlag<HardEvent::MTE2_V>(mte2ToV_);
    WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
    SetFlag<HardEvent::V_MTE3>(vToMte3_);
    WaitFlag<HardEvent::V_MTE3>(vToMte3_);
    DataCopy(scratchTensor_[ScratchMElemOff(hv_, h, mBank)], dst, kKkElems);
    SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
    WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
  }

  __aicore__ inline void StoreUserH(uint64_t h) {
    using namespace AscendC;
    LocalTensor<float> hFp32 = fp32Buf_.Get<float>();
    if constexpr (std::is_same<DstT, float>::value) {
      // Forward: FP32 [seqNum, hv, 128, 128]; seg 0 gets hFp32 if hasActiveOut_, segs 1.. = 0
      if (hasActiveOut_) {
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        DataCopy(outTensor_[h * kKvElems], hFp32, kKvElems);
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
      }
      const uint32_t zeroStart = hasActiveOut_ ? 1U : 0U;
      if (zeroStart < seqNum_) {
        LocalTensor<float> zBuf = hmmBuf_.Get<float>();
        Duplicate(zBuf, 0.0f, kKvElems);
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        for (uint32_t seg = zeroStart; seg < seqNum_; ++seg) {
          DataCopy(outTensor_[(static_cast<uint64_t>(seg) * hv_ + h) * kKvElems], zBuf, kKvElems);
        }
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
      }
    } else {
      // Backward: BF16 [seqNum, hv, 128, 128]; seg seqNum-1 gets bf16(hFp32) if hasActiveOut_, segs 0.. = 0
      LocalTensor<bfloat16_t> bDst = bf16Buf_.Get<bfloat16_t>();
      if (hasActiveOut_) {
        Cast(bDst, hFp32, RoundMode::CAST_RINT, kKvElems);
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        const uint64_t off = (static_cast<uint64_t>(seqNum_ - 1U) * hv_ + h) * kKvElems;
        DataCopy(outTensor_[off], bDst, kKvElems);
        if (suffixState_ != nullptr) {
          GlobalTensor<float> suffix;
          suffix.SetGlobalBuffer(suffixState_ + h * kKvElems, kKvElems);
          DataCopy(suffix, hFp32, kKvElems);
        }
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
      }
      const uint32_t zeroEnd = hasActiveOut_ ? (seqNum_ - 1U) : seqNum_;
      if (zeroEnd > 0U) {
        // MTE3_MTE2 orders the next load. The vector clear also reuses the
        // source of the active segment's store and must wait for its read.
        if (hasActiveOut_) {
          SetFlag<HardEvent::MTE3_V>(mte3ToV_);
          WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
        }
        Duplicate(bDst, static_cast<bfloat16_t>(0), kKvElems);
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        for (uint32_t seg = 0U; seg < zeroEnd; ++seg) {
          DataCopy(outTensor_[(static_cast<uint64_t>(seg) * hv_ + h) * kKvElems], bDst, kKvElems);
        }
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
      }
    }
  }

  AscendC::TPipe *pipe_ = nullptr;
  AscendC::GlobalTensor<float> agHmTensor_;
  AscendC::GlobalTensor<float> scratchTensor_;
  AscendC::GlobalTensor<DstT> outTensor_;
  __gm__ float *suffixState_ = nullptr;
  AscendC::TBuf<AscendC::TPosition::VECCALC> fp32Buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> hmmBuf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bf16Buf_;
  int32_t mte2ToV_ = 0;
  int32_t vToMte3_ = 0;
  int32_t mte3ToMte2_ = 0;
  int32_t mte3ToV_ = 0;
  uint64_t hv_ = 1ULL;
  int64_t rank_ = 0;
  int64_t n_ = 1;
  uint32_t seqNum_ = 1U;
  bool forward_ = true;
  bool hasActiveOut_ = true;
};
#endif  // __DAV_CUBE__

}  // namespace CpMergeDetail

static __aicore__ __attribute__((noinline)) void RunKda950CpDirectMergeMix(
    GM_ADDR commRecv, GM_ADDR workspace, GM_ADDR outState, GM_ADDR suffixState,
    const Kda950CpShmemTiling &t, bool isBwd, bool hasActiveOut,
    uint32_t logicalCore, uint32_t logicalCount) {
  const int64_t n = isBwd
      ? static_cast<int64_t>(t.cpSize - 1U - t.cpRank)
      : static_cast<int64_t>(t.cpRank);
  if (n <= 0 || t.totalHeads == 0U) {
    return;
  }
#ifdef __DAV_CUBE__
  (void)commRecv;
  (void)outState;
  (void)isBwd;
  (void)hasActiveOut;
  CpMergeDetail::Kda950CpMergeCube cube;
  cube.Run(workspace, static_cast<uint64_t>(t.totalHeads), n, logicalCore, logicalCount);
#else
  const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
  const uint64_t bankOff = CpRecvBankBase(cl, isBwd, t.gen);
  GM_ADDR agHm = commRecv + bankOff + cl.bankRoundsOff;
  if (!isBwd) {
    CpMergeDetail::Kda950CpMergeVector<float> vec;
    vec.Run(agHm, workspace, outState,
            static_cast<uint64_t>(t.totalHeads), static_cast<int64_t>(t.cpRank), n,
            t.seqNum, true, hasActiveOut, logicalCore, logicalCount);
  } else {
    CpMergeDetail::Kda950CpMergeVector<bfloat16_t> vec;
    vec.Run(agHm, workspace, outState,
            static_cast<uint64_t>(t.totalHeads), static_cast<int64_t>(t.cpRank), n,
            t.seqNum, false, hasActiveOut, logicalCore, logicalCount, suffixState);
  }
#endif
}

}  // namespace MulticoreKda950

#endif  // __NPU_ARCH__ == 3510
#endif  // HYPER_MULTICORE_KDA950_CP_MERGE_H_
