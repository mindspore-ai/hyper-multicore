/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef HYPER_MULTICORE_COMMON_MEGA_KDA_FS_BWD_CACHE_LAYOUT_H_
#define HYPER_MULTICORE_COMMON_MEGA_KDA_FS_BWD_CACHE_LAYOUT_H_

#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__DAV_C220__) || defined(__NPU_ARCH__)
#define HMC_FS_HD __aicore__ inline constexpr
#else
#define HMC_FS_HD inline constexpr
#endif

namespace MulticoreKdaFs {

constexpr uint32_t FS_SAVE_MODE_INFER = 0U;      // No bwd_cache persisted; all intermediates in workspace
constexpr uint32_t FS_SAVE_MODE_RECOMPUTE = 1U;  // Minimal bwd_cache (saves akk, drops gk/w/qg/kg); P7 recomputes in bwd
constexpr uint32_t FS_SAVE_MODE_SAVE = 2U;       // Full bwd_cache (saves gk/w/qg/kg); skips P7 in bwd

constexpr uint64_t FS_ALIGN_BYTES = 512ULL;
constexpr uint64_t P1_CORE_WORKSPACE_BYTES = 0x98000ULL;    // 608 KiB per logical core
constexpr uint64_t P4_CORE_WORKSPACE_BYTES = 65536ULL;      // 64 KiB per logical core
constexpr uint64_t P5_CORE_WORKSPACE_BYTES = 8ULL * 81920ULL * 2ULL;  // 1280 KiB per logical core
constexpr uint64_t P6_CORE_WORKSPACE_BYTES = 2ULL * 1024ULL * 1024ULL;  // 2 MiB per logical core
constexpr uint64_t P6_PARTIAL_FLOATS = 136ULL;
constexpr uint64_t P7_CORE_WORKSPACE_BYTES = 262144ULL;     // 256 KiB per logical core
constexpr uint64_t FS_MAX_AIV_WORKERS = 64ULL;

// CP SHMEM constants (supports up to CP=32; 5 scan rounds + 1 final shift + 1 conv halo + signals)
constexpr uint32_t FS_CP_MAX_SCAN_ROUNDS = 5U;
constexpr uint64_t FS_CP_SIG_STRIDE_INTS = 16ULL;  // 64B cache-line aligned signals
constexpr uint64_t FS_CP_SIG_COUNT = 64ULL;        // 64 cache-line-aligned int32 slots (4 KiB)

HMC_FS_HD uint64_t FsAlignUp(uint64_t bytes, uint64_t align = FS_ALIGN_BYTES) {
  return (bytes + align - 1ULL) & ~(align - 1ULL);
}

// Compute P2 (chunk_fwd_h, arch22, KEY_GK, STATE_FP32) scratch offsets & total bytes for logicalCores.
struct P2WorkspaceLayout {
  uint64_t vOffset;
  uint64_t vUpdateOffset;
  uint64_t kDecayOffset;
  uint64_t hOffset;
  uint64_t totalBytes;
};

HMC_FS_HD P2WorkspaceLayout ComputeP2Workspace(uint32_t logicalCores) {
  constexpr uint64_t kSlots = 4ULL;
  constexpr uint64_t kChunk = 64ULL;
  constexpr uint64_t kDim = 128ULL;
  const uint64_t c = static_cast<uint64_t>(logicalCores);
  uint64_t off = 0ULL;
  const uint64_t vOff = off;
  off += FsAlignUp(c * kSlots * kChunk * kDim * 4ULL);      // FP32 P [64, 128]
  const uint64_t vuOff = off;
  off += FsAlignUp(c * kSlots * kChunk * kDim * 2ULL);      // BF16 v_update [64, 128]
  const uint64_t kdOff = off;
  off += FsAlignUp(c * kSlots * kDim * kDim * 4ULL);        // FP32 k_decay [128, 128]
  const uint64_t hOff = off;
  off += FsAlignUp(c * kSlots * kDim * kDim * 4ULL);        // FP32 h_scratch [128, 128]
  return {vOff, vuOff, kdOff, hOff, off};
}

constexpr uint64_t FS_INVALID_OFFSET = ~0ULL;

// Symmetric SHMEM comm_send_buf & comm_recv_buf layout for CP > 1.
struct FsCpCommLayout {
  // Inside comm_send_buf (uint8):
  uint64_t sendMOff;        // [H, 128, 128] FP32
  uint64_t sendBOff;        // [H, 128, 128] FP32
  uint64_t sendHaloOff;     // max([H,3,3,128] BF16, [3,H,3,128] FP32)
  uint64_t sendParamOff;    // packed FP32 param grads (aligned to 384 floats)
  uint64_t sendTotalBytes;
  // Inside comm_recv_buf (uint8):
  uint64_t recvRoundStride; // 2 * [H, 128, 128] FP32 (aligned)
  uint64_t recvRoundsOff;   // FS_CP_MAX_SCAN_ROUNDS * recvRoundStride
  uint64_t recvShiftBOff;   // [H, 128, 128] FP32 (final exclusive shift)
  uint64_t recvHaloOff;     // max([H,3,3,128] BF16, [3,H,3,128] FP32)
  uint64_t recvParamOff;    // FS_CP_MAX_SCAN_ROUNDS * paramBufBytes
  uint64_t recvSigOff;      // per-head/per-worker cache-line signals
  uint64_t recvTotalBytes;
  uint64_t stateMatBytes;   // H * 128 * 128 * 4B
  uint64_t paramFloats;     // padded float count for 6 param grads
  uint64_t paramBufBytes;   // FsAlignUp(paramFloats * 4)
};

HMC_FS_HD FsCpCommLayout ComputeFsCpCommLayout(uint32_t H) {
  const uint64_t matBytes = FsAlignUp(static_cast<uint64_t>(H) * 128ULL * 128ULL * 4ULL);
  const uint64_t haloBytes = FsAlignUp(3ULL * static_cast<uint64_t>(H) * 3ULL * 128ULL * 4ULL);
  const uint64_t rawParamFloats = 3ULL * static_cast<uint64_t>(H) * 128ULL * 4ULL + static_cast<uint64_t>(H) + static_cast<uint64_t>(H) * 128ULL + 128ULL;
  const uint64_t paramFloats = ((rawParamFloats + 383ULL) / 384ULL) * 384ULL;
  const uint64_t paramBufBytes = FsAlignUp(paramFloats * 4ULL);
  const uint64_t sigCount = 64ULL + static_cast<uint64_t>(FS_CP_MAX_SCAN_ROUNDS + 1U) * 2ULL * static_cast<uint64_t>(H) + static_cast<uint64_t>(FS_CP_MAX_SCAN_ROUNDS) * FS_MAX_AIV_WORKERS;
  const uint64_t sigBytes = FsAlignUp(sigCount * FS_CP_SIG_STRIDE_INTS * 4ULL);

  FsCpCommLayout l{};
  l.stateMatBytes = matBytes;
  l.paramFloats = paramFloats;
  l.paramBufBytes = paramBufBytes;
  l.sendMOff = 0ULL;
  l.sendBOff = matBytes;
  l.sendHaloOff = 2ULL * matBytes;
  l.sendParamOff = l.sendHaloOff + haloBytes;
  l.sendTotalBytes = l.sendParamOff + paramBufBytes;

  l.recvRoundStride = 2ULL * matBytes;
  l.recvRoundsOff = 0ULL;
  l.recvShiftBOff = static_cast<uint64_t>(FS_CP_MAX_SCAN_ROUNDS) * l.recvRoundStride;
  l.recvHaloOff = l.recvShiftBOff + matBytes;
  l.recvParamOff = l.recvHaloOff + haloBytes;
  l.recvSigOff = l.recvParamOff + static_cast<uint64_t>(FS_CP_MAX_SCAN_ROUNDS) * paramBufBytes;
  l.recvTotalBytes = l.recvSigOff + sigBytes;
  return l;
}

// Byte offsets inside bwd_cache (FS_INVALID_OFFSET = not stored in bwd_cache).
struct FsBwdCacheLayout {
  uint64_t qNormOff;        // [H, S, 128] BF16
  uint64_t kNormOff;        // [H, S, 128] BF16
  uint64_t vConvOff;        // [H, S, 128] BF16
  uint64_t qRstdOff;        // [H, S] FP32
  uint64_t kRstdOff;        // [H, S] FP32
  uint64_t gHmOff;          // [H, S, 128] BF16
  uint64_t betaEffOff;      // [H, S] FP32
  uint64_t aqkOff;          // [H, S, 64] BF16
  uint64_t akkOff;          // [H, S, 64] BF16
  uint64_t hOff;            // [totalChunks, H, 128, 128] BF16
  uint64_t vNewOff;         // [H, S, 128] BF16
  uint64_t oAttnOff;        // [H, S, 128] BF16
  uint64_t oRstdOff;        // [H, S] FP32
  // Save-mode only (FS_INVALID_OFFSET in recompute mode):
  uint64_t gkOff;           // [H, S, 128] FP32
  uint64_t wOff;            // [H, S, 128] BF16
  uint64_t qgOff;           // [H, S, 128] BF16
  uint64_t kgOff;           // [H, S, 128] BF16
  // CP > 1 only (FS_INVALID_OFFSET when cpSize == 1):
  uint64_t cpTransMOff;     // [H, 128, 128] FP32 (saved forward M_r for backward SuffixSum)
  uint64_t cpConvStateOff;  // [H, 3, 3, 128] BF16 (saved incoming 3-token conv halo for backward dw_conv)
  uint64_t totalBytes;
};

HMC_FS_HD FsBwdCacheLayout ComputeFsBwdCacheLayout(
    uint32_t S, uint32_t H, uint32_t totalChunks, uint32_t saveMode, uint32_t cpSize = 1U) {
  FsBwdCacheLayout l{
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, 0ULL};
  if (saveMode == FS_SAVE_MODE_INFER) {
    return l;
  }
  const uint64_t hs = static_cast<uint64_t>(H) * S;
  const uint64_t b128Bf16 = FsAlignUp(hs * 128ULL * 2ULL);
  const uint64_t b128Fp32 = FsAlignUp(hs * 128ULL * 4ULL);
  const uint64_t b64Bf16 = FsAlignUp(hs * 64ULL * 2ULL);
  const uint64_t b1Fp32 = FsAlignUp(hs * 4ULL);
  const uint64_t bH = FsAlignUp(static_cast<uint64_t>(totalChunks) * H * 128ULL * 128ULL * 2ULL);

  uint64_t off = 0ULL;
  l.qNormOff = off;   off += b128Bf16;
  l.kNormOff = off;   off += b128Bf16;
  l.vConvOff = off;   off += b128Bf16;
  l.qRstdOff = off;   off += b1Fp32;
  l.kRstdOff = off;   off += b1Fp32;
  l.gHmOff = off;     off += b128Bf16;
  l.betaEffOff = off; off += b1Fp32;
  l.aqkOff = off;     off += b64Bf16;
  l.akkOff = off;     off += b64Bf16;
  l.hOff = off;       off += bH;
  l.vNewOff = off;    off += b128Bf16;
  l.oAttnOff = off;   off += b128Bf16;
  l.oRstdOff = off;   off += b1Fp32;

  if (saveMode == FS_SAVE_MODE_SAVE) {
    l.gkOff = off;  off += b128Fp32;
    l.wOff = off;   off += b128Bf16;
    l.qgOff = off;  off += b128Bf16;
    l.kgOff = off;  off += b128Bf16;
  }
  if (cpSize > 1U) {
    l.cpTransMOff = off;    off += FsAlignUp(static_cast<uint64_t>(H) * 128ULL * 128ULL * 4ULL);
    l.cpConvStateOff = off; off += FsAlignUp(static_cast<uint64_t>(H) * 3ULL * 3ULL * 128ULL * 2ULL);
  }
  l.totalBytes = off;
  return l;
}

// Byte offsets inside forward transient user workspace.
struct FsFwdWorkspaceLayout {
  uint64_t betaHmOff;
  uint64_t uOff;
  uint64_t qgScaledOff;
  // Transient buffers only allocated when NOT in bwd_cache:
  uint64_t qNormOff;
  uint64_t kNormOff;
  uint64_t vConvOff;
  uint64_t gHmOff;
  uint64_t betaEffOff;
  uint64_t aqkOff;
  uint64_t akkOff;
  uint64_t hOff;
  uint64_t vNewOff;
  uint64_t oAttnOff;
  uint64_t gkOff;
  uint64_t wOff;
  uint64_t qgOff;
  uint64_t kgOff;
  // CP > 1 transient buffers:
  uint64_t cpInitStateOff;   // [seqNum, H, 128, 128] FP32
  uint64_t cpFinalStateOff;  // [seqNum, H, 128, 128] FP32
  uint64_t cpConvStateOff;   // [H, 3, 3, 128] BF16 (when not in bwd_cache)
  uint64_t cpScanTmpOff;     // [2, H, 128, 128] FP32 (tmpB, tmpM)
  // Per-core kernel scratch (reused across sequential P1 / P2 / CP_TRANSITION stages):
  uint64_t coreScratchOff;
  uint64_t coreScratchBytes;
  uint64_t totalBytes;
};

HMC_FS_HD FsFwdWorkspaceLayout ComputeFsFwdWorkspaceLayout(
    uint32_t S, uint32_t H, uint32_t totalChunks, uint32_t saveMode, uint32_t numCores,
    uint32_t seqNum = 1U, uint32_t cpSize = 1U) {
  FsFwdWorkspaceLayout w{
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, 0ULL, 0ULL, 0ULL};
  const uint64_t hs = static_cast<uint64_t>(H) * S;
  const uint64_t b128Bf16 = FsAlignUp(hs * 128ULL * 2ULL);
  const uint64_t b128Fp32 = FsAlignUp(hs * 128ULL * 4ULL);
  const uint64_t b64Bf16 = FsAlignUp(hs * 64ULL * 2ULL);
  const uint64_t b1Bf16 = FsAlignUp(hs * 2ULL);
  const uint64_t b1Fp32 = FsAlignUp(hs * 4ULL);
  const uint64_t bH = FsAlignUp(static_cast<uint64_t>(totalChunks) * H * 128ULL * 128ULL * 2ULL);

  uint64_t off = 0ULL;
  w.betaHmOff = off;   off += b1Bf16;
  w.uOff = off;        off += b128Bf16;
  w.qgScaledOff = off; off += b128Bf16;

  if (saveMode == FS_SAVE_MODE_INFER) {
    w.qNormOff = off;   off += b128Bf16;
    w.kNormOff = off;   off += b128Bf16;
    w.vConvOff = off;   off += b128Bf16;
    w.gHmOff = off;     off += b128Bf16;
    w.betaEffOff = off; off += b1Fp32;
    w.aqkOff = off;     off += b64Bf16;
    w.akkOff = off;     off += b64Bf16;
    w.hOff = off;       off += bH;
    w.vNewOff = off;    off += b128Bf16;
    w.oAttnOff = off;   off += b128Bf16;
  }
  if (saveMode != FS_SAVE_MODE_SAVE) {
    w.gkOff = off;  off += b128Fp32;
    w.wOff = off;   off += b128Bf16;
    w.qgOff = off;  off += b128Bf16;
    w.kgOff = off;  off += b128Bf16;
  }
  if (cpSize > 1U) {
    const uint64_t bSeqState = FsAlignUp(static_cast<uint64_t>(seqNum) * H * 128ULL * 128ULL * 4ULL);
    const uint64_t bScanTmp = FsAlignUp(2ULL * H * 128ULL * 128ULL * 4ULL);
    w.cpInitStateOff = off;  off += bSeqState;
    w.cpFinalStateOff = off; off += bSeqState;
    if (saveMode == FS_SAVE_MODE_INFER) {
      w.cpConvStateOff = off; off += FsAlignUp(static_cast<uint64_t>(H) * 3ULL * 3ULL * 128ULL * 2ULL);
    }
    w.cpScanTmpOff = off; off += bScanTmp;
  }

  const uint64_t p1Bytes = FsAlignUp(static_cast<uint64_t>(numCores) * P1_CORE_WORKSPACE_BYTES);
  const uint64_t p2Bytes = FsAlignUp(ComputeP2Workspace(numCores).totalBytes);
  // CP transition scratch per core: wFp[64,128] + kgFp[64,128] + uFp[64,128] + dMFp[128,128] + expG[128] = 160.5 KiB -> align 256 KiB
  const uint64_t transBytes = FsAlignUp(static_cast<uint64_t>(numCores) * 524288ULL);
  uint64_t maxScratch = (p1Bytes > p2Bytes) ? p1Bytes : p2Bytes;
  if (cpSize > 1U && transBytes > maxScratch) maxScratch = transBytes;

  w.coreScratchOff = off;
  w.coreScratchBytes = maxScratch;
  off += maxScratch;
  w.totalBytes = off;
  return w;
}

// Byte offsets inside backward transient user workspace.
struct FsBwdWorkspaceLayout {
  uint64_t dOAttnOff;
  uint64_t dNormWPartialOff;
  uint64_t dAqkOff;
  uint64_t dvLocalOff;
  uint64_t dqRawOff;
  uint64_t dhOff;
  uint64_t dvScanOff;
  uint64_t dqHmOff;
  uint64_t dkHmOff;
  uint64_t dvHmOff;
  // Recompute-only:
  uint64_t gkOff;
  uint64_t wOff;
  uint64_t qgOff;
  uint64_t kgOff;
  // CP > 1 transient buffers:
  uint64_t cpDh0Off;       // [seqNum, H, 128, 128] BF16
  uint64_t cpDhtOff;       // [seqNum, H, 128, 128] BF16
  uint64_t cpScanTmpOff;   // [2, H, 128, 128] FP32 (tmpB, tmpM)
  uint64_t cpDzHaloOutOff; // [3, H, 3, 128] FP32
  // Per-core kernel scratch:
  uint64_t coreScratchOff;
  uint64_t p6PartialRelOff;
  uint64_t coreScratchBytes;
  uint64_t totalBytes;
};

HMC_FS_HD FsBwdWorkspaceLayout ComputeFsBwdWorkspaceLayout(
    uint32_t S, uint32_t H, uint32_t totalChunks, uint32_t saveMode, uint32_t numCores,
    uint32_t seqNum = 1U, uint32_t cpSize = 1U) {
  FsBwdWorkspaceLayout w{
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, 0ULL, 0ULL, 0ULL, 0ULL};
  const uint64_t hs = static_cast<uint64_t>(H) * S;
  const uint64_t b128Bf16 = FsAlignUp(hs * 128ULL * 2ULL);
  const uint64_t b128Fp32 = FsAlignUp(hs * 128ULL * 4ULL);
  const uint64_t b64Fp32 = FsAlignUp(hs * 64ULL * 4ULL);
  const uint64_t bDh = FsAlignUp(static_cast<uint64_t>(totalChunks) * H * 128ULL * 128ULL * 2ULL);
  const uint64_t bNormPart = FsAlignUp(FS_MAX_AIV_WORKERS * 128ULL * 4ULL);

  uint64_t off = 0ULL;
  w.dOAttnOff = off;        off += b128Bf16;
  w.dNormWPartialOff = off; off += bNormPart;
  w.dAqkOff = off;          off += b64Fp32;
  w.dvLocalOff = off;       off += b128Bf16;
  w.dqRawOff = off;         off += b128Fp32;
  w.dhOff = off;            off += bDh;
  w.dvScanOff = off;        off += b128Bf16;
  w.dqHmOff = off;          off += b128Bf16;
  w.dkHmOff = off;          off += b128Bf16;
  w.dvHmOff = off;          off += b128Bf16;

  if (saveMode == FS_SAVE_MODE_RECOMPUTE) {
    w.gkOff = off; off += b128Fp32;
    w.wOff = off;  off += b128Bf16;
    w.qgOff = off; off += b128Bf16;
    w.kgOff = off; off += b128Bf16;
  }
  if (cpSize > 1U) {
    const uint64_t bSeqStateBf16 = FsAlignUp(static_cast<uint64_t>(seqNum) * H * 128ULL * 128ULL * 2ULL);
    w.cpDh0Off = off;       off += bSeqStateBf16;
    w.cpDhtOff = off;       off += bSeqStateBf16;
    w.cpScanTmpOff = off;   off += FsAlignUp(2ULL * H * 128ULL * 128ULL * 4ULL);
    w.cpDzHaloOutOff = off; off += FsAlignUp(3ULL * H * 3ULL * 128ULL * 4ULL);
  }

  const uint64_t c = static_cast<uint64_t>(numCores);
  const uint64_t p4Bytes = FsAlignUp(c * P4_CORE_WORKSPACE_BYTES);
  const uint64_t p5Bytes = FsAlignUp(c * P5_CORE_WORKSPACE_BYTES);
  const uint64_t p6PartialRel = c * P6_CORE_WORKSPACE_BYTES;
  const uint64_t p6PartialBytes = static_cast<uint64_t>(totalChunks) * H * P6_PARTIAL_FLOATS * 4ULL;
  const uint64_t p6Bytes = FsAlignUp(p6PartialRel + p6PartialBytes);
  const uint64_t p7Bytes = FsAlignUp(c * P7_CORE_WORKSPACE_BYTES);

  uint64_t maxScratch = p4Bytes;
  if (p5Bytes > maxScratch) maxScratch = p5Bytes;
  if (p6Bytes > maxScratch) maxScratch = p6Bytes;
  if (p7Bytes > maxScratch) maxScratch = p7Bytes;

  w.coreScratchOff = off;
  w.p6PartialRelOff = p6PartialRel;
  w.coreScratchBytes = maxScratch;
  off += maxScratch;
  w.totalBytes = off;
  return w;
}

}  // namespace MulticoreKdaFs

#endif  // HYPER_MULTICORE_COMMON_MEGA_KDA_FS_BWD_CACHE_LAYOUT_H_
