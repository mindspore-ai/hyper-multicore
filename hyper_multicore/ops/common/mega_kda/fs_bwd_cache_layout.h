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

// Byte offsets inside bwd_cache (FS_INVALID_OFFSET = not stored in bwd_cache).
// Note: u is NEVER needed by backward (P4/P5/P6 do not read u; P7 writes u only as unused scratch).
// akk IS needed by P6 and P7, so akk is stored in both RECOMPUTE and SAVE modes.
struct FsBwdCacheLayout {
  uint64_t qNormOff;    // [H, S, 128] BF16
  uint64_t kNormOff;    // [H, S, 128] BF16
  uint64_t vConvOff;    // [H, S, 128] BF16
  uint64_t qRstdOff;    // [H, S] FP32
  uint64_t kRstdOff;    // [H, S] FP32
  uint64_t gHmOff;      // [H, S, 128] BF16
  uint64_t betaEffOff;  // [H, S] FP32
  uint64_t aqkOff;      // [H, S, 64] BF16
  uint64_t akkOff;      // [H, S, 64] BF16
  uint64_t hOff;        // [totalChunks, H, 128, 128] BF16
  uint64_t vNewOff;     // [H, S, 128] BF16
  uint64_t oAttnOff;    // [H, S, 128] BF16
  uint64_t oRstdOff;    // [H, S] FP32
  // Save-mode only (FS_INVALID_OFFSET in recompute mode):
  uint64_t gkOff;       // [H, S, 128] FP32
  uint64_t wOff;        // [H, S, 128] BF16
  uint64_t qgOff;       // [H, S, 128] BF16
  uint64_t kgOff;       // [H, S, 128] BF16
  uint64_t totalBytes;
};

HMC_FS_HD FsBwdCacheLayout ComputeFsBwdCacheLayout(
    uint32_t S, uint32_t H, uint32_t totalChunks, uint32_t saveMode) {
  FsBwdCacheLayout l{
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET, FS_INVALID_OFFSET,
      FS_INVALID_OFFSET, FS_INVALID_OFFSET, 0ULL};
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
  l.totalBytes = off;
  return l;
}

// Byte offsets inside forward transient user workspace.
struct FsFwdWorkspaceLayout {
  uint64_t betaHmOff;      // [H, S] BF16 (transient between ShortConv+Repack and P1)
  uint64_t uOff;           // [H, S, 128] BF16 (always transient between P1 and P2)
  uint64_t qgScaledOff;    // [H, S, 128] BF16 (transient between P1 and P3)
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
  // Per-core kernel scratch (reused across sequential P1 / P2 stages; P3 uses 0 bytes):
  uint64_t coreScratchOff;
  uint64_t coreScratchBytes;
  uint64_t totalBytes;
};

HMC_FS_HD FsFwdWorkspaceLayout ComputeFsFwdWorkspaceLayout(
    uint32_t S, uint32_t H, uint32_t totalChunks, uint32_t saveMode, uint32_t numCores) {
  FsFwdWorkspaceLayout w{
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
  w.betaHmOff = off; off += b1Bf16;
  w.uOff = off;      off += b128Bf16;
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

  const uint64_t p1Bytes = FsAlignUp(static_cast<uint64_t>(numCores) * P1_CORE_WORKSPACE_BYTES);
  const uint64_t p2Bytes = FsAlignUp(ComputeP2Workspace(numCores).totalBytes);
  w.coreScratchOff = off;
  w.coreScratchBytes = (p1Bytes > p2Bytes) ? p1Bytes : p2Bytes;
  off += w.coreScratchBytes;
  w.totalBytes = off;
  return w;
}

// Byte offsets inside backward transient user workspace.
struct FsBwdWorkspaceLayout {
  uint64_t dOAttnOff;        // [H, S, 128] BF16 (GatedRMSNormBwd -> P4 & P5)
  uint64_t dNormWPartialOff; // [FS_MAX_AIV_WORKERS, 128] FP32 (GatedRMSNormBwd -> ParamReduce)
  uint64_t dAqkOff;          // [H, S, 64] FP32 (P4 -> P6)
  uint64_t dvLocalOff;       // [H, S, 128] BF16 (P4 -> P5)
  uint64_t dqRawOff;         // [H, S, 128] FP32 (P4 -> P6)
  uint64_t dhOff;            // [totalChunks, H, 128, 128] BF16 (P5 -> P6)
  uint64_t dvScanOff;        // [H, S, 128] BF16 (P5 -> P6)
  uint64_t dqHmOff;          // [H, S, 128] BF16 (P6 -> ShortConvL2NormBwd; also unused P7 u sink)
  uint64_t dkHmOff;          // [H, S, 128] BF16 (P6 -> ShortConvL2NormBwd)
  uint64_t dvHmOff;          // [H, S, 128] BF16 (P6 -> ShortConvL2NormBwd)
  // Recompute-only (FS_INVALID_OFFSET in save mode):
  uint64_t gkOff;            // [H, S, 128] FP32 (P7 -> P5 & P6)
  uint64_t wOff;             // [H, S, 128] BF16 (P7 -> P5)
  uint64_t qgOff;            // [H, S, 128] BF16 (P7 -> P5)
  uint64_t kgOff;            // [H, S, 128] BF16 (P7 -> P5)
  // Per-core kernel scratch (reused across sequential P7 / P4 / P5 / P6 stages):
  uint64_t coreScratchOff;
  uint64_t p6PartialRelOff;  // relative to coreScratchOff: usedCoreNum * P6_CORE_WORKSPACE_BYTES
  uint64_t coreScratchBytes;
  uint64_t totalBytes;
};

HMC_FS_HD FsBwdWorkspaceLayout ComputeFsBwdWorkspaceLayout(
    uint32_t S, uint32_t H, uint32_t totalChunks, uint32_t saveMode, uint32_t numCores) {
  FsBwdWorkspaceLayout w{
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
