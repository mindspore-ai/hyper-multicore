/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef HYPER_MULTICORE_COMMON_MEGA_KDA_FS_TILING_H_
#define HYPER_MULTICORE_COMMON_MEGA_KDA_FS_TILING_H_

#include <cstdint>

namespace MulticoreKdaFs {

// Fixed-size 96-byte POD record placed in GM kda_tiling_table (128B-aligned slots).
// Indexed by TaskDesc::tiling_data_offset (in bytes).
struct KdaFsSubtaskRecord {
  uint32_t opKind;               // 0=FwdPrepare, 1=FwdH, 2=FwdFinalize, 3=AivSimLoad, 4=ShortConv+Repack, 5=GatedRmsNorm
  uint32_t headOffset;           // head-group start head index
  uint32_t headCount;            // number of heads in this head-group
  uint32_t totalHeads;           // total heads across full layer (stride for 5D state h)
  uint64_t workspaceByteOffset;  // isolated workspace byte offset inside coreScratch
  uint32_t seqLen;               // T (dense seqLen or packed total tokens)
  uint32_t batch;                // B (1 for packed NTD)
  uint32_t seqNum;               // number of varlen sequences
  uint32_t totalChunks;          // chunks per seq (dense) or total varlen chunks
  uint32_t isVarLen;             // 0=dense BNSD, 1=varlen NTD
  uint32_t outputMode;           // 0=None/Infer, 1=Recompute, 2=Save, 3=Forward
  uint32_t useExp2;              // 1=exp2 domain
  uint32_t hasDtBias;            // 1=dt_bias present
  float lowerBound;              // safe_gate lower bound (e.g. -5.0f)
  float scale;                   // attention scale (1/sqrt(128))
  float epsilon;                 // norm eps (1e-6f for QK L2Norm / RMSNorm)
  uint32_t aivElems;             // element count for AIV sim load (Phase 1)
  uint32_t flags;                // bit0=betaSigmoid, bit1=useInitState, bit2=storeFinalState, bit3=hasConvState, bit4=storeFinalConv
  uint32_t saveMode;             // 0=Infer, 1=Recompute, 2=Save
  float normEps;                 // GatedRMSNorm eps (e.g. 1e-5f or 1e-6f)
  uint32_t reserved[3];
};

static_assert(sizeof(KdaFsSubtaskRecord) == 96, "KdaFsSubtaskRecord must remain 96 bytes.");

constexpr uint32_t KDA_FS_SUBTASK_STRIDE_BYTES = 128U;  // 2 cache lines

constexpr uint32_t KDA_FS_FLAG_BETA_SIGMOID    = 1U << 0;
constexpr uint32_t KDA_FS_FLAG_USE_INIT_STATE  = 1U << 1;
constexpr uint32_t KDA_FS_FLAG_STORE_FINAL_ST  = 1U << 2;
constexpr uint32_t KDA_FS_FLAG_HAS_CONV_STATE  = 1U << 3;
constexpr uint32_t KDA_FS_FLAG_STORE_FINAL_CV  = 1U << 4;
constexpr uint32_t KDA_FS_FLAG_HAS_DHT         = 1U << 5;
constexpr uint32_t KDA_FS_FLAG_STORE_DH0       = 1U << 6;

}  // namespace MulticoreKdaFs

#endif  // HYPER_MULTICORE_COMMON_MEGA_KDA_FS_TILING_H_
