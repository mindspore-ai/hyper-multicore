/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef HYPER_MULTICORE_COMMON_MEGA_KDA_FS_TILING_H_
#define HYPER_MULTICORE_COMMON_MEGA_KDA_FS_TILING_H_

#include <cstdint>

namespace MulticoreKdaFs {

// Fixed-size 96-byte POD record placed in GM kda_tiling_table (64B-aligned slots).
// Indexed by TaskDesc::tiling_data_offset (in bytes).
struct KdaFsSubtaskRecord {
  uint32_t opKind;               // 0=FwdPrepare, 1=FwdH, 2=FwdFinalize, 3=AivSimLoad
  uint32_t headOffset;           // head-group start head index
  uint32_t headCount;            // number of heads in this head-group
  uint32_t totalHeads;           // total heads across full layer (stride for 5D state h)
  uint64_t workspaceByteOffset;  // isolated workspace byte offset inside userWorkspace
  uint32_t seqLen;               // T (dense seqLen or packed total tokens)
  uint32_t batch;                // B (1 for packed NTD)
  uint32_t seqNum;               // number of varlen sequences
  uint32_t totalChunks;          // chunks per seq (dense) or total varlen chunks
  uint32_t isVarLen;             // 0=dense BNSD, 1=varlen NTD
  uint32_t outputMode;           // 0=None, 1=Recompute, 2=Save, 3=Forward
  uint32_t useExp2;              // 1=exp2 domain
  uint32_t hasDtBias;            // 1=dt_bias present
  float lowerBound;              // safe_gate lower bound (e.g. -5.0f)
  float scale;                   // attention scale (1/sqrt(128))
  float epsilon;                 // 1e-6f
  uint32_t aivElems;             // element count for AIV concurrent load
  uint32_t reserved[6];
};

static_assert(sizeof(KdaFsSubtaskRecord) == 96, "KdaFsSubtaskRecord must remain 96 bytes.");

constexpr uint32_t KDA_FS_SUBTASK_STRIDE_BYTES = 128U;  // 2 cache lines

}  // namespace MulticoreKdaFs

#endif  // HYPER_MULTICORE_COMMON_MEGA_KDA_FS_TILING_H_
