// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_KDA950_LAUNCH_DESCRIPTOR_H_
#define HYPER_MULTICORE_KDA950_LAUNCH_DESCRIPTOR_H_

#include <cstddef>
#include <cstdint>

namespace MulticoreKda950 {

constexpr uint32_t KDA950_LAUNCH_MAGIC = 0x4B443935U;  // "KD95"
constexpr uint32_t KDA950_LAUNCH_VERSION = 3U;
constexpr uint32_t KDA950_BUFFER_LIMIT = 80U;
constexpr uint32_t KDA950_INVALID_BUF = 0xFFFFFFFFU;
constexpr uint32_t KDA950_SUBTASK_SLOT_BYTES = 512U;
constexpr uint32_t KDA950_A2_MAX_CORE_BOUNDS = 32U;

// Matches RuntimeStorageBounds at offset 0 for RuntimeStorageBoundsPolicy::GRAPH_OWNED.
struct Kda950LaunchDescriptor {
  uint64_t runtime_bytes;
  uint64_t event_bytes;
  uint64_t workspace_bytes;
  uint32_t magic;
  uint32_t version;
  uint32_t buffer_count;
  uint32_t cube_count;
  uint64_t buffer_bytes[KDA950_BUFFER_LIMIT];
};
static_assert(offsetof(Kda950LaunchDescriptor, runtime_bytes) == 0, "runtime_bytes must sit at offset 0");
static_assert(offsetof(Kda950LaunchDescriptor, event_bytes) == 8, "event_bytes must sit at offset 8");
static_assert(sizeof(Kda950LaunchDescriptor) == 680, "Kda950LaunchDescriptor size mismatch");

// 64B cache-line aligned (8 x 64B) self-contained subtask descriptor stored in buffers[0].
struct Kda950SubtaskRecord {
  uint32_t kind;               // TaskType
  uint32_t flags;              // op-specific flags
  uint32_t buf_idx[28];        // indices into buffers[]; KDA950_INVALID_BUF -> nullptr
  uint64_t extra_u64[6];       // workspaceByteOffset, headOffset, headStride, zeroElems, etc.
  uint8_t tiling_bytes[344];   // exact host-serialized tiling struct
};
static_assert(offsetof(Kda950SubtaskRecord, extra_u64) == 120, "extra_u64 must be 8B aligned");
static_assert(offsetof(Kda950SubtaskRecord, tiling_bytes) == 168, "tiling_bytes must be 8B aligned");
static_assert(sizeof(Kda950SubtaskRecord) == KDA950_SUBTASK_SLOT_BYTES, "Kda950SubtaskRecord size mismatch");

// Host-serialized tiling for A2 (chunk_fwd_h arch35, KEY_GK + FP32 state + balanced varlen bounds).
struct Kda950A2FwdHTiling {
  uint32_t batch;
  uint32_t seqlen;
  uint32_t kNumHead;
  uint32_t vNumHead;
  uint32_t kHeadDim;
  uint32_t vHeadDim;
  uint32_t chunkSize;
  uint32_t shapeBatch;
  uint32_t tokenBatch;
  uint32_t coreBoundCount;
  uint64_t vWorkspaceOffset;
  uint64_t vUpdateWorkspaceOffset;
  uint64_t kDecayWorkspaceOffset;
  uint64_t hWorkspaceOffset;
  uint32_t stateHeadOffset;
  uint32_t stateHeadStride;
  uint8_t useInitialState;
  uint8_t storeFinalState;
  uint8_t isVariedLen;
  uint8_t pad0;
  uint32_t pad1;
  int64_t coreTaskBounds[KDA950_A2_MAX_CORE_BOUNDS];
};
static_assert(offsetof(Kda950A2FwdHTiling, coreTaskBounds) == 88, "coreTaskBounds must be 8B aligned");
static_assert(sizeof(Kda950A2FwdHTiling) == sizeof(Kda950SubtaskRecord::tiling_bytes),
              "Kda950A2FwdHTiling size mismatch");

// Host-serialized tiling for zero-transpose token-major ShortConv1d(4-tap) + SiLU.
struct Kda950ShortConvTiling {
  uint32_t headOffset;
  uint32_t headCount;
  uint32_t totalHeads;
  uint32_t seqLen;
  uint32_t seqNum;
  uint32_t reserved[3];
};
static_assert(sizeof(Kda950ShortConvTiling) == 32, "Kda950ShortConvTiling size mismatch");

// Host-serialized tiling for zero-transpose token-major GatedRMSNorm.
struct Kda950GatedRmsNormTiling {
  uint32_t headOffset;
  uint32_t headCount;
  uint32_t totalHeads;
  uint32_t seqLen;
  float rmsEps;
  uint32_t rowStart;
  uint32_t rowCount;
  uint32_t reserved;
};
static_assert(sizeof(Kda950GatedRmsNormTiling) == 32, "Kda950GatedRmsNormTiling size mismatch");

// Host-serialized tiling for pure-AIC BF16 Blaze GEMM (NN / NT / TN; zero quantization).
struct Kda950Bf16GemmTiling {
  uint64_t m;
  uint64_t n;
  uint64_t k;
  uint32_t layout;       // 0=NN, 1=NT (X @ W^T), 2=TN (dY^T @ X)
  uint32_t outputBytes;  // 2=BF16, 4=FP32 (TN only)
};
static_assert(sizeof(Kda950Bf16GemmTiling) == 32, "Kda950Bf16GemmTiling size mismatch");

// TASK_MATMUL flags select the full-K tile. Zero retains the default Blaze tile.
constexpr uint32_t KDA950_BF16_GEMM_TILE_M64_N128 = 1U;
constexpr uint32_t KDA950_BF16_GEMM_TILE_M128_N128 = 2U;
constexpr uint32_t KDA950_BF16_GEMM_NN = 0U;
constexpr uint32_t KDA950_BF16_GEMM_NT = 1U;
constexpr uint32_t KDA950_BF16_GEMM_TN = 2U;

struct Kda950FoldTiling {
  uint32_t rows;
  float epsilon;
  float multiplier;
};
static_assert(sizeof(Kda950FoldTiling) == 12, "Fold tiling size mismatch");

// Flag bits for TASK_KDA_FS_FWD_PREPARE (A1)
constexpr uint32_t KDA950_A1_FLAG_EXTERNAL_STEP = 1U << 3;
constexpr uint32_t KDA950_A1_FLAG_OUTPUT_SAVE = 1U << 0;     // 1=Save, 0=Recompute
constexpr uint32_t KDA950_A1_FLAG_NORM_L2 = 1U << 1;         // 1=L2, 0=Identity
constexpr uint32_t KDA950_A1_FLAG_BETA_SIGMOID = 1U << 2;    // 1=Sigmoid, 0=Raw

// Flag bits for TASK_KDA_FS_FWD_H (A2)
constexpr uint32_t KDA950_A2_FLAG_STORE_FINAL = 1U << 0;     // 1=STORE_FINAL=true, 0=false

// Flag bits for TASK_KDA_FS_FWD_FINALIZE (A3)
constexpr uint32_t KDA950_A3_FLAG_USE_AIV_MOVER = 1U << 0;   // 0=pure AIC, 1=MIX 1:2

// Flag bits for TASK_KDA_FS_BWD_PREPARE (A4)
constexpr uint32_t KDA950_A4_FLAG_DO_TOKEN_MAJOR = 1U << 0;

// Flag bits for TASK_KDA_FS_BWD_DHU (A5)
constexpr uint32_t KDA950_A5_FLAG_DO_TOKEN_MAJOR = 1U << 0;
constexpr uint32_t KDA950_A5_FLAG_SKIP_DH0_CLEAR = 1U << 1;  // bypasses L452 SyncAll<true>()

constexpr uint32_t KDA950_A5_FLAG_FP32_BOUNDARY = 1U << 2;
constexpr uint32_t KDA950_A5_FLAG_FP32_PRODUCTS = 1U << 3;

// A2 and CP transition records have no exp-domain field in the packed tiling.
constexpr uint32_t KDA950_FLAG_NATURAL_GK = 1U << 7;

// Flag bits for TASK_KDA_FS_BWD_FINALIZE (A6)
constexpr uint32_t KDA950_A6_FLAG_EXTERNAL_STEP = 1U << 0;

// Flag bits for TASK_KDA_CONV (ShortConv1d + SiLU)
constexpr uint32_t KDA950_SHORTCONV_FLAG_VARLEN = 1U << 0;
constexpr uint32_t KDA950_SHORTCONV_FLAG_HAS_CONV_STATE = 1U << 1;
constexpr uint32_t KDA950_SHORTCONV_FLAG_STORE_FINAL_CONV = 1U << 2;

// Flag bits for TASK_KDA_CONV_GRAD (ShortConvSiluBwd + fused tail reductions)
constexpr uint32_t KDA950_CONVBWD_FLAG_VARLEN = 1U << 0;
constexpr uint32_t KDA950_CONVBWD_FLAG_FUSE_BETA_BWD = 1U << 1;
constexpr uint32_t KDA950_CONVBWD_FLAG_FUSE_NORM_W_REDUCE = 1U << 2;
constexpr uint32_t KDA950_CONVBWD_FLAG_FUSE_STAGE12 = 1U << 3;
constexpr uint32_t KDA950_CONVBWD_FLAG_HAS_CONV_STATE = 1U << 4;
constexpr uint32_t KDA950_CONVBWD_FLAG_PACK_CP_PARAM = 1U << 5;

// Compact host-serialized tiling for FLA arch35 pre_process_fwd_kernel_merged (KDA USE_GK).
struct Kda950CpPreProcessFwdTiling {
  uint32_t headOffset;
  uint32_t headCount;
  uint32_t totalHeads;
  uint32_t seqLen;
  uint32_t bos;
  uint32_t eos;
  uint32_t usedAicNum;
  uint32_t colSplit;
};
static_assert(sizeof(Kda950CpPreProcessFwdTiling) == 32, "Kda950CpPreProcessFwdTiling size mismatch");

// Compact host-serialized tiling for FLA arch35 pre_process_bwd_kernel_merged (KDA useGateGk + mergeZp).
struct Kda950CpPreProcessBwdTiling {
  uint32_t headOffset;
  uint32_t headCount;
  uint32_t totalHeads;
  uint32_t seqLen;
  uint32_t bos;
  uint32_t eos;
  uint32_t usedCoreNum;
  uint32_t halfSplit;
  float scale;
  uint32_t reserved;
};
static_assert(sizeof(Kda950CpPreProcessBwdTiling) == 40, "Kda950CpPreProcessBwdTiling size mismatch");

// Host-serialized tiling for zero-SyncAll 950DT SHMEM CP doubling PrefixSum / Halo / ParamAllReduce.
struct Kda950CpShmemTiling {
  uint32_t cpSize;
  uint32_t cpRank;
  uint32_t totalHeads;
  uint32_t headOffset;
  uint32_t headCount;
  uint32_t seqLen;
  uint32_t seqNum;
  uint32_t roundIdx;       // 0..6 for doubling scan / param butterfly
  uint32_t numRounds;      // ceil(log2(cpSize - 1)) for scan, log2(cpSize) for param
  uint32_t boundaryEnd;    // firstSegEnd (bwd) or lastSegStart (fwd)
  uint32_t gen;            // monotonic generation counter per direction (>= 1)
  uint32_t lastSegStart;   // first local token of the outgoing document (bwd)
};
static_assert(sizeof(Kda950CpShmemTiling) == 48, "Kda950CpShmemTiling size mismatch");

// Flag bits for CP SHMEM tasks
constexpr uint32_t KDA950_CP_FLAG_IS_BWD = 1U << 0;
constexpr uint32_t KDA950_CP_FLAG_VARLEN = 1U << 1;
constexpr uint32_t KDA950_CP_FLAG_HAS_IN_PREFIX = 1U << 2;
constexpr uint32_t KDA950_CP_FLAG_HAS_OUT_SUFFIX = 1U << 3;
constexpr uint32_t KDA950_CP_FLAG_ZERO_TRANS = 1U << 4;
constexpr uint32_t KDA950_CP_FLAG_FINAL_SHIFT = 1U << 5;
constexpr uint32_t KDA950_CP_FLAG_PARAM_PACK = 1U << 6;
constexpr uint32_t KDA950_CP_FLAG_PARAM_REDUCE = 1U << 7;
constexpr uint32_t KDA950_CP_FLAG_PARAM_UNPACK = 1U << 8;
constexpr uint32_t KDA950_CP_FLAG_DO_TOKEN_MAJOR = 1U << 9;
constexpr uint32_t KDA950_CP_FLAG_PARAM_FUSED = 1U << 10;
constexpr uint32_t KDA950_CP_RESERVED_FLAGS = (1U << 11) | (1U << 12);
constexpr uint32_t KDA950_CP_FLAG_UDMA_SCAN = 1U << 13;
constexpr uint32_t KDA950_CP_FLAG_SHIFT_MAT = 1U << 14;
constexpr uint32_t KDA950_CP_FLAG_SHIFT_ACK = 1U << 15;
constexpr uint32_t KDA950_CP_FLAG_DIRECT_MASK_HM = 1U << 16;
constexpr uint32_t KDA950_CP_FLAG_DIRECT_AG = 1U << 17;
constexpr uint32_t KDA950_CP_FLAG_DIRECT_AG_ACK = 1U << 18;
constexpr uint32_t KDA950_CP_FLAG_DIRECT_MERGE = 1U << 19;
constexpr uint32_t KDA950_CP_FLAG_PARAM_DIRECT_AG = 1U << 20;
constexpr uint32_t KDA950_CP_FLAG_PARAM_DIRECT_SUM = 1U << 21;
constexpr uint32_t KDA950_CP_FLAG_PARAM_DIRECT_ACK = 1U << 22;
constexpr uint32_t KDA950_CP_FLAG_STATE_READY = 1U << 23;
constexpr uint32_t KDA950_CP_FLAG_B_ONLY = 1U << 24;

#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
bool IsKda950ByteListHeaderValid(uint64_t pointer_offset, uint32_t count) {
  return count > 0 && count <= KDA950_BUFFER_LIMIT && pointer_offset == sizeof(uint64_t) * (1 + 2 * count);
}

#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
bool IsKda950ByteVectorShapeValid(uint64_t rank_word, uint64_t bytes, uint64_t expected_bytes) {
  return (rank_word & 0xffffffffULL) == 1 && bytes >= expected_bytes;
}

}  // namespace MulticoreKda950

#endif  // HYPER_MULTICORE_KDA950_LAUNCH_DESCRIPTOR_H_
