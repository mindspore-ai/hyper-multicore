/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include "hyper_mega_kda_grad_tiling.h"

#include <cstdint>

#include "common/mega_kda/fs_bwd_cache_layout.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

static ge::graphStatus TilingFuncHyperMegaKdaGrad(gert::TilingContext *context) {
  if (context == nullptr || context->GetAttrs() == nullptr) return ge::GRAPH_FAILED;
  const auto *attrs = context->GetAttrs();
  const int64_t *numCoresPtr = attrs->GetInt(0);
  const int64_t *numHeadsPtr = attrs->GetInt(1);
  const int64_t *seqLenPtr = attrs->GetInt(2);
  const int64_t *totalChunksPtr = attrs->GetInt(3);
  const int64_t *saveModePtr = attrs->GetInt(4);
  const int64_t *seqNumPtr = attrs->GetInt(5);
  const int64_t *cpSizePtr = attrs->GetInt(6);
  const int64_t *cpRankPtr = attrs->GetInt(7);
  if (numCoresPtr == nullptr || numHeadsPtr == nullptr || seqLenPtr == nullptr ||
      totalChunksPtr == nullptr || saveModePtr == nullptr ||
      seqNumPtr == nullptr || cpSizePtr == nullptr || cpRankPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (*numCoresPtr <= 0 || *numHeadsPtr <= 0 || *seqLenPtr <= 0 || *totalChunksPtr <= 0 ||
      (*saveModePtr != MulticoreKdaFs::FS_SAVE_MODE_RECOMPUTE &&
       *saveModePtr != MulticoreKdaFs::FS_SAVE_MODE_SAVE) ||
      *seqNumPtr <= 0 || *cpSizePtr <= 0 || *cpRankPtr < 0 || *cpRankPtr >= *cpSizePtr) {
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t maxCube = platform.GetCoreNumAic();
  const uint32_t numCores = static_cast<uint32_t>(*numCoresPtr);
  if (numCores == 0U || (maxCube > 0U && numCores > maxCube)) {
    return ge::GRAPH_FAILED;
  }

  const auto *cfgShape = context->GetInputShape(16);
  const auto *evShape = context->GetInputShape(17);
  const auto *cacheShape = context->GetInputShape(19);
  if (cfgShape == nullptr || evShape == nullptr || cacheShape == nullptr) return ge::GRAPH_FAILED;
  const uint64_t cfgBytes = static_cast<uint64_t>(cfgShape->GetStorageShape().GetShapeSize());
  const uint64_t evBytes = static_cast<uint64_t>(evShape->GetStorageShape().GetShapeSize()) * sizeof(int32_t);
  const uint64_t cacheBytes = static_cast<uint64_t>(cacheShape->GetStorageShape().GetShapeSize());

  const uint32_t H = static_cast<uint32_t>(*numHeadsPtr);
  const uint32_t S = static_cast<uint32_t>(*seqLenPtr);
  const uint32_t totalChunks = static_cast<uint32_t>(*totalChunksPtr);
  const uint32_t saveMode = static_cast<uint32_t>(*saveModePtr);
  const uint32_t seqNum = static_cast<uint32_t>(*seqNumPtr);
  const uint32_t cpSize = static_cast<uint32_t>(*cpSizePtr);
  const uint32_t cpRank = static_cast<uint32_t>(*cpRankPtr);

  const auto cacheLayout = MulticoreKdaFs::ComputeFsBwdCacheLayout(S, H, totalChunks, saveMode, cpSize);
  if (cacheBytes < cacheLayout.totalBytes) {
    return ge::GRAPH_FAILED;
  }
  const auto wsLayout = MulticoreKdaFs::ComputeFsBwdWorkspaceLayout(S, H, totalChunks, saveMode, numCores, seqNum, cpSize);

  HyperMegaKdaGradTilingData tiling;
  tiling.set_scheduleBytes(cfgBytes);
  tiling.set_eventCounterBytes(evBytes);
  tiling.set_numCubeCores(numCores);
  tiling.set_numHeads(H);
  tiling.set_seqLen(S);
  tiling.set_totalChunks(totalChunks);
  tiling.set_saveMode(saveMode);
  tiling.set_seqNum(seqNum);
  tiling.set_cpSize(cpSize);
  tiling.set_cpRank(cpRank);

  context->SetBlockDim(numCores);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  size_t *workspaces = context->GetWorkspaceSizes(1);
  if (workspaces == nullptr) return ge::GRAPH_FAILED;
  const size_t sysWs = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
  workspaces[0] = sysWs + static_cast<size_t>(wsLayout.totalBytes);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HyperMegaKdaGrad).Tiling(TilingFuncHyperMegaKdaGrad);

}  // namespace optiling
