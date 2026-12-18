/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include "hyper_mega_kda_fs_core_tiling.h"

#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

static ge::graphStatus TilingFuncHyperMegaKdaFsCore(gert::TilingContext *context) {
  if (context == nullptr || context->GetAttrs() == nullptr) return ge::GRAPH_FAILED;
  const auto *attrs = context->GetAttrs();
  const int64_t *numCoresPtr = attrs->GetInt(0);
  const int64_t *wsBytesPtr = attrs->GetInt(1);
  if (numCoresPtr == nullptr || wsBytesPtr == nullptr || *numCoresPtr <= 0 || *wsBytesPtr < 0) {
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t maxCube = platform.GetCoreNumAic();
  const uint32_t numCores = static_cast<uint32_t>(*numCoresPtr);
  if (numCores == 0U || (maxCube > 0U && numCores > maxCube)) {
    return ge::GRAPH_FAILED;
  }

  // Input 22 = runtime_config (uint8), Input 23 = all_event_counters (int32)
  const auto *cfgShape = context->GetInputShape(22);
  const auto *evShape = context->GetInputShape(23);
  if (cfgShape == nullptr || evShape == nullptr) return ge::GRAPH_FAILED;
  const uint64_t cfgBytes = static_cast<uint64_t>(cfgShape->GetStorageShape().GetShapeSize());
  const uint64_t evBytes = static_cast<uint64_t>(evShape->GetStorageShape().GetShapeSize()) * sizeof(int32_t);

  HyperMegaKdaFsCoreTilingData tiling;
  tiling.set_scheduleBytes(cfgBytes);
  tiling.set_eventCounterBytes(evBytes);
  tiling.set_numCubeCores(numCores);
  tiling.set_reserved(0U);

  context->SetBlockDim(numCores);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  size_t *workspaces = context->GetWorkspaceSizes(1);
  if (workspaces == nullptr) return ge::GRAPH_FAILED;
  const size_t sysWs = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
  workspaces[0] = sysWs + static_cast<size_t>(*wsBytesPtr);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HyperMegaKdaFsCore).Tiling(TilingFuncHyperMegaKdaFsCore);

}  // namespace optiling
