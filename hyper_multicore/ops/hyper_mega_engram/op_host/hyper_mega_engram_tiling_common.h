/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef HYPER_MEGA_ENGRAM_TILING_COMMON_H
#define HYPER_MEGA_ENGRAM_TILING_COMMON_H

#include <algorithm>
#include <cmath>
#include "tiling/platform/platform_ascendc.h"
#include "hyper_mega_engram_tiling.h"

namespace optiling {
inline ge::graphStatus ReadEngramGeometry(gert::TilingContext *context, uint64_t &tokens, uint32_t &hc,
                                          uint32_t &dim) {
  const auto *hidden = context->GetInputShape(0);
  const auto *kv = context->GetInputShape(1);
  const auto *weight = context->GetInputShape(2);
  if (hidden == nullptr || kv == nullptr || weight == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &shape = hidden->GetStorageShape();
  const size_t rank = shape.GetDimNum();
  if (rank != 3 && rank != 4) {
    return ge::GRAPH_FAILED;
  }
  tokens = rank == 3 ? shape.GetDim(0) : shape.GetDim(0) * shape.GetDim(1);
  hc = shape.GetDim(rank - 2);
  dim = shape.GetDim(rank - 1);
  const int64_t kvWidth = static_cast<int64_t>((hc + 1) * dim);
  const gert::Shape expectedKvShape = rank == 3
    ? gert::Shape{static_cast<int64_t>(tokens), kvWidth}
    : gert::Shape{shape.GetDim(0), shape.GetDim(1), kvWidth};
  if (hc == 0 || dim == 0 || dim > 8192 || kv->GetStorageShape() != expectedKvShape ||
      weight->GetStorageShape() != gert::Shape{static_cast<int64_t>(hc), static_cast<int64_t>(dim)}) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus SetEngramAttributes(const gert::RuntimeAttrs *attrs, HyperMegaEngramTilingData &data) {
  if (attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto *eps = attrs->GetAttrPointer<double>(0);
  const auto *clamp = attrs->GetAttrPointer<double>(1);
  const float epsValue = eps == nullptr ? 1.0e-6F : *eps;
  const float clampValue = clamp == nullptr ? 1.0e-6F : *clamp;
  if (!std::isfinite(epsValue) || !std::isfinite(clampValue) || epsValue <= 0.0F || clampValue <= 0.0F) {
    return ge::GRAPH_FAILED;
  }
  data.set_eps(epsValue);
  data.set_clampValue(clampValue);
  return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus ConfigureEngramTiling(gert::TilingContext *context) {
  uint64_t tokens;
  uint32_t hc;
  uint32_t dim;
  if (context == nullptr || ReadEngramGeometry(context, tokens, hc, dim) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  HyperMegaEngramTilingData data;
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAiv();
  if (cores == 0 || SetEngramAttributes(context->GetAttrs(), data) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  const uint32_t usedCores = std::min<uint64_t>(cores, tokens * hc);
  data.set_rows(tokens * hc);
  data.set_hcMult(hc);
  data.set_hiddenSize(dim);
  data.set_usedCores(usedCores);
  context->SetBlockDim(usedCores);
  context->SetTilingKey(0);
  auto workspace = context->GetWorkspaceSizes(1);
  auto rawTilingData = context->GetRawTilingData();
  if (workspace == nullptr || rawTilingData == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspace[0] = platform.GetLibApiWorkSpaceSize();
  data.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
  rawTilingData->SetDataSize(data.GetDataSize());
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

#endif  // HYPER_MEGA_ENGRAM_TILING_COMMON_H
