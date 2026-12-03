/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 */
#include "hyper_mega_kda_decode_tiling.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

inline uint32_t FloatToBits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

inline uint64_t AlignUp512(uint64_t x) { return (x + 511ULL) & ~511ULL; }

// Must match kda_decode_fast.h core scratch layout (per cube core: 2 lanes + eye16)
constexpr uint64_t kDecodeLaneScratchBytes = 192ULL * 1024ULL;
constexpr uint64_t kDecodeCoreScratchBytes = 2ULL * kDecodeLaneScratchBytes + 4096ULL;

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  const auto *qShape = context->GetInputShape(0);
  const auto *slotShape = context->GetInputShape(15);
  const auto *attrs = context->GetAttrs();
  if (qShape == nullptr || slotShape == nullptr || attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const auto &qStorage = qShape->GetStorageShape();
  const auto &slotStorage = slotShape->GetStorageShape();
  const uint32_t totalTokens = static_cast<uint32_t>(qStorage.GetDim(0));
  const uint32_t batchSize = static_cast<uint32_t>(slotStorage.GetDim(0));

  const int64_t *numHeadsAttr = attrs->GetInt(0);
  const int64_t *headDimAttr = attrs->GetInt(1);
  const bool *hasLowerBoundAttr = attrs->GetBool(2);
  const float *lowerBoundAttr = attrs->GetFloat(3);
  const float *normEpsAttr = attrs->GetFloat(4);
  const float *scaleAttr = attrs->GetFloat(5);

  const uint32_t numHeads = (numHeadsAttr != nullptr && *numHeadsAttr > 0) ? static_cast<uint32_t>(*numHeadsAttr) : 32U;
  const uint32_t headDim = (headDimAttr != nullptr && *headDimAttr > 0) ? static_cast<uint32_t>(*headDimAttr) : 128U;
  const uint32_t chunkSize = 64U;
  const bool hasLowerBound = (hasLowerBoundAttr != nullptr) ? *hasLowerBoundAttr : true;
  const float lowerBound = (lowerBoundAttr != nullptr) ? *lowerBoundAttr : -5.0f;
  const float normEps = (normEpsAttr != nullptr) ? *normEpsAttr : 1e-6f;
  const float scale = (scaleAttr != nullptr) ? *scaleAttr : 0.0883883476f;

  if (batchSize == 0U || totalTokens == 0U || headDim != 128U || (numHeads % 2U) != 0U) {
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t numCubeCores = std::max<uint32_t>(1U, platform.GetCoreNumAic());

  const uint64_t coreScratchBytes = AlignUp512(kDecodeCoreScratchBytes);
  const uint64_t totalWsBytes = static_cast<uint64_t>(numCubeCores) * coreScratchBytes + 4096ULL;

  HyperMegaKdaDecodeTilingData tiling;
  tiling.set_batchSize(batchSize);
  tiling.set_totalTokens(totalTokens);
  tiling.set_numHeads(numHeads);
  tiling.set_headDim(headDim);
  tiling.set_chunkSize(chunkSize);
  tiling.set_numCubeCores(numCubeCores);
  tiling.set_hasLowerBound(hasLowerBound ? 1U : 0U);
  tiling.set_lowerBoundBits(FloatToBits(lowerBound));
  tiling.set_normEpsBits(FloatToBits(normEps));
  tiling.set_scaleBits(FloatToBits(scale));
  tiling.set_coreScratchBytes(coreScratchBytes);

  context->SetBlockDim(numCubeCores);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const size_t sysWs = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
  ws[0] = sysWs + static_cast<size_t>(totalWsBytes);
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(HyperMegaKdaDecode).Tiling(TilingFunc);

}  // namespace optiling
