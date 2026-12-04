/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "hyper_mega_kda_decode_tiling.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr uint64_t kDecodeLaneScratchBytes = 192ULL * 1024ULL;
constexpr uint64_t kDecodeCoreScratchBytes = 2ULL * kDecodeLaneScratchBytes + 4096ULL;

struct KdaDecodeParams {
  uint32_t batchSize;
  uint32_t totalTokens;
  uint32_t maxSlots;
  uint32_t numHeads;
  uint32_t headDim;
  bool hasLowerBound;
  float lowerBound;
  float normEps;
  float scale;
};

inline uint32_t FloatToBits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

inline uint64_t AlignUp512(uint64_t x) {
  return (x + 511ULL) & ~511ULL;
}

inline bool ParseDecodeAttrs(const gert::RuntimeAttrs *attrs, KdaDecodeParams *p) {
  const int64_t *numHeadsAttr = attrs->GetInt(0);
  const int64_t *headDimAttr = attrs->GetInt(1);
  const bool *hasLowerBoundAttr = attrs->GetBool(2);
  const float *lowerBoundAttr = attrs->GetFloat(3);
  const float *normEpsAttr = attrs->GetFloat(4);
  const float *scaleAttr = attrs->GetFloat(5);

  p->numHeads = (numHeadsAttr != nullptr && *numHeadsAttr > 0) ? static_cast<uint32_t>(*numHeadsAttr) : 0U;
  p->headDim = (headDimAttr != nullptr && *headDimAttr > 0) ? static_cast<uint32_t>(*headDimAttr) : 0U;
  p->hasLowerBound = (hasLowerBoundAttr != nullptr) ? *hasLowerBoundAttr : true;
  p->lowerBound = (lowerBoundAttr != nullptr) ? *lowerBoundAttr : -5.0f;
  p->normEps = (normEpsAttr != nullptr) ? *normEpsAttr : 1e-6f;
  p->scale = (scaleAttr != nullptr) ? *scaleAttr : 0.0883883476f;
  return p->headDim == 128U && p->numHeads > 0U && (p->numHeads & 1U) == 0U;
}

inline bool ValidateDecodePoolShapes(const gert::TilingContext *context, const KdaDecodeParams &p) {
  const uint64_t dTotal = static_cast<uint64_t>(p.numHeads) * p.headDim;
  const uint64_t needH = static_cast<uint64_t>(p.maxSlots) * p.numHeads * p.headDim * p.headDim;
  const uint64_t needTail = static_cast<uint64_t>(p.maxSlots) * 3ULL * 3ULL * dTotal;
  const uint64_t needCc = static_cast<uint64_t>(p.maxSlots) * p.numHeads * 57344ULL;
  const auto hSize = static_cast<uint64_t>(context->GetInputShape(12)->GetStorageShape().GetShapeSize());
  const auto tailSize = static_cast<uint64_t>(context->GetInputShape(13)->GetStorageShape().GetShapeSize());
  const auto ccSize = static_cast<uint64_t>(context->GetInputShape(14)->GetStorageShape().GetShapeSize());
  return hSize >= needH && tailSize >= needTail && ccSize >= needCc;
}

inline bool ValidateDecodeInputs(const gert::TilingContext *context, KdaDecodeParams *p) {
  const size_t requiredIds[] = {0, 12, 13, 14, 15, 16, 17};
  for (size_t idx : requiredIds) {
    if (context->GetInputShape(idx) == nullptr) {
      return false;
    }
  }
  const auto *attrs = context->GetAttrs();
  if (attrs == nullptr || !ParseDecodeAttrs(attrs, p)) {
    return false;
  }
  const auto &qStorage = context->GetInputShape(0)->GetStorageShape();
  const auto &hStorage = context->GetInputShape(12)->GetStorageShape();
  const auto &slotStorage = context->GetInputShape(15)->GetStorageShape();
  const auto &posStorage = context->GetInputShape(16)->GetStorageShape();
  const auto &offStorage = context->GetInputShape(17)->GetStorageShape();
  if (qStorage.GetDimNum() < 2 || hStorage.GetDimNum() < 1 || slotStorage.GetDimNum() < 1) {
    return false;
  }
  if (qStorage.GetDim(0) <= 0 || hStorage.GetDim(0) <= 0 || slotStorage.GetDim(0) <= 0) {
    return false;
  }
  p->totalTokens = static_cast<uint32_t>(qStorage.GetDim(0));
  p->maxSlots = static_cast<uint32_t>(hStorage.GetDim(0));
  p->batchSize = static_cast<uint32_t>(slotStorage.GetDim(0));
  if (posStorage.GetDimNum() < 1 || offStorage.GetDimNum() < 1) {
    return false;
  }
  if (static_cast<uint32_t>(posStorage.GetDim(0)) != p->batchSize ||
      static_cast<uint32_t>(offStorage.GetDim(0)) != p->batchSize + 1U) {
    return false;
  }
  return ValidateDecodePoolShapes(context, *p);
}

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  KdaDecodeParams p{};
  if (!ValidateDecodeInputs(context, &p)) {
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t numCubeCores = std::max<uint32_t>(1U, platform.GetCoreNumAic());
  const uint64_t coreScratchBytes = AlignUp512(kDecodeCoreScratchBytes);
  const uint64_t totalWsBytes = static_cast<uint64_t>(numCubeCores) * coreScratchBytes + 4096ULL;

  HyperMegaKdaDecodeTilingData tiling;
  tiling.set_batchSize(p.batchSize);
  tiling.set_totalTokens(p.totalTokens);
  tiling.set_maxSlots(p.maxSlots);
  tiling.set_numHeads(p.numHeads);
  tiling.set_headDim(p.headDim);
  tiling.set_chunkSize(64U);
  tiling.set_numCubeCores(numCubeCores);
  tiling.set_hasLowerBound(p.hasLowerBound ? 1U : 0U);
  tiling.set_lowerBoundBits(FloatToBits(p.lowerBound));
  tiling.set_normEpsBits(FloatToBits(p.normEps));
  tiling.set_scaleBits(FloatToBits(p.scale));
  tiling.set_coreScratchBytes(coreScratchBytes);

  auto *rawTiling = context->GetRawTilingData();
  size_t *ws = context->GetWorkspaceSizes(1);
  if (rawTiling == nullptr || rawTiling->GetData() == nullptr ||
      rawTiling->GetCapacity() < tiling.GetDataSize() || ws == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetBlockDim(numCubeCores);
  tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  rawTiling->SetDataSize(tiling.GetDataSize());
  ws[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize()) + static_cast<size_t>(totalWsBytes);
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(HyperMegaKdaDecode).Tiling(TilingFunc);

}  // namespace optiling
