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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr uint64_t kDecodeCoreScratchBytes = 700ULL * 1024ULL;
constexpr uint32_t kMaxNumHeads = 1024U;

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

inline uint32_t FloatToBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline uint64_t AlignUp512(uint64_t x) {
  return (x + 511ULL) & ~511ULL;
}

inline bool CheckDtype(const gert::TilingContext *context, size_t idx, ge::DataType expected) {
  const auto *desc = context->GetInputDesc(idx);
  return desc != nullptr && desc->GetDataType() == expected;
}

inline bool ValidateDecodeScalars(const KdaDecodeParams *p) {
  if (!std::isfinite(p->lowerBound) || (p->hasLowerBound && p->lowerBound > 0.0f) ||
      !std::isfinite(p->normEps) || p->normEps <= 0.0f || !std::isfinite(p->scale)) {
    return false;
  }
  return (p->numHeads & 1U) == 0U;
}

inline bool ParseDecodeAttrs(const gert::RuntimeAttrs *attrs, KdaDecodeParams *p) {
  const int64_t *numHeadsAttr = attrs->GetInt(0);
  const int64_t *headDimAttr = attrs->GetInt(1);
  const bool *hasLowerBoundAttr = attrs->GetBool(2);
  const float *lowerBoundAttr = attrs->GetFloat(3);
  const float *normEpsAttr = attrs->GetFloat(4);
  const float *scaleAttr = attrs->GetFloat(5);
  if (numHeadsAttr == nullptr || headDimAttr == nullptr || *numHeadsAttr <= 0 ||
      *numHeadsAttr > static_cast<int64_t>(kMaxNumHeads) || *headDimAttr != 128) {
    return false;
  }
  p->numHeads = static_cast<uint32_t>(*numHeadsAttr);
  p->headDim = static_cast<uint32_t>(*headDimAttr);
  p->hasLowerBound = (hasLowerBoundAttr != nullptr) ? *hasLowerBoundAttr : true;
  p->lowerBound = (lowerBoundAttr != nullptr) ? *lowerBoundAttr : -5.0f;
  p->normEps = (normEpsAttr != nullptr) ? *normEpsAttr : 1e-6f;
  p->scale = (scaleAttr != nullptr) ? *scaleAttr : 0.0883883476f;
  return ValidateDecodeScalars(p);
}

inline bool ValidateDecodeDtypes(const gert::TilingContext *context) {
  auto allDtype = [&](std::initializer_list<size_t> idxs, ge::DataType expected) {
    return std::all_of(idxs.begin(), idxs.end(),
                       [&](size_t idx) { return CheckDtype(context, idx, expected); });
  };
  if (!allDtype({0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13}, ge::DT_BF16) ||
      !allDtype({9, 10, 12, 14}, ge::DT_FLOAT) ||
      !allDtype({15, 16, 17}, ge::DT_INT32)) {
    return false;
  }
  const auto *outDesc = context->GetOutputDesc(0);
  return outDesc == nullptr || outDesc->GetDataType() == ge::DT_UNDEFINED ||
         outDesc->GetDataType() == ge::DT_BF16;
}

inline bool CheckDecodeMinShape(const gert::StorageShape *s, uint64_t minElems) {
  if (s == nullptr) {
    return false;
  }
  const int64_t raw = s->GetStorageShape().GetShapeSize();
  return raw >= 0 && static_cast<uint64_t>(raw) >= minElems;
}

inline bool ValidateDecodePoolShapes(const gert::TilingContext *context, const KdaDecodeParams &p) {
  const uint64_t projDim = static_cast<uint64_t>(p.numHeads) * p.headDim;
  const uint64_t tokProj = static_cast<uint64_t>(p.totalTokens) * projDim;
  const uint64_t tokHeads = static_cast<uint64_t>(p.totalTokens) * p.numHeads;
  const uint64_t convElems = projDim * 4ULL;
  const size_t tokProjIns[] = {0, 1, 2, 3, 5};
  for (size_t idx : tokProjIns) {
    if (!CheckDecodeMinShape(context->GetInputShape(idx), tokProj)) {
      return false;
    }
  }
  const size_t convIns[] = {6, 7, 8};
  for (size_t idx : convIns) {
    if (!CheckDecodeMinShape(context->GetInputShape(idx), convElems)) {
      return false;
    }
  }
  const uint64_t needH = static_cast<uint64_t>(p.maxSlots) * p.numHeads * p.headDim * p.headDim;
  // tail_qkv layout: [maxSlots, numHeads, 3, 67, headDim] (3 rolling conv rows + 64 chunk rows).
  const uint64_t needTail = static_cast<uint64_t>(p.maxSlots) * p.numHeads * 3ULL * 67ULL * p.headDim;
  const uint64_t needCc = static_cast<uint64_t>(p.maxSlots) * p.numHeads * 57344ULL;
  return CheckDecodeMinShape(context->GetInputShape(4), tokHeads) &&
         CheckDecodeMinShape(context->GetInputShape(9), p.numHeads) &&
         CheckDecodeMinShape(context->GetInputShape(10), projDim) &&
         CheckDecodeMinShape(context->GetInputShape(11), p.headDim) &&
         CheckDecodeMinShape(context->GetInputShape(12), needH) &&
         CheckDecodeMinShape(context->GetInputShape(13), needTail) &&
         CheckDecodeMinShape(context->GetInputShape(14), needCc) &&
         (context->GetOutputShape(0) == nullptr ||
          context->GetOutputShape(0)->GetStorageShape().GetDimNum() == 0 ||
          CheckDecodeMinShape(context->GetOutputShape(0), tokProj));
}

inline bool ExtractDecodeBatchDims(const gert::TilingContext *context, KdaDecodeParams *p) {
  const auto &qStorage = context->GetInputShape(0)->GetStorageShape();
  const auto &hStorage = context->GetInputShape(12)->GetStorageShape();
  const auto &slotStorage = context->GetInputShape(15)->GetStorageShape();
  const auto &posStorage = context->GetInputShape(16)->GetStorageShape();
  const auto &offStorage = context->GetInputShape(17)->GetStorageShape();
  if (qStorage.GetDimNum() < 2 || hStorage.GetDimNum() < 1 || slotStorage.GetDimNum() < 1 ||
      posStorage.GetDimNum() < 1 || offStorage.GetDimNum() < 1) {
    return false;
  }
  constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
  const int64_t q0 = qStorage.GetDim(0);
  const int64_t h0 = hStorage.GetDim(0);
  const int64_t b0 = slotStorage.GetDim(0);
  const int64_t p0 = posStorage.GetDim(0);
  const int64_t o0 = offStorage.GetDim(0);
  if (q0 <= 0 || q0 > kMaxU32 || h0 <= 0 || h0 > kMaxU32 || b0 <= 0 || b0 >= kMaxU32 ||
      p0 != b0 || o0 != b0 + 1 || qStorage.GetDim(1) != static_cast<int64_t>(p->numHeads) * p->headDim) {
    return false;
  }
  p->totalTokens = static_cast<uint32_t>(q0);
  p->maxSlots = static_cast<uint32_t>(h0);
  p->batchSize = static_cast<uint32_t>(b0);
  return true;
}

inline bool ValidateDecodeInputs(const gert::TilingContext *context, KdaDecodeParams *p) {
  for (size_t idx = 0; idx < 18U; ++idx) {
    if (context->GetInputShape(idx) == nullptr) {
      return false;
    }
  }
  const auto *attrs = context->GetAttrs();
  if (attrs == nullptr || !ParseDecodeAttrs(attrs, p) || !ValidateDecodeDtypes(context)) {
    return false;
  }
  return ExtractDecodeBatchDims(context, p) && ValidateDecodePoolShapes(context, *p);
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
  const auto *schedule = context->GetInputShape(18);
  const auto *events = context->GetInputShape(20);
  const auto *diagnostic = context->GetInputShape(19);
  if (!CheckDtype(context, 19, ge::DT_INT32) || diagnostic == nullptr ||
      diagnostic->GetStorageShape().GetShapeSize() < 16 ||
      schedule == nullptr || events == nullptr || schedule->GetStorageShape().GetShapeSize() < 64 ||
      events->GetStorageShape().GetShapeSize() < 1024) {
    return ge::GRAPH_FAILED;
  }
  tiling.set_scheduleBytes(schedule->GetStorageShape().GetShapeSize());
  tiling.set_localEventBytes(events->GetStorageShape().GetShapeSize() * sizeof(int32_t));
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
  context->SetTilingKey(0);
  tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  rawTiling->SetDataSize(tiling.GetDataSize());
  ws[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize()) + static_cast<size_t>(totalWsBytes);
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(HyperMegaKdaDecode).Tiling(TilingFunc);

}  // namespace optiling
