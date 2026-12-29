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

#include "hyper_mega_kda_grad_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>

#include "common/mega_kda/bwd_cache_layout.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr uint64_t kAlignBytes = 512ULL;
constexpr uint64_t kMinBarrierStride = 16ULL;
constexpr uint32_t kMaxCpSize = 1024U;
constexpr uint32_t kMaxNumHeads = 1024U;
constexpr uint32_t kMaxSeqLen = 1048576U;

inline bool ShapeSizeToU64(const gert::StorageShape *s, uint64_t *out) {
  if (s == nullptr) {
    return false;
  }
  const int64_t sz = s->GetStorageShape().GetShapeSize();
  if (sz < 0) {
    return false;
  }
  *out = static_cast<uint64_t>(sz);
  return true;
}

inline bool CheckGradInputDtype(const gert::TilingContext *context, size_t idx, ge::DataType expected) {
  const auto *desc = context->GetInputDesc(idx);
  return desc != nullptr && desc->GetDataType() == expected;
}

inline bool CheckGradOutputDtype(const gert::TilingContext *context, size_t idx, ge::DataType expected) {
  const auto *desc = context->GetOutputDesc(idx);
  return desc == nullptr || desc->GetDataType() == ge::DT_UNDEFINED || desc->GetDataType() == expected;
}

inline bool CheckGradMinShape(const gert::StorageShape *s, uint64_t minElems) {
  uint64_t sz = 0ULL;
  return ShapeSizeToU64(s, &sz) && sz >= minElems;
}

struct KdaGradAttrs {
  uint32_t seqLocal;
  uint32_t numHeads;
  uint32_t d;
  uint32_t chunkSize;
  uint32_t cpSize;
  uint32_t cpRank;
  uint32_t cpMode;
  bool hasLowerBound;
  float lowerBound;
  float normEps;
  float scale;
  bool hasVarlen;
};

inline uint64_t AlignUp(uint64_t v, uint64_t a = kAlignBytes) {
  return (v + a - 1ULL) / a * a;
}

inline uint32_t FloatToBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline uint32_t CeilLog2(uint32_t n) {
  uint32_t r = 0;
  uint32_t p = 1;
  while (p < n && p < (1U << 31)) {
    p <<= 1;
    ++r;
  }
  return r;
}

inline bool ExtractGradSeqLen(const gert::Shape &ds, uint32_t *seqLocal) {
  int64_t raw = -1;
  if (ds.GetDimNum() == 3 && ds.GetDim(0) == 1) {
    raw = ds.GetDim(1);
  } else if (ds.GetDimNum() == 2) {
    raw = ds.GetDim(0);
  }
  if (raw <= 0 || raw > static_cast<int64_t>(kMaxSeqLen)) {
    return false;
  }
  *seqLocal = static_cast<uint32_t>(raw);
  return true;
}

inline bool ParseGradAttrs(const gert::TilingContext *context, KdaGradAttrs *p) {
  const auto *doShape = context->GetInputShape(0);
  const auto *attrs = context->GetAttrs();
  if (doShape == nullptr || attrs == nullptr || !ExtractGradSeqLen(doShape->GetStorageShape(), &p->seqLocal)) {
    return false;
  }

  auto getInt = [&](size_t idx, int64_t defVal) -> int64_t {
    const auto *ptr = attrs->GetAttrPointer<int64_t>(idx);
    return ptr != nullptr ? *ptr : defVal;
  };
  auto getBool = [&](size_t idx, bool defVal) -> bool {
    const auto *ptr = attrs->GetAttrPointer<bool>(idx);
    return ptr != nullptr ? *ptr : defVal;
  };
  auto getFloat = [&](size_t idx, float defVal) -> float {
    const auto *ptr = attrs->GetAttrPointer<float>(idx);
    return ptr != nullptr ? *ptr : defVal;
  };

  const int64_t rawVals[6] = {getInt(0, 16), getInt(1, 128), getInt(2, 64),
                              getInt(3, 1),  getInt(4, 0),   getInt(5, 0)};
  if (std::any_of(std::begin(rawVals), std::end(rawVals),
                  [](int64_t rv) { return rv < 0 || rv > 0x7FFFFFFFLL; })) {
    return false;
  }
  p->numHeads = static_cast<uint32_t>(rawVals[0]);
  p->d = static_cast<uint32_t>(rawVals[1]);
  p->chunkSize = static_cast<uint32_t>(rawVals[2]);
  p->cpSize = static_cast<uint32_t>(rawVals[3]);
  p->cpRank = static_cast<uint32_t>(rawVals[4]);
  p->cpMode = static_cast<uint32_t>(rawVals[5]);
  p->hasLowerBound = getBool(6, true);
  p->lowerBound = getFloat(7, -5.0f);
  p->normEps = getFloat(8, 1e-6f);
  p->scale = getFloat(9, 1.0f / std::sqrt(128.0f));
  p->hasVarlen = getBool(10, false);
  return true;
}

inline bool ValidateGradScalars(const KdaGradAttrs &p) {
  return std::isfinite(p.lowerBound) && (!p.hasLowerBound || p.lowerBound <= 0.0f) &&
         std::isfinite(p.normEps) && p.normEps > 0.0f && std::isfinite(p.scale);
}

inline bool ValidateGradCp(const KdaGradAttrs &p) {
  return p.cpSize > 0U && p.cpSize <= kMaxCpSize && p.cpRank < p.cpSize &&
                    p.cpMode <= 2U && (p.cpSize == 1U || p.cpMode != 0U);
}

inline bool ValidateGradDims(const KdaGradAttrs &p) {
  const bool headOk = p.d == 128U && p.chunkSize == 64U && p.numHeads > 0U &&
                      p.numHeads <= kMaxNumHeads && (p.numHeads & 1U) == 0U;
  const bool seqOk = p.chunkSize != 0U && p.seqLocal > 0U && p.seqLocal <= kMaxSeqLen && (p.seqLocal % p.chunkSize) == 0U;
  return ValidateGradCp(p) && headOk && seqOk && ValidateGradScalars(p);
}

inline bool ValidateGradTensorDtypes(const gert::TilingContext *context) {
  auto allInputDtype = [&](std::initializer_list<size_t> idxs, ge::DataType expected) {
    return std::all_of(idxs.begin(), idxs.end(),
                       [&](size_t idx) { return CheckGradInputDtype(context, idx, expected); });
  };
  if (!allInputDtype({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12}, ge::DT_BF16) ||
      !allInputDtype({10, 11}, ge::DT_FLOAT) ||
      !allInputDtype({13, 14, 15}, ge::DT_UINT8)) {
    return false;
  }
  if (!CheckGradInputDtype(context, 16, ge::DT_INT32) || !CheckGradInputDtype(context, 17, ge::DT_INT32)) {
    return false;
  }
  for (size_t idx = 0; idx < 6U; ++idx) {
    if (!CheckGradOutputDtype(context, idx, ge::DT_BF16)) {
      return false;
    }
  }
  for (size_t idx = 6; idx < 10U; ++idx) {
    if (!CheckGradOutputDtype(context, idx, ge::DT_FLOAT)) {
      return false;
    }
  }
  return true;
}

inline bool CheckGradOptOutShape(const gert::StorageShape *s, uint64_t minElems) {
  if (s == nullptr || s->GetStorageShape().GetDimNum() == 0) {
    return true;
  }
  return CheckGradMinShape(s, minElems);
}

inline bool ValidateGradOutputShapes(const gert::TilingContext *context, const KdaGradAttrs &p,
                                     uint64_t seqProj, uint64_t seqHeads, uint64_t convElems, uint64_t projDim) {
  const size_t seqProjOuts[] = {0, 1, 2, 3, 5};
  for (size_t idx : seqProjOuts) {
    if (!CheckGradOptOutShape(context->GetOutputShape(idx), seqProj)) {
      return false;
    }
  }
  return CheckGradOptOutShape(context->GetOutputShape(4), seqHeads) &&
         CheckGradOptOutShape(context->GetOutputShape(6), 3ULL * convElems) &&
         CheckGradOptOutShape(context->GetOutputShape(7), p.numHeads) &&
         CheckGradOptOutShape(context->GetOutputShape(8), projDim) &&
         CheckGradOptOutShape(context->GetOutputShape(9), p.d);
}

inline bool ValidateGradTensorShapes(const gert::TilingContext *context, const KdaGradAttrs &p) {
  const uint64_t projDim = static_cast<uint64_t>(p.numHeads) * p.d;
  const uint64_t seqProj = static_cast<uint64_t>(p.seqLocal) * projDim;
  const uint64_t seqHeads = static_cast<uint64_t>(p.seqLocal) * p.numHeads;
  const uint64_t convElems = projDim * 4ULL;
  const auto &ds = context->GetInputShape(0)->GetStorageShape();
  if (ds.GetDim(ds.GetDimNum() - 1) != static_cast<int64_t>(projDim)) {
    return false;
  }
  const size_t seqProjIns[] = {0, 1, 2, 3, 4, 6};
  for (size_t idx : seqProjIns) {
    if (!CheckGradMinShape(context->GetInputShape(idx), seqProj)) {
      return false;
    }
  }
  const size_t convIns[] = {7, 8, 9};
  for (size_t idx : convIns) {
    if (!CheckGradMinShape(context->GetInputShape(idx), convElems)) {
      return false;
    }
  }
  return CheckGradMinShape(context->GetInputShape(5), seqHeads) &&
         CheckGradMinShape(context->GetInputShape(10), p.numHeads) &&
         CheckGradMinShape(context->GetInputShape(11), projDim) &&
         CheckGradMinShape(context->GetInputShape(12), p.d) &&
         ValidateGradOutputShapes(context, p, seqProj, seqHeads, convElems, projDim);
}

inline bool ValidateGradCommBuffers(const gert::TilingContext *context, const KdaGradAttrs &p,
                                    uint64_t haloBytes, uint64_t scanSlotBytes, uint32_t scanRounds,
                                    uint64_t *evBytesOut) {
  uint64_t sendBytes = 0ULL;
  uint64_t recvBytes = 0ULL;
  uint64_t evElems = 0ULL;
  if (!ShapeSizeToU64(context->GetInputShape(14), &sendBytes) ||
      !ShapeSizeToU64(context->GetInputShape(15), &recvBytes) ||
      !ShapeSizeToU64(context->GetInputShape(16), &evElems)) {
    return false;
  }
  const uint64_t evBytes = evElems * sizeof(int32_t);
  *evBytesOut = evBytes;
  if (p.cpSize <= 1U) {
    return true;
  }
  const uint64_t sendSlots = (p.cpMode == 2U) ? 2ULL : 1ULL;
  const uint64_t recvSlots = (p.cpMode == 2U) ? static_cast<uint64_t>(scanRounds)
                                              : static_cast<uint64_t>(p.cpSize);
  const uint64_t minSend = haloBytes + sendSlots * scanSlotBytes;
  const uint64_t minRecv = haloBytes + recvSlots * scanSlotBytes;
  const uint64_t keys = (p.cpMode == 2U) ? static_cast<uint64_t>(scanRounds) : static_cast<uint64_t>(p.cpSize);
  const uint64_t minEvLines = 1ULL + keys + 2ULL * static_cast<uint64_t>(p.cpSize + 1U);
  const uint64_t minEv = minEvLines * kMinBarrierStride * sizeof(int32_t);
  return sendBytes >= minSend && recvBytes >= minRecv && evBytes >= minEv && (evBytes % 64ULL) == 0ULL;
}

inline bool ValidateGradInputs(const gert::TilingContext *context, const KdaGradAttrs &p,
                               uint64_t haloBytes, uint64_t scanSlotBytes, uint32_t scanRounds,
                               uint64_t *evBytesOut) {
  if (!ValidateGradDims(p) || !ValidateGradTensorDtypes(context) || !ValidateGradTensorShapes(context, p)) {
    return false;
  }
  const uint64_t needCache = MegaKdaCache::ComputeLayout(p.seqLocal, p.numHeads, p.d, p.chunkSize).totalBytes;
  if (!CheckGradMinShape(context->GetInputShape(13), needCache)) {
    return false;
  }
  if (!ValidateGradCommBuffers(context, p, haloBytes, scanSlotBytes, scanRounds, evBytesOut)) {
    return false;
  }
  uint64_t varlenElems = 0ULL;
  if (!ShapeSizeToU64(context->GetInputShape(17), &varlenElems)) {
    return false;
  }
  if (p.hasVarlen) {
    const uint64_t numChunks = p.seqLocal / p.chunkSize;
    const uint64_t needVarlen = static_cast<uint64_t>(p.seqLocal) + ((numChunks + 7ULL) & ~7ULL);
    if (varlenElems < needVarlen) {
      return false;
    }
  }
  return true;
}

inline uint64_t PopulateGradWorkspace(const KdaGradAttrs &p, uint32_t numCubeCores, uint64_t scanSlotBytes,
                               HyperMegaKdaGradTilingData *tiling) {
  const uint32_t numAiv = 2U * numCubeCores;
  const uint64_t S = static_cast<uint64_t>(p.seqLocal);
  const uint64_t H = static_cast<uint64_t>(p.numHeads);
  const uint64_t d = static_cast<uint64_t>(p.d);
  const uint64_t C = static_cast<uint64_t>(p.chunkSize);
  const uint64_t D = H * d;
  const uint64_t hc = H * (p.seqLocal / p.chunkSize);

  uint64_t ws = 0ULL;
  auto allocWs = [&](uint64_t bytes) -> uint64_t {
    uint64_t cur = ws;
    ws = AlignUp(ws + bytes);
    return cur;
  };

  tiling->set_wsDOOff(allocWs(hc * C * d * 4ULL));
  tiling->set_wsDvNewOff(allocWs(hc * C * d * 4ULL));
  tiling->set_wsDAqkOff(allocWs(hc * C * C * 4ULL));
  tiling->set_wsDqgOff(allocWs(hc * C * d * 4ULL));
  tiling->set_wsDkgOff(allocWs(hc * C * d * 4ULL));
  // UseB1SplitTail writes a second dkg and dgamma only for the excess heads.
  const uint64_t excess = H > numCubeCores ? H - numCubeCores : 0ULL;
  const bool splitTail = p.cpMode == 2U && p.cpSize > 1U && 3ULL * excess <= numCubeCores;
  const uint64_t tailChunks = splitTail ? excess * (S / C) : 0ULL;
  tiling->set_wsDwOff(allocWs(tailChunks * (C + 1ULL) * d * sizeof(float)));
  tiling->set_wsDgammaOff(allocWs(hc * d * 4ULL));
  tiling->set_wsBwdHScratchOff(allocWs(static_cast<uint64_t>(numCubeCores) * 512ULL * 1024ULL));
  tiling->set_wsBwdRingOff(allocWs(static_cast<uint64_t>(numCubeCores) * 1536ULL * 1024ULL));
  tiling->set_wsDSiluOff(allocWs(3ULL * S * D * 2ULL));
  tiling->set_wsDbHeadOff(allocWs(H * S * sizeof(float)));
  tiling->set_wsPartialNormOff(allocWs(static_cast<uint64_t>(numAiv) * d * 4ULL));
  const uint64_t aLogStride = AlignUp(H * 4ULL, 32ULL);
  tiling->set_wsPartialALogOff(allocWs(static_cast<uint64_t>(numAiv) * aLogStride));
  tiling->set_wsPartialDtBiasOff(allocWs(static_cast<uint64_t>(numAiv) * D * 4ULL));

  const bool branchParallel =
      ((p.numHeads & 1U) == 0U) && (p.d == 128U) && (p.chunkSize == 64U) &&
      (3U * (p.numHeads / 2U) >= numAiv) && ((3U * (p.numHeads / 2U)) % numAiv == 0U);
  const uint32_t hTile = branchParallel ? 2U : (((p.numHeads & 3U) == 0U && (p.numHeads / 4U) <= numAiv) ? 4U : 1U);
  const uint32_t numGroups = p.numHeads / hTile;
  const uint32_t slicesPerGroup = branchParallel ? 1U : std::max<uint32_t>(1U, numAiv / numGroups);
  tiling->set_wsPartialWConvOff(allocWs(static_cast<uint64_t>(slicesPerGroup) * 3ULL * D * 4ULL * 4ULL));

  if (p.cpSize > 1U) {
    tiling->set_wsRevSelfOff(allocWs(scanSlotBytes));
    tiling->set_wsRevExclOff(allocWs(scanSlotBytes));
    tiling->set_wsRevTmpOff(allocWs(H * 3ULL * d * d * 4ULL));
  } else {
    tiling->set_wsRevSelfOff(allocWs(512ULL));
    tiling->set_wsRevExclOff(allocWs(512ULL));
    tiling->set_wsRevTmpOff(allocWs(512ULL));
  }
  tiling->set_wsRecompWOff(allocWs(hc * C * d * 4ULL));
  tiling->set_wsRecompQgOff(allocWs(hc * C * d * 4ULL));
  tiling->set_wsRecompKgOff(allocWs(hc * C * d * 4ULL));
  return ws;
}

inline bool SetGradScheduleSizes(gert::TilingContext *context, HyperMegaKdaGradTilingData &tiling) {
  const auto *schedule = context->GetInputShape(18);
  const auto *events = context->GetInputShape(20);
  const auto *diagnostic = context->GetInputShape(19);
  if (!CheckGradInputDtype(context, 19, ge::DT_INT32) || diagnostic == nullptr ||
      diagnostic->GetStorageShape().GetShapeSize() < 16 ||
      schedule == nullptr || events == nullptr || schedule->GetStorageShape().GetShapeSize() < 64 ||
      events->GetStorageShape().GetShapeSize() < 1024) {
    return false;
  }
  tiling.set_scheduleBytes(schedule->GetStorageShape().GetShapeSize());
  tiling.set_localEventBytes(events->GetStorageShape().GetShapeSize() * sizeof(int32_t));
  return true;
}

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  KdaGradAttrs p{};
  if (!ParseGradAttrs(context, &p)) {
    return ge::GRAPH_FAILED;
  }

  const uint32_t scanRounds = (p.cpMode == 2U && p.cpSize > 1U) ? CeilLog2(p.cpSize) : 0U;
  const uint64_t D = static_cast<uint64_t>(p.numHeads) * p.d;
  const uint64_t haloBytes = AlignUp(3ULL * 3ULL * D * 2ULL);
  const uint64_t scanHalfBytes = AlignUp(static_cast<uint64_t>(p.numHeads) * p.d * p.d * 4ULL);
  const uint64_t scanSlotBytes = 2ULL * scanHalfBytes;
  uint64_t evBytes = 0ULL;
  if (!ValidateGradInputs(context, p, haloBytes, scanSlotBytes, scanRounds, &evBytes)) {
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t numCubeCores = std::max<uint32_t>(1U, platform.GetCoreNumAic());
  context->SetBlockDim(numCubeCores);

  HyperMegaKdaGradTilingData tiling;
  tiling.set_seqLocal(p.seqLocal);
  tiling.set_numHeads(p.numHeads);
  tiling.set_headDim(p.d);
  tiling.set_chunkSize(p.chunkSize);
  tiling.set_numChunks(p.seqLocal / p.chunkSize);
  tiling.set_cpSize(p.cpSize);
  tiling.set_cpRank(p.cpRank);
  tiling.set_cpMode(p.cpMode);
  tiling.set_scanRounds(scanRounds);
  tiling.set_hasLowerBound(p.hasLowerBound ? 1U : 0U);
  tiling.set_lowerBoundBits(FloatToBits(p.lowerBound));
  tiling.set_normEpsBits(FloatToBits(p.normEps));
  tiling.set_scaleBits(FloatToBits(p.scale));
  if (!SetGradScheduleSizes(context, tiling)) return ge::GRAPH_FAILED;

  tiling.set_numCubeCores(numCubeCores);
  tiling.set_hasVarlen(p.hasVarlen ? 1U : 0U);
  tiling.set_sendHaloOff(0ULL);
  tiling.set_recvHaloOff(0ULL);
  tiling.set_sendScanOff(haloBytes);
  tiling.set_recvScanOff(haloBytes);
  tiling.set_scanHalfBytes(scanHalfBytes);
  tiling.set_scanSlotBytes(scanSlotBytes);
  tiling.set_eventCounterBytes(evBytes);

  const uint64_t ws = PopulateGradWorkspace(p, numCubeCores, scanSlotBytes, &tiling);

  auto *rawTiling = context->GetRawTilingData();
  size_t *workspaces = context->GetWorkspaceSizes(1);
  if (rawTiling == nullptr || rawTiling->GetData() == nullptr ||
      rawTiling->GetCapacity() < tiling.GetDataSize() || workspaces == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetTilingKey(0);
  tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  rawTiling->SetDataSize(tiling.GetDataSize());
  workspaces[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize()) + static_cast<size_t>(ws);
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(HyperMegaKdaGrad).Tiling(TilingFunc);

}  // namespace optiling
