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

#include "hyper_mega_kda_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>

#include "common/mega_kda/bwd_cache_layout.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr uint64_t kAlignBytes = 512ULL;
constexpr uint64_t kMinBarrierStride = 16ULL;
constexpr uint32_t kMaxCpSize = 1024U;
constexpr uint32_t kMaxNumHeads = 1024U;
constexpr uint64_t kMaxSeqLen = 1ULL << 26;

struct KdaParsedAttrs {
  uint32_t seqLocal;
  uint32_t hiddenSize;
  uint32_t numHeads;
  uint32_t d;
  uint32_t chunkSize;
  uint32_t cpSize;
  uint32_t cpRank;
  uint32_t headGroups;
  uint32_t numSegs;
  uint32_t projMTile;
  uint32_t oProjMTile;
  uint32_t cpMode;
  bool useFullRankGate;
  bool hasLowerBound;
  float lowerBound;
  float normEps;
  float scale;
  bool saveForBwd;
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

inline bool ReadU32Attr(const gert::RuntimeAttrs *attrs, size_t idx, int64_t defVal, uint32_t *out) {
  const auto *ptr = attrs->GetAttrPointer<int64_t>(idx);
  const int64_t v = (ptr != nullptr) ? *ptr : defVal;
  if (v < 0 || v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  *out = static_cast<uint32_t>(v);
  return true;
}

inline bool PositiveDimToU32(int64_t dim, uint32_t *out) {
  if (dim <= 0 || dim > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  *out = static_cast<uint32_t>(dim);
  return true;
}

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

inline bool ExtractSeqAndHidden(const gert::Shape &hs, const gert::Shape &qs,
                                uint32_t *seqLocal, uint32_t *hiddenSize) {
  if (hs.GetDimNum() == 3 && hs.GetDim(0) == 1) {
    return PositiveDimToU32(hs.GetDim(1), seqLocal) && PositiveDimToU32(hs.GetDim(2), hiddenSize);
  }
  if (hs.GetDimNum() == 2) {
    return PositiveDimToU32(hs.GetDim(0), seqLocal) && PositiveDimToU32(hs.GetDim(1), hiddenSize);
  }
  if (qs.GetDimNum() == 3 && qs.GetDim(0) == 1) {
    return PositiveDimToU32(qs.GetDim(1), seqLocal) && PositiveDimToU32(qs.GetDim(2), hiddenSize);
  }
  if (qs.GetDimNum() == 2) {
    return PositiveDimToU32(qs.GetDim(0), seqLocal) && PositiveDimToU32(qs.GetDim(1), hiddenSize);
  }
  return false;
}

inline bool ParseIntAttrs(const gert::RuntimeAttrs *attrs, KdaParsedAttrs *p) {
  const size_t idxs[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 14};
  const int64_t defs[10] = {16, 128, 64, 1, 0, 1, 1, 0, 0, 0};
  uint32_t *outs[10] = {&p->numHeads, &p->d, &p->chunkSize, &p->cpSize, &p->cpRank,
                        &p->headGroups, &p->numSegs, &p->projMTile, &p->oProjMTile, &p->cpMode};
  for (size_t i = 0; i < 10U; ++i) {
    if (!ReadU32Attr(attrs, idxs[i], defs[i], outs[i])) {
      return false;
    }
  }
  return true;
}

inline bool ParseAttrs(const gert::TilingContext *context, KdaParsedAttrs *p) {
  const auto *hiddenShape = context->GetInputShape(0);
  const auto *qShape = context->GetInputShape(1);
  const auto *attrs = context->GetAttrs();
  if (hiddenShape == nullptr || qShape == nullptr || attrs == nullptr) {
    return false;
  }
  if (!ExtractSeqAndHidden(hiddenShape->GetStorageShape(), qShape->GetStorageShape(),
                           &p->seqLocal, &p->hiddenSize) ||
      !ParseIntAttrs(attrs, p)) {
    return false;
  }
  const auto getBool = [&](size_t idx, bool defVal) -> bool {
    const auto *ptr = attrs->GetAttrPointer<bool>(idx);
    return ptr != nullptr ? *ptr : defVal;
  };
  const auto getFloat = [&](size_t idx, float defVal) -> float {
    const auto *ptr = attrs->GetAttrPointer<float>(idx);
    return ptr != nullptr ? *ptr : defVal;
  };
  p->useFullRankGate = getBool(9, false);
  p->hasLowerBound = getBool(10, true);
  p->lowerBound = getFloat(11, -5.0f);
  p->normEps = getFloat(12, 1e-6f);
  p->scale = getFloat(13, 1.0f / std::sqrt(128.0f));
  p->saveForBwd = getBool(15, false);
  p->hasVarlen = getBool(16, false);
  return std::isfinite(p->lowerBound) && std::isfinite(p->normEps) && p->normEps > 0.0f && std::isfinite(p->scale);
}

inline bool IsValidCpMode(const KdaParsedAttrs &p, bool *isCp1Stateful) {
  *isCp1Stateful = (p.cpSize == 1U && p.cpMode >= 8U && p.cpMode < 16U);
  if (p.cpSize == 0U || p.cpSize > kMaxCpSize) {
    return false;
  }
  if (*isCp1Stateful) {
    return true;
  }
  if (p.cpSize == 1U) {
    return p.cpMode == 0U || p.cpMode == 1U || p.cpMode == 2U;
  }
  return p.cpMode == 1U || p.cpMode == 2U;
}

inline bool ValidateHeadAndChunkDims(const KdaParsedAttrs &p) {
  if (p.d != 128U || p.chunkSize != 64U || p.numHeads == 0U || p.numHeads > kMaxNumHeads || (p.numHeads & 1U) != 0U) {
    return false;
  }
  return p.headGroups > 0U && p.numSegs > 0U && (p.numHeads % p.headGroups) == 0U;
}

inline bool ValidateDims(const KdaParsedAttrs &p) {
  bool isCp1Stateful = false;
  if (!IsValidCpMode(p, &isCp1Stateful) || p.projMTile != 0U || !ValidateHeadAndChunkDims(p)) {
    return false;
  }
  if (p.seqLocal == 0U || (p.seqLocal % p.chunkSize) != 0U) {
    return false;
  }
  const uint64_t seqFull64 = static_cast<uint64_t>(p.seqLocal) * static_cast<uint64_t>(p.cpSize);
  if (seqFull64 == 0ULL || seqFull64 > kMaxSeqLen) {
    return false;
  }
  const uint32_t numChunks = p.seqLocal / p.chunkSize;
  const uint32_t maxRank = isCp1Stateful ? numChunks : p.cpSize;
  return (numChunks % p.numSegs) == 0U && p.cpRank < maxRank;
}

inline bool CheckDtype(const gert::TilingContext *context, size_t idx, ge::DataType expected) {
  const auto *desc = context->GetInputDesc(idx);
  return desc != nullptr && desc->GetDataType() == expected;
}

inline bool CheckMinShape(const gert::StorageShape *s, uint64_t minElems) {
  uint64_t sz = 0ULL;
  return ShapeSizeToU64(s, &sz) && sz >= minElems;
}

inline bool CheckOptOutputMeta(const gert::TilingContext *context, uint64_t seqProj) {
  const auto *outDesc = context->GetOutputDesc(0);
  if (outDesc != nullptr && outDesc->GetDataType() != ge::DT_UNDEFINED &&
      outDesc->GetDataType() != ge::DT_BF16) {
    return false;
  }
  const auto *outShape = context->GetOutputShape(0);
  return (outShape == nullptr || outShape->GetStorageShape().GetDimNum() == 0) ||
         CheckMinShape(outShape, seqProj);
}

inline bool ValidateTensorTypesAndShapes(const gert::TilingContext *context, const KdaParsedAttrs &p) {
  const size_t bf16Inputs[] = {1, 2, 3, 5, 6, 8, 9, 10, 11, 14};
  if (!std::all_of(std::begin(bf16Inputs), std::end(bf16Inputs),
                   [&](size_t idx) { return CheckDtype(context, idx, ge::DT_BF16); })) {
    return false;
  }
  if (!CheckDtype(context, 12, ge::DT_FLOAT) || !CheckDtype(context, 13, ge::DT_FLOAT)) {
    return false;
  }
  const uint64_t projDim = static_cast<uint64_t>(p.numHeads) * p.d;
  const uint64_t seqProj = static_cast<uint64_t>(p.seqLocal) * projDim;
  const uint64_t seqHeads = static_cast<uint64_t>(p.seqLocal) * p.numHeads;
  const uint64_t convElems = projDim * 4ULL;
  for (size_t idx : {1U, 2U, 3U, 5U, 8U}) {
    if (!CheckMinShape(context->GetInputShape(idx), seqProj)) {
      return false;
    }
  }
  for (size_t idx : {9U, 10U, 11U}) {
    if (!CheckMinShape(context->GetInputShape(idx), convElems)) {
      return false;
    }
  }
  return CheckOptOutputMeta(context, seqProj) &&
         CheckMinShape(context->GetInputShape(6), seqHeads) &&
         CheckMinShape(context->GetInputShape(12), p.numHeads) &&
         CheckMinShape(context->GetInputShape(13), projDim) &&
         CheckMinShape(context->GetInputShape(14), p.d);
}

inline bool ValidateCommBuffers(const gert::TilingContext *context, const KdaParsedAttrs &p,
                                uint32_t scanRounds, uint64_t minSendBytes, uint64_t minRecvBytes) {
  uint64_t sendBytes = 0ULL;
  uint64_t recvBytes = 0ULL;
  uint64_t evElems = 0ULL;
  if (!ShapeSizeToU64(context->GetInputShape(16), &sendBytes) ||
      !ShapeSizeToU64(context->GetInputShape(17), &recvBytes) ||
      !ShapeSizeToU64(context->GetInputShape(19), &evElems)) {
    return false;
  }
  const bool isCp1Stateful = (p.cpSize == 1U && p.cpMode >= 8U && p.cpMode < 16U);
  if (p.cpSize <= 1U && !isCp1Stateful) {
    return true;
  }
  if (sendBytes < minSendBytes || recvBytes < minRecvBytes) {
    return false;
  }
  if (p.cpSize > 1U) {
    if (!CheckDtype(context, 19, ge::DT_INT32)) {
      return false;
    }
    const uint64_t evBytes = evElems * sizeof(int32_t);
    const uint64_t keys = (p.cpMode == 2U) ? static_cast<uint64_t>(scanRounds) : static_cast<uint64_t>(p.cpSize);
    const uint64_t minEvLines = 1ULL + keys + 2ULL * static_cast<uint64_t>(p.cpSize + 1U);
    const uint64_t minEvBytes = minEvLines * kMinBarrierStride * sizeof(int32_t);
    return evBytes >= minEvBytes && (evBytes % 64ULL) == 0ULL;
  }
  return true;
}

inline bool ValidateInputBuffers(const gert::TilingContext *context, const KdaParsedAttrs &p,
                                 uint32_t scanRounds, uint64_t minSendBytes, uint64_t minRecvBytes) {
  if (!ValidateTensorTypesAndShapes(context, p) ||
      !ValidateCommBuffers(context, p, scanRounds, minSendBytes, minRecvBytes)) {
    return false;
  }
  uint64_t haveCache = 0ULL;
  uint64_t haveVarlen = 0ULL;
  if (!ShapeSizeToU64(context->GetInputShape(21), &haveCache) ||
      !ShapeSizeToU64(context->GetInputShape(22), &haveVarlen)) {
    return false;
  }
  if (p.saveForBwd) {
    const uint64_t needCache = MegaKdaCache::ComputeLayout(p.seqLocal, p.numHeads, p.d, p.chunkSize).totalBytes;
    if (haveCache < needCache) {
      return false;
    }
  }
  if (p.hasVarlen) {
    if (!CheckDtype(context, 22, ge::DT_INT32)) {
      return false;
    }
    const uint64_t numChunks = p.seqLocal / p.chunkSize;
    const uint64_t needVarlen = static_cast<uint64_t>(p.seqLocal) + ((numChunks + 7ULL) & ~7ULL);
    if (haveVarlen < needVarlen) {
      return false;
    }
  }
  return true;
}

inline void PopulateCommLayout(const KdaParsedAttrs &p, uint32_t scanRounds,
                               HyperMegaKdaLaunchTilingData *tiling,
                               uint64_t *minSendBytes, uint64_t *minRecvBytes) {
  const uint64_t headsPerGroup = p.numHeads / p.headGroups;
  const uint64_t groupDim = headsPerGroup * p.d;
  const uint64_t sendHaloGroupBytes = AlignUp(3ULL * 3ULL * groupDim * 2ULL);
  const uint64_t sendScanGroupHalfBytes = AlignUp(headsPerGroup * p.d * p.d * 4ULL);
  const uint64_t sendScanSlotBytes = static_cast<uint64_t>(p.headGroups) * 2ULL * sendScanGroupHalfBytes;

  tiling->set_recvQOff(0ULL);
  tiling->set_recvKOff(0ULL);
  tiling->set_recvVOff(0ULL);
  tiling->set_recvGOff(0ULL);
  tiling->set_recvBetaOff(0ULL);
  tiling->set_recvGroupBytes(0ULL);
  tiling->set_recvOOff(0ULL);
  tiling->set_recvOSlotBytes(0ULL);
  tiling->set_sendQOff(0ULL);
  tiling->set_sendKOff(0ULL);
  tiling->set_sendVOff(0ULL);
  tiling->set_sendGOff(0ULL);
  tiling->set_sendBetaOff(0ULL);
  tiling->set_sendSlotBytes(0ULL);
  tiling->set_sendHaloOff(0ULL);
  tiling->set_sendHaloGroupBytes(sendHaloGroupBytes);
  tiling->set_sendScanGroupHalfBytes(sendScanGroupHalfBytes);
  tiling->set_sendScanSlotBytes(sendScanSlotBytes);

  if (p.cpSize == 1U && p.cpMode >= 8U && p.cpMode < 16U) {
    const uint32_t flags = p.cpMode - 8U;
    const uint64_t hBytes = AlignUp(static_cast<uint64_t>(p.numHeads) * p.d * p.d * 4ULL);
    const uint64_t convBytes = AlignUp(3ULL * 3ULL * static_cast<uint64_t>(p.numHeads) * p.d * 2ULL);
    tiling->set_sendScanOff(0ULL);
    tiling->set_recvScanOff(0ULL);
    tiling->set_recvHaloOff(hBytes);
    *minSendBytes = ((flags & 4U) != 0U) ? hBytes : 0ULL;
    *minRecvBytes = ((flags & 2U) != 0U) ? (hBytes + convBytes) : (((flags & 1U) != 0U) ? hBytes : 0ULL);
    return;
  }

  const uint64_t sendScanOff = AlignUp(static_cast<uint64_t>(p.headGroups) * sendHaloGroupBytes);
  tiling->set_sendScanOff(sendScanOff);
  tiling->set_recvHaloOff(0ULL);
  tiling->set_recvScanOff(sendScanOff);

  const uint64_t sendSlots = (p.cpMode == 2U && p.cpSize > 1U) ? 2ULL : 1ULL;
  const uint64_t recvSlots = (p.cpMode == 2U && p.cpSize > 1U)
                                 ? static_cast<uint64_t>(scanRounds)
                                 : static_cast<uint64_t>(p.cpSize);
  *minSendBytes = sendScanOff + sendSlots * sendScanSlotBytes;
  *minRecvBytes = sendScanOff + recvSlots * sendScanSlotBytes;
}

inline uint64_t PopulateWorkspaceLayout(const KdaParsedAttrs &p, uint32_t numCubeCores,
                                        uint64_t sendScanSlotBytes,
                                        HyperMegaKdaLaunchTilingData *tiling) {
  uint64_t ws = 0ULL;
  auto allocWs = [&](uint64_t bytes) -> uint64_t {
    const uint64_t cur = ws;
    ws = AlignUp(ws + bytes);
    return cur;
  };
  const uint64_t numChunks = p.seqLocal / p.chunkSize;
  const uint64_t hcTotal = static_cast<uint64_t>(p.numHeads) * numChunks;
  const uint64_t seqHeadElems = static_cast<uint64_t>(p.numHeads) * p.seqLocal * p.d;
  const bool directCache = p.saveForBwd;

  tiling->set_wsFaOutOff(allocWs(512ULL));
  tiling->set_wsGaOutOff(allocWs(512ULL));
  tiling->set_wsBetaAllOff(allocWs(512ULL));
  tiling->set_wsEye16Off(allocWs(p.saveForBwd ? (1024ULL + 64ULL * 64ULL * 4ULL) : 1024ULL));
  tiling->set_wsGOutOff(allocWs(512ULL));
  tiling->set_wsLocalProjOff(allocWs(512ULL));

  tiling->set_wsQHatOff(allocWs(directCache ? 512ULL : (seqHeadElems * 2ULL)));
  tiling->set_wsKHatOff(allocWs(directCache ? 512ULL : (seqHeadElems * 2ULL)));
  tiling->set_wsVConvOff(allocWs(directCache ? 512ULL : (seqHeadElems * 2ULL)));
  tiling->set_wsVbetaOff(allocWs(512ULL));
  tiling->set_wsKbgOff(allocWs(512ULL));
  tiling->set_wsUOff(allocWs(directCache ? 512ULL : (hcTotal * p.chunkSize * p.d * 4ULL)));
  tiling->set_wsWOff(allocWs(directCache ? 512ULL : (hcTotal * p.chunkSize * p.d * 4ULL)));
  tiling->set_wsQgOff(allocWs(directCache ? 512ULL : (hcTotal * p.chunkSize * p.d * 4ULL)));
  tiling->set_wsKgOff(allocWs(directCache ? 512ULL : (hcTotal * p.chunkSize * p.d * 4ULL)));
  tiling->set_wsAkkOff(allocWs(512ULL));
  tiling->set_wsAqkOff(allocWs(directCache ? 512ULL : (hcTotal * p.chunkSize * p.chunkSize * 4ULL)));
  tiling->set_wsExpGLastOff(allocWs(directCache ? 512ULL : (hcTotal * p.d * 4ULL)));
  tiling->set_wsSubInOff(allocWs(static_cast<uint64_t>(numCubeCores) * 1088ULL * 1024ULL));
  tiling->set_wsSubOutOff(allocWs(512ULL));
  tiling->set_wsHOff(allocWs(512ULL));
  tiling->set_wsVnewOff(allocWs(512ULL));
  tiling->set_wsStateFp32Off(allocWs(512ULL));

  constexpr uint64_t kFwdScratchStride = 384ULL * 1024ULL;
  tiling->set_wsFwdHScratchStride(kFwdScratchStride);
  tiling->set_wsFwdHScratchOff(allocWs(static_cast<uint64_t>(numCubeCores) * kFwdScratchStride));
  tiling->set_wsOLocalSegOff(allocWs(512ULL));
  tiling->set_wsONormedOff(allocWs(512ULL));

  if (p.cpSize > 1U) {
    tiling->set_wsScanSelfOff(allocWs(sendScanSlotBytes));
    tiling->set_wsScanExclOff(allocWs(sendScanSlotBytes));
    tiling->set_wsScanTmpOff(allocWs(static_cast<uint64_t>(p.numHeads) * 3ULL * p.d * p.d * 4ULL));
  } else {
    tiling->set_wsScanSelfOff(allocWs(512ULL));
    tiling->set_wsScanExclOff(allocWs(512ULL));
    tiling->set_wsScanTmpOff(allocWs(512ULL));
  }
  return ws;
}

inline ge::graphStatus SaveTilingAndWorkspace(gert::TilingContext *context,
                                              platform_ascendc::PlatformAscendC &platform,
                                              uint64_t ws, HyperMegaKdaLaunchTilingData *tiling) {
  auto *wsSizes = context->GetWorkspaceSizes(1);
  auto *rawTiling = context->GetRawTilingData();
  if (wsSizes == nullptr || rawTiling == nullptr || rawTiling->GetData() == nullptr ||
      rawTiling->GetCapacity() < tiling->GetDataSize()) {
    return ge::GRAPH_FAILED;
  }
  wsSizes[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize()) +
               static_cast<size_t>(AlignUp(ws + 4ULL * 1024ULL * 1024ULL));
  tiling->SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  rawTiling->SetDataSize(tiling->GetDataSize());
  context->SetTilingKey(0);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  KdaParsedAttrs p{};
  if (!ParseAttrs(context, &p) || !ValidateDims(p)) {
    return ge::GRAPH_FAILED;
  }
  uint64_t rtBytes = 0ULL;
  uint64_t evElems = 0ULL;
  if (!ShapeSizeToU64(context->GetInputShape(18), &rtBytes) ||
      !ShapeSizeToU64(context->GetInputShape(19), &evElems)) {
    return ge::GRAPH_FAILED;
  }

  const uint32_t numChunks = p.seqLocal / p.chunkSize;
  const uint32_t scanRounds = (p.cpMode == 2U && p.cpSize > 1U) ? CeilLog2(p.cpSize) : 0U;
  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t numCubeCores = std::max<uint32_t>(1U, platform.GetCoreNumAic());
  context->SetBlockDim(numCubeCores);

  HyperMegaKdaLaunchTilingData tiling;
  tiling.set_seqLocal(p.seqLocal);
  tiling.set_seqFull(static_cast<uint32_t>(static_cast<uint64_t>(p.seqLocal) * p.cpSize));
  tiling.set_seqEff(p.seqLocal);
  tiling.set_hiddenSize(p.hiddenSize);
  tiling.set_numHeads(p.numHeads);
  tiling.set_numLocalHeads(p.numHeads);
  tiling.set_headDim(p.d);
  tiling.set_chunkSize(p.chunkSize);
  tiling.set_numChunks(numChunks);
  tiling.set_cpSize(p.cpSize);
  tiling.set_cpRank(p.cpRank);
  tiling.set_cpMode(p.cpMode);
  tiling.set_scanRounds(scanRounds);
  tiling.set_headGroups(p.headGroups);
  tiling.set_headsPerGroup(p.numHeads / p.headGroups);
  tiling.set_numSegs(p.numSegs);
  tiling.set_chunksPerSeg(numChunks / p.numSegs);
  tiling.set_projMTile(0U);
  tiling.set_oProjMTile(0U);
  tiling.set_useFullRankGate(p.useFullRankGate ? 1U : 0U);
  tiling.set_hasLowerBound(p.hasLowerBound ? 1U : 0U);
  tiling.set_lowerBoundBits(FloatToBits(p.lowerBound));
  tiling.set_normEpsBits(FloatToBits(p.normEps));
  tiling.set_scaleBits(FloatToBits(p.scale));
  tiling.set_numCubeCores(numCubeCores);
  tiling.set_saveForBwd(p.saveForBwd ? 1U : 0U);
  tiling.set_hasVarlen(p.hasVarlen ? 1U : 0U);

  uint64_t minSendBytes = 0ULL;
  uint64_t minRecvBytes = 0ULL;
  PopulateCommLayout(p, scanRounds, &tiling, &minSendBytes, &minRecvBytes);
  if (!ValidateInputBuffers(context, p, scanRounds, minSendBytes, minRecvBytes)) {
    return ge::GRAPH_FAILED;
  }

  const uint64_t ws = PopulateWorkspaceLayout(p, numCubeCores, tiling.get_sendScanSlotBytes(), &tiling);
  tiling.set_runtimeConfigBytes(rtBytes);
  tiling.set_eventCounterBytes(evElems * sizeof(int32_t));
  return SaveTilingAndWorkspace(context, platform, ws, &tiling);
}

}  // namespace

IMPL_OP_OPTILING(HyperMegaKda).Tiling(TilingFunc);

}  // namespace optiling
