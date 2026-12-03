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

#include "common/mega_kda/bwd_cache_layout.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr uint64_t kAlignBytes = 512ULL;
constexpr uint64_t kMinBarrierStride = 16ULL;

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
  while (p < n) {
    p <<= 1;
    ++r;
  }
  return r;
}

inline bool ParseGradAttrs(const gert::TilingContext *context, KdaGradAttrs *p) {
  const auto *doShape = context->GetInputShape(0);
  const auto *attrs = context->GetAttrs();
  if (doShape == nullptr || attrs == nullptr) {
    return false;
  }
  const auto &ds = doShape->GetStorageShape();
  if (ds.GetDimNum() == 3 && ds.GetDim(0) == 1 && ds.GetDim(1) > 0) {
    p->seqLocal = static_cast<uint32_t>(ds.GetDim(1));
  } else if (ds.GetDimNum() == 2 && ds.GetDim(0) > 0) {
    p->seqLocal = static_cast<uint32_t>(ds.GetDim(0));
  } else {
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

  p->numHeads = static_cast<uint32_t>(std::max<int64_t>(0, getInt(0, 16)));
  p->d = static_cast<uint32_t>(std::max<int64_t>(0, getInt(1, 128)));
  p->chunkSize = static_cast<uint32_t>(std::max<int64_t>(0, getInt(2, 64)));
  p->cpSize = static_cast<uint32_t>(std::max<int64_t>(0, getInt(3, 1)));
  p->cpRank = static_cast<uint32_t>(std::max<int64_t>(0, getInt(4, 0)));
  p->cpMode = static_cast<uint32_t>(std::max<int64_t>(0, getInt(5, 0)));
  p->hasLowerBound = getBool(6, true);
  p->lowerBound = getFloat(7, -5.0f);
  p->normEps = getFloat(8, 1e-6f);
  p->scale = getFloat(9, 1.0f / std::sqrt(128.0f));
  p->hasVarlen = getBool(10, false);
  return true;
}

inline bool ValidateGradDims(const KdaGradAttrs &p) {
  if (p.cpSize == 0U || p.cpRank >= p.cpSize || p.cpMode > 2U) {
    return false;
  }
  if (p.d != 128U || p.chunkSize != 64U || p.numHeads == 0U || (p.numHeads & 1U) != 0U) {
    return false;
  }
  return p.seqLocal > 0U && (p.seqLocal % p.chunkSize) == 0U;
}

inline bool ValidateGradCommBuffers(const gert::TilingContext *context, const KdaGradAttrs &p,
                                    uint64_t haloBytes, uint64_t scanSlotBytes, uint32_t scanRounds) {
  if (p.cpSize <= 1U) {
    return true;
  }
  const auto *sendShape = context->GetInputShape(14);
  const auto *recvShape = context->GetInputShape(15);
  const auto *eventShape = context->GetInputShape(16);
  const uint64_t sendSlots = (p.cpMode == 2U) ? 2ULL : 1ULL;
  const uint64_t recvSlots = (p.cpMode == 2U) ? static_cast<uint64_t>(scanRounds)
                                              : static_cast<uint64_t>(p.cpSize);
  const uint64_t minSend = haloBytes + sendSlots * scanSlotBytes;
  const uint64_t minRecv = haloBytes + recvSlots * scanSlotBytes;
  const uint64_t minEv = 2ULL * static_cast<uint64_t>(p.cpSize + 1U) * kMinBarrierStride * sizeof(int32_t);
  return static_cast<uint64_t>(sendShape->GetStorageShape().GetShapeSize()) >= minSend &&
         static_cast<uint64_t>(recvShape->GetStorageShape().GetShapeSize()) >= minRecv &&
         static_cast<uint64_t>(eventShape->GetStorageShape().GetShapeSize()) * sizeof(int32_t) >= minEv;
}

inline bool ValidateGradInputs(const gert::TilingContext *context, const KdaGradAttrs &p,
                               uint64_t haloBytes, uint64_t scanSlotBytes, uint32_t scanRounds) {
  if (!ValidateGradDims(p)) {
    return false;
  }
  for (size_t idx = 13; idx <= 17; ++idx) {
    if (context->GetInputShape(idx) == nullptr) {
      return false;
    }
  }
  const uint64_t needCache = MegaKdaCache::ComputeLayout(p.seqLocal, p.numHeads, p.d, p.chunkSize).totalBytes;
  if (static_cast<uint64_t>(context->GetInputShape(13)->GetStorageShape().GetShapeSize()) < needCache) {
    return false;
  }
  if (!ValidateGradCommBuffers(context, p, haloBytes, scanSlotBytes, scanRounds)) {
    return false;
  }
  if (p.hasVarlen) {
    const uint64_t numChunks = p.seqLocal / p.chunkSize;
    const uint64_t needVarlen = static_cast<uint64_t>(p.seqLocal) + ((numChunks + 7ULL) & ~7ULL);
    if (static_cast<uint64_t>(context->GetInputShape(17)->GetStorageShape().GetShapeSize()) < needVarlen) {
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
  tiling->set_wsDwOff(allocWs(hc * C * d * 4ULL));
  tiling->set_wsDgammaOff(allocWs(hc * d * 4ULL));
  tiling->set_wsBwdHScratchOff(allocWs(static_cast<uint64_t>(numCubeCores) * 512ULL * 1024ULL));
  tiling->set_wsBwdRingOff(allocWs(static_cast<uint64_t>(numCubeCores) * 1536ULL * 1024ULL));
  tiling->set_wsDSiluOff(allocWs(3ULL * S * D * 2ULL));
  tiling->set_wsDuOff(allocWs(3ULL * S * D * 2ULL));
  tiling->set_wsPartialNormOff(allocWs(static_cast<uint64_t>(numAiv) * d * 4ULL));
  const uint64_t aLogStride = AlignUp(H * 4ULL, 32ULL);
  tiling->set_wsPartialALogOff(allocWs(static_cast<uint64_t>(numAiv) * aLogStride));
  tiling->set_wsPartialDtBiasOff(allocWs(static_cast<uint64_t>(numAiv) * D * 4ULL));

  const uint32_t hTile = ((p.numHeads & 3U) == 0U && (p.numHeads / 4U) <= numAiv) ? 4U : 1U;
  const uint32_t numGroups = p.numHeads / hTile;
  const uint32_t slicesPerGroup = std::max<uint32_t>(1U, numAiv / numGroups);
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
  return ws;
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
  if (!ValidateGradInputs(context, p, haloBytes, scanSlotBytes, scanRounds)) {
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
  tiling.set_numCubeCores(numCubeCores);
  tiling.set_hasVarlen(p.hasVarlen ? 1U : 0U);
  tiling.set_sendHaloOff(0ULL);
  tiling.set_recvHaloOff(0ULL);
  tiling.set_sendScanOff(haloBytes);
  tiling.set_recvScanOff(haloBytes);
  tiling.set_scanHalfBytes(scanHalfBytes);
  tiling.set_scanSlotBytes(scanSlotBytes);
  const auto *eventShape = context->GetInputShape(16);
  tiling.set_eventCounterBytes(static_cast<uint64_t>(eventShape->GetStorageShape().GetShapeSize()) * sizeof(int32_t));

  const uint64_t ws = PopulateGradWorkspace(p, numCubeCores, scanSlotBytes, &tiling);

  auto *rawTiling = context->GetRawTilingData();
  size_t *workspaces = context->GetWorkspaceSizes(1);
  if (rawTiling == nullptr || rawTiling->GetData() == nullptr ||
      rawTiling->GetCapacity() < tiling.GetDataSize() || workspaces == nullptr) {
    return ge::GRAPH_FAILED;
  }
  tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  rawTiling->SetDataSize(tiling.GetDataSize());
  workspaces[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize()) + static_cast<size_t>(ws);
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(HyperMegaKdaGrad).Tiling(TilingFunc);

}  // namespace optiling
