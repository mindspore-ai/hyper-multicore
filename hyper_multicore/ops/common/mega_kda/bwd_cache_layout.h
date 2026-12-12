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

#ifndef HYPER_MEGA_KDA_BWD_CACHE_LAYOUT_H
#define HYPER_MEGA_KDA_BWD_CACHE_LAYOUT_H

#include <stdint.h>

#if defined(__CCE_AICORE__) || defined(__DAV_C220__) || defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
#define MEGA_KDA_CACHE_INLINE __aicore__ inline
#else
#define MEGA_KDA_CACHE_INLINE inline
#endif

namespace MegaKdaCache {

// Shared by training forward and backward. Inference has no activation cache.
constexpr uint32_t kMaxTrainingTokens = 1U << 20;

struct Layout {
  uint64_t qNormOff;
  uint64_t kNormOff;
  uint64_t vConvOff;
  uint64_t qRstdOff;
  uint64_t kRstdOff;
  uint64_t gCumOff;
  uint64_t mInvOff;
  uint64_t aqkOff;
  uint64_t wOff;
  uint64_t uOff;
  uint64_t qgOff;
  uint64_t kgOff;
  uint64_t expGLastOff;
  uint64_t hChunksOff;
  uint64_t vNewOff;
  uint64_t oAttnOff;
  uint64_t oRstdOff;
  uint64_t haloQkvOff;
  uint64_t aRankOff;
  uint64_t totalBytes;
};

MEGA_KDA_CACHE_INLINE uint64_t Align512(uint64_t x) {
  return (x + 511ULL) & ~511ULL;
}

MEGA_KDA_CACHE_INLINE uint64_t NextAlignedOff(uint64_t *off, uint64_t bytes) {
  const uint64_t cur = *off;
  *off = Align512(cur + bytes);
  return cur;
}

MEGA_KDA_CACHE_INLINE Layout ComputeLayout(uint32_t seqLocal, uint32_t numHeads,
                                           uint32_t headDim, uint32_t chunkSize) {
  Layout L{};
  const uint64_t S = static_cast<uint64_t>(seqLocal);
  const uint64_t H = static_cast<uint64_t>(numHeads);
  const uint64_t d = static_cast<uint64_t>(headDim);
  const uint64_t C = static_cast<uint64_t>(chunkSize);
  const uint64_t NT = S / C;
  const uint64_t hc = H * NT;
  uint64_t off = 0ULL;
  L.qNormOff = NextAlignedOff(&off, H * S * d * 2ULL);
  L.kNormOff = NextAlignedOff(&off, H * S * d * 2ULL);
  L.vConvOff = NextAlignedOff(&off, H * S * d * 2ULL);
  L.qRstdOff = NextAlignedOff(&off, H * S * 4ULL);
  L.kRstdOff = NextAlignedOff(&off, H * S * 4ULL);
  L.gCumOff = NextAlignedOff(&off, hc * C * d * 4ULL);
  L.mInvOff = NextAlignedOff(&off, hc * C * C * 4ULL);
  L.aqkOff = NextAlignedOff(&off, hc * C * C * 4ULL);
  L.wOff = NextAlignedOff(&off, hc * C * d * 4ULL);
  L.uOff = NextAlignedOff(&off, hc * C * d * 4ULL);
  L.qgOff = NextAlignedOff(&off, hc * C * d * 4ULL);
  L.kgOff = NextAlignedOff(&off, hc * C * d * 4ULL);
  L.expGLastOff = NextAlignedOff(&off, hc * d * 4ULL);
  L.hChunksOff = NextAlignedOff(&off, hc * d * d * 4ULL);
  L.vNewOff = NextAlignedOff(&off, hc * C * d * 4ULL);
  L.oAttnOff = NextAlignedOff(&off, hc * C * d * 2ULL);
  L.oRstdOff = NextAlignedOff(&off, H * S * 4ULL);
  L.haloQkvOff = NextAlignedOff(&off, 3ULL * 3ULL * H * d * 2ULL);
  L.aRankOff = NextAlignedOff(&off, H * d * d * 4ULL);
  L.totalBytes = off;
  return L;
}

}  // namespace MegaKdaCache

#undef MEGA_KDA_CACHE_INLINE

#endif  // HYPER_MEGA_KDA_BWD_CACHE_LAYOUT_H
