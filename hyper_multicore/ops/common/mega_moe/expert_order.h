// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __NPU_ARCH__ == 2201 || HMC_UTILITY_ARCH == 2201 || defined(HMC_INDEXED_ARCH22)
#define HMC_ORDER_FN __aicore__
#else
#include "simt_api/asc_simt.h"
#define HMC_ORDER_FN __simt_callee__
#endif

namespace MulticoreMx::route {
using RouteIds = __gm__ const int32_t *;

HMC_ORDER_FN inline int64_t ExpertId(RouteIds ids, bool wide, int slot) {
  return wide ? reinterpret_cast<__gm__ const int64_t *>(ids)[slot] : ids[slot];
}

// Stable rank within a token. Slots can belong to different workers, so only
// read immutable IDs and write each final Combine row directly to its owner.
HMC_ORDER_FN inline int ExpertOrderSlot(RouteIds ids, bool wide, int slot, int topk, int64_t id) {
  const int first = slot / topk * topk;
  int position = first;
  for (int j = first; j < first + topk; ++j) {
    const int64_t other = ExpertId(ids, wide, j);
    position += other < id || (other == id && j < slot);
  }
  return position;
}
}  // namespace MulticoreMx::route
#undef HMC_ORDER_FN
