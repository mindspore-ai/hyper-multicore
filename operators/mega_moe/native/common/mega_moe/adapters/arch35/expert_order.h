// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "simt_api/asc_simt.h"

namespace MulticoreMx::route {
using RouteIds = __gm__ const int32_t *;

__simt_callee__ inline int64_t ExpertId(RouteIds ids, bool wide, int slot) {
  return wide ? reinterpret_cast<__gm__ const int64_t *>(ids)[slot] : ids[slot];
}

// Stable rank within a token. Slots can belong to different workers, so only
// read immutable IDs and write each final Combine row directly to its owner.
__simt_callee__ inline int ExpertOrderSlot(RouteIds ids, bool wide, int slot, int topk, int64_t id) {
  const int first = slot / topk * topk;
  int position = first;
  for (int j = first; j < first + topk; ++j) {
    const int64_t other = ExpertId(ids, wide, j);
    position += other < id || (other == id && j < slot);
  }
  return position;
}
}  // namespace MulticoreMx::route
