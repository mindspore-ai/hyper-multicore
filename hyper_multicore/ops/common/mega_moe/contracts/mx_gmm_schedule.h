// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_MX_GMM_SCHEDULE_H_
#define HYPER_MULTICORE_MX_GMM_SCHEDULE_H_

#include "mx_gmm_descriptor.h"

namespace MulticoreMx {
HMC_MOE_INLINE uint32_t MxTileCount(uint32_t size, uint32_t tile) {
  return size / tile + (size % tile != 0);
}

// TN first claims two complete tiles one Cube round apart. Leave at least
// the last third for individual claims, so late Cubes need no paired work.
HMC_MOE_INLINE uint32_t MxPairedClaims(uint32_t blocks, uint32_t cores) {
  return blocks / cores / 3 * cores;
}

HMC_MOE_INLINE uint32_t MxClaimBlock(uint32_t ticket, uint32_t pairs, uint32_t cores, uint32_t& second) {
  if (ticket >= pairs) return ticket + pairs;
  const uint32_t first = ticket + ticket / cores * cores;
  second = first + cores;
  return first;
}

// Give each physical Cube consecutive dA then dX ticket ranges across
// nonempty experts. Both projections use the same M tile and group list.
template <class Groups>
HMC_MOE_INLINE uint32_t MxNtLane(const MxGmmDescriptor& r, Groups groups) {
  const uint32_t slot = r.group_list_offset / sizeof(int64_t);
  const uint32_t columns = MxTileCount(r.n, r.base_n);
  const uint32_t peer = MxGmmScheduleArgument(r.flags);
  uint64_t prefix = 0;
  uint64_t start = 0;
  for (uint32_t i = 0; i < slot; ++i) {
    const uint64_t end = groups[i];
    prefix += MxTileCount(static_cast<uint32_t>(end - start), r.base_m);
    start = end;
  }
  uint64_t before = prefix * (columns + peer);
  if (DecodeMxGmmSchedule(r.flags) == MxGmmSchedule::NT_SECOND) {
    before += static_cast<uint64_t>(MxTileCount(r.m, r.base_m)) * peer;
  }
  return (r.cube_index + r.cube_count - before % r.cube_count) % r.cube_count;
}
}  // namespace MulticoreMx
#endif
