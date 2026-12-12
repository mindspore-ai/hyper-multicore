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

#ifndef HYPER_MEGA_KDA_HEAD_SCHEDULE_H
#define HYPER_MEGA_KDA_HEAD_SCHEDULE_H

#include "kernel_operator.h"

namespace MegaKdaHeadSchedule {

// The first heads - cores workers own a second head. No worker owns a third.
__aicore__ inline bool PartialPairWave(uint32_t heads, uint32_t cores) {
  return cores < heads && heads < 2U * cores;
}

// Every worker must execute the same number of SyncAll calls. Find the smallest
// complete set of waves, keeping at least eight chunks between migrations.
// If the schedule cannot be balanced, retain the unsplit, barrier-free scan.
__aicore__ inline uint32_t Segments(uint32_t heads, uint32_t cores, uint32_t chunks) {
  if (!PartialPairWave(heads, cores)) return 1U;
  constexpr uint32_t minChunks = 8U;
  for (uint32_t parts = 2U; parts <= chunks / minChunks; ++parts) {
    if ((parts * heads) % cores == 0U) return parts;
  }
  return 1U;
}

struct Segment {
  uint32_t head;
  uint32_t begin;
  uint32_t end;
};

__aicore__ inline Segment Job(uint32_t job, uint32_t heads, uint32_t chunks, uint32_t parts) {
  if (parts == 1U) return {job, 0U, chunks};
  const uint32_t part = job / heads;
  return {job % heads, part * chunks / parts, (part + 1U) * chunks / parts};
}

// The B2 UB cache has four rows per lane, spaced eight heads apart. A lane
// advances by 2 * cores modulo heads, so the residue must stay invariant.
__aicore__ inline bool FitsBiasCache(uint32_t heads, uint32_t cores) {
  return heads == 4U * 8U && PartialPairWave(heads, cores) && (2U * cores) % 8U == 0U;
}

}  // namespace MegaKdaHeadSchedule

#endif  // HYPER_MEGA_KDA_HEAD_SCHEDULE_H
