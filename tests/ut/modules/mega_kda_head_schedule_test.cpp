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

#include <cassert>
#include <cstdint>
#include <vector>

#include "hyper_multicore/ops/common/mega_kda/head_schedule.h"

namespace {
namespace Schedule = MegaKdaHeadSchedule;

void CheckSchedule(uint32_t heads, uint32_t cores) {
  constexpr uint32_t chunks = 64U;
  const uint32_t parts = Schedule::Segments(heads, cores, chunks);
  assert(parts >= 1U && parts <= chunks);
  if (parts > 1U) {
    assert(heads > cores && (parts * heads) % cores == 0U);
  }

  std::vector<uint32_t> next(heads);
  std::vector<uint32_t> waves(cores);
  for (uint32_t job = 0; job < heads * parts; ++job) {
    const auto seg = Schedule::Job(job, heads, chunks, parts);
    assert(seg.head < heads && seg.begin == next[seg.head]);
    assert(seg.begin < seg.end && seg.end <= chunks);
    next[seg.head] = seg.end;
    ++waves[job % cores];
  }
  for (auto end : next) assert(end == chunks);
  if (parts > 1U) {
    for (auto count : waves) assert(count == waves.front());
  }

  if (Schedule::FitsBiasCache(heads, cores)) {
    for (uint32_t job = 0; job < heads / 2U * chunks; ++job) {
      for (uint32_t lane = 0; lane < 2U; ++lane) {
        const uint32_t head = 2U * (job % (heads / 2U)) + lane;
        const uint32_t worker = 2U * (job % cores) + lane;
        assert(head / 8U < 4U && head % 8U == worker % 8U);
      }
    }
  }
}
}  // namespace

int main() {
  assert(Schedule::PartialPairWave(32, 20) && Schedule::PartialPairWave(32, 24));
  assert(!Schedule::PartialPairWave(32, 16) && !Schedule::PartialPairWave(32, 32));
  assert(Schedule::Segments(32, 20, 64) == 5U);
  assert(Schedule::Segments(32, 24, 64) == 3U);
  assert(Schedule::Segments(32, 23, 64) == 1U);
  assert(Schedule::FitsBiasCache(32, 20) && Schedule::FitsBiasCache(32, 24));
  assert(!Schedule::FitsBiasCache(32, 22));
  for (uint32_t heads = 2U; heads <= 128U; heads += 2U) {
    for (uint32_t cores = 1U; cores <= 64U; ++cores) CheckSchedule(heads, cores);
  }
  return 0;
}
