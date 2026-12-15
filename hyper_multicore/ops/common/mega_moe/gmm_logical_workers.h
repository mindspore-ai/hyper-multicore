// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#ifndef HYPER_MULTICORE_GMM_LOGICAL_WORKERS_H_
#define HYPER_MULTICORE_GMM_LOGICAL_WORKERS_H_
#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
#define MULTICORE_GMM_LANE_INLINE __aicore__ inline
#else
#define MULTICORE_GMM_LANE_INLINE inline
#endif

namespace MulticoreGmm {
MULTICORE_GMM_LANE_INLINE uint32_t RotateLogicalCube(uint32_t lane, uint32_t expert,
                                                    uint64_t blocks, uint32_t cubes) {
  // A local permutation preserves tile ownership even when expert sizes differ.
  const uint32_t shift = static_cast<uint32_t>((expert * (blocks % cubes)) % cubes);
  return (lane + cubes - shift) % cubes;
}
}  // namespace MulticoreGmm
#undef MULTICORE_GMM_LANE_INLINE
#endif
