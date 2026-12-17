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

#ifndef HYPER_MEGA_KDA_STATE_STRIPE_H
#define HYPER_MEGA_KDA_STATE_STRIPE_H

#include "kernel_operator.h"
#include "data_plane/sync.h"

namespace MegaKdaStateStripe {

// One cache line per producer/round and stripe. The final two sets of
// (cp + 1) lines belong to the invocation barriers. Both directions use the
// same numbering, and every writer signals only after completing its stripe.
__aicore__ inline uint32_t Count(uint32_t heads, uint32_t cp, uint32_t workers, bool prefix,
                                 uint32_t rounds, uint64_t eventBytes) {
  const uint32_t keys = prefix ? rounds : cp;
  const uint64_t reserved = 2ULL * (cp + 1U) + 1U;
  if (heads < 32U || cp < 2U || keys == 0U || eventBytes / 64U <= reserved) {
    return 1U;
  }
  const uint32_t capacity = static_cast<uint32_t>((eventBytes / 64U - reserved) / keys);
  const uint32_t available = prefix ? workers : workers / (cp - 1U);
  const uint32_t cap = prefix ? 32U : 4U;
  const uint32_t lanes = available < cap ? available : cap;
  const uint32_t count = capacity < lanes ? capacity : lanes;
  return count == 0U ? 1U : count;
}

__aicore__ inline uint64_t Offset(uint64_t bytes, uint32_t stripe, uint32_t count) {
  return (bytes / 512U * stripe / count) * 512U;
}

__aicore__ inline uint64_t Signal(uint32_t key, uint32_t stripe, uint32_t keys) {
  return 16ULL * (1ULL + key + static_cast<uint64_t>(stripe) * keys);
}

// Wait only for the producer about to be consumed. The fast path keeps
// its receive slots immutable through the completion barrier.
__aicore__ inline void WaitProducer(GM_ADDR events, uint32_t rank, uint32_t cp, uint32_t stripes,
                                    int32_t generation, uint32_t first, uint32_t step) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  for (uint32_t stripe = first; stripe < stripes; stripe += step) {
    hyper_multicore::shmem::data_plane::signal_wait(reinterpret_cast<__gm__ int32_t *>(events) + Signal(rank, stripe, cp),
                               hyper_multicore::shmem::data_plane::CompareOp::GreaterEqual, generation);
  }
#endif
}

}  // namespace MegaKdaStateStripe

#endif  // HYPER_MEGA_KDA_STATE_STRIPE_H
