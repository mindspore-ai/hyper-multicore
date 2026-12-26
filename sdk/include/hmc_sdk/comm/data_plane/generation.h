// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "sync.h"

namespace hyper_multicore::shmem::data_plane {
inline constexpr uint32_t kGenerationStride = kSignalSlotBytes / sizeof(int32_t);

// One persistent signal arena per independent barrier. The final slot is local.
__aicore__ inline int64_t generation_words(int64_t peers) {
  return (peers + 1) * kGenerationStride;
}

#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
__aicore__ inline int32_t current_generation(__gm__ int32_t *slots, int64_t peers) {
  AscendC::GlobalTensor<int32_t> current;
  current.SetGlobalBuffer(slots + peers * kGenerationStride, kGenerationStride);
  AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                  AscendC::DcciDst::CACHELINE_OUT>(current[0]);
  return current.GetValue(0);
}

// One caller per PE, in matching order. This rendezvous does not quiet outstanding DMA.
__aicore__ inline int32_t advance_generation(__gm__ int32_t *slots, int64_t peers, int64_t rank) {
  AscendC::GlobalTensor<int32_t> state;
  state.SetGlobalBuffer(slots, static_cast<uint32_t>(generation_words(peers)));
  const uint32_t index = static_cast<uint32_t>(peers) * kGenerationStride;
  const int32_t previous = current_generation(slots, peers);
  if (previous == INT32_MAX) AscendC::Trap();
  const int32_t generation = previous + 1;
  state.SetValue(index, generation);
  AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                  AscendC::DcciDst::CACHELINE_OUT>(state[index]);
  AscendC::PipeBarrier<PIPE_ALL>();

  uint32_t round = 0;
  for (int64_t distance = 1; distance < peers; distance *= 2, ++round) {
    const int64_t target = (rank + distance) % peers;
    __gm__ int32_t *signal_slot = slots + round * kGenerationStride;
    signal_set(signal_slot, generation, static_cast<int32_t>(target));
    signal_wait(signal_slot, CompareOp::GreaterEqual, generation);
  }
  return generation;
}
#endif
}  // namespace hyper_multicore::shmem::data_plane
