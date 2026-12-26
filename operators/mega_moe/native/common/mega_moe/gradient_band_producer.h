// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_MOE_GRADIENT_BAND_PRODUCER_H
#define HMC_MOE_GRADIENT_BAND_PRODUCER_H

#include "kernel_operator.h"

namespace MulticoreRuntime {

constexpr uint64_t kReplicaFlagLineBytes = 64;
constexpr uint64_t kA3EpochPollCycles = 50;

__aicore__ inline void PublishReplicaEpoch(GM_ADDR address, int32_t epoch) {
  AscendC::GlobalTensor<int32_t> flag;
  flag.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(address), 1);
  AscendC::PipeBarrier<PIPE_ALL>();
  flag.SetValue(0, epoch);
  AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                    AscendC::DcciDst::CACHELINE_OUT>(flag);
  AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void WaitReplicaEpoch(uint64_t address, uint64_t epoch) {
  const auto word = reinterpret_cast<const __gm__ volatile int32_t *>(address);
  AscendC::GlobalTensor<int32_t> flag;
  flag.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(address), 1);
  AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                    AscendC::DcciDst::CACHELINE_OUT>(flag);
  uint64_t refreshed = AscendC::GetSystemCycle();
  while (*word < static_cast<int32_t>(epoch)) {
    // Keep waiting lanes from continuously invalidating cache lines while a
    // peer SDMA write or producer tile is in flight.
    const uint64_t now = AscendC::GetSystemCycle();
    if (now - refreshed >= kA3EpochPollCycles) {
      AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                        AscendC::DcciDst::CACHELINE_OUT>(flag);
      refreshed = now;
    }
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}

class GradientBandProducer {
 public:
  static constexpr uint32_t kMaxBands = 64;

  __aicore__ inline void Set(GM_ADDR flags, int32_t epoch, uint32_t band_rows) {
    flags_ = flags;
    epoch_ = epoch;
    band_rows_ = band_rows;
  }

  __aicore__ inline bool Enabled() const { return flags_ != nullptr; }

  __aicore__ inline void Begin(uint32_t rows, uint32_t core, uint32_t cores) {
    if (band_rows_ == 0 || rows == 0 || epoch_ <= 0 || core >= cores) {
      AscendC::Trap();
    }
    bands_ = (rows + band_rows_ - 1) / band_rows_;
    core_ = core;
    cores_ = cores;
    if (bands_ > kMaxBands) {
      AscendC::Trap();
    }
    for (uint32_t band = 0; band < bands_; ++band) {
      pending_[band] = 0;
    }
  }

  __aicore__ inline void Expect(uint32_t row, uint32_t rows) {
    if (rows == 0) AscendC::Trap();
    const uint32_t last = (row + rows - 1) / band_rows_;
    if (last >= bands_) AscendC::Trap();
    for (uint32_t band = row / band_rows_; band <= last; ++band) {
      ++pending_[band];
    }
  }

  __aicore__ inline void PublishEmpty() {
    for (uint32_t band = 0; band < bands_; ++band) {
      if (pending_[band] == 0) {
        Publish(band);
      }
    }
  }

  __aicore__ inline void Retire(uint32_t row, uint32_t rows) {
    if (rows == 0) AscendC::Trap();
    const uint32_t first = row / band_rows_;
    const uint32_t last = (row + rows - 1) / band_rows_;
    if (last >= bands_) AscendC::Trap();
    bool publish = false;
    for (uint32_t band = first; band <= last; ++band) {
      if (pending_[band] == 0) {
        AscendC::Trap();
      }
      publish = --pending_[band] == 0 || publish;
    }
    if (!publish) {
      return;
    }
    // IterateAll<false> can return before the final GM output. This is the
    // installed MatmulClient::WaitIterateAll FIX_MTE2 completion boundary.
    auto event = GetTPipePtr()->AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(event);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(event);
    GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(event);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t band = first; band <= last; ++band) {
      if (pending_[band] == 0) {
        Publish(band);
      }
    }
  }

 private:
  __aicore__ inline void Publish(uint32_t band) {
    const uint64_t offset = (static_cast<uint64_t>(band) * cores_ + core_) * kReplicaFlagLineBytes;
    PublishReplicaEpoch(flags_ + offset, epoch_);
  }

  GM_ADDR flags_ = nullptr;
  int32_t epoch_ = 0;
  uint32_t band_rows_ = 0;
  uint32_t bands_ = 0;
  uint32_t core_ = 0;
  uint32_t cores_ = 0;
  uint32_t pending_[kMaxBands];
};

}  // namespace MulticoreRuntime

#endif  // HMC_MOE_GRADIENT_BAND_PRODUCER_H
