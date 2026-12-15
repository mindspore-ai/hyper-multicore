// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_MOE_REPLICA_WEIGHT_READY_H
#define HMC_MOE_REPLICA_WEIGHT_READY_H

#include "kernel_operator.h"
#include "gradient_band_producer.h"
#include "runtime/cycle_trace_recorder.h"
#include "runtime/runtime_config.hpp"

// MX shares the mapped FP32 adder, but has its own launch record and return protocol.
// Keep BF16-only code out of both MX translation units.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510) && \
    !defined(HMC_MX_INDEXED_FORWARD) && !defined(HMC_MX_INDEXED_BACKWARD)
#define HMC_BF16_REPLICA_ENABLED 1
#else
#define HMC_BF16_REPLICA_ENABLED 0
#endif

namespace MulticoreMoE {

using MulticoreRuntime::kReplicaFlagLineBytes;
using MulticoreRuntime::WaitReplicaEpoch;

// Match the first consumer in both BF16 and MXFP8. Forward begins
// with FC1 (W13) and backward begins with the activation gradient (W2).
__aicore__ inline uint32_t ReplicaProjection(bool backward, uint32_t index) {
  return backward ? 1 - index : index;
}

// Each pair is W13 then W2. Keep in sync with MegaMoE's diagnostic stage names.
enum class ReplicaTraceStage : uint32_t {
  WEIGHT_WAIT = 0x10100,
  OWNER_REDUCE = 0x10102,
  LONGEST_READY_WAIT = 0x10104,
  OWNER_DRAIN = 0x10106,
  ACK_PUBLISH = 0x10108,
  GUEST_ACK_WAIT = 0x1010a,
  WEIGHT_PUT = 0x1010c,
};

__aicore__ inline uint64_t ReplicaTraceCycle(const MulticoreRuntime::CycleTraceRecorder *trace) {
  return trace == nullptr ? 0 : static_cast<uint64_t>(AscendC::GetSystemCycle());
}

__aicore__ inline void RecordReplicaStage(MulticoreRuntime::CycleTraceRecorder *trace, ReplicaTraceStage stage,
                                          uint32_t projection, uint64_t start, uint64_t end,
                                          uint32_t index = 0, uint32_t owner = UINT32_MAX) {
  if (trace == nullptr) return;
  trace->Record(static_cast<uint32_t>(stage) + projection, UINT32_MAX, index, owner, start, end);
}

struct ReplicaGradientTrace {
  MulticoreRuntime::CycleTraceRecorder *recorder;
  uint32_t projection, physical_base;
  uint64_t longest_start = 0, longest_end = 0;
  uint32_t longest_band = 0, longest_owner = 0;

  __aicore__ inline uint64_t Now() const { return ReplicaTraceCycle(recorder); }
  __aicore__ inline void ObserveReadyWait(uint64_t start, uint32_t band, uint32_t owner) {
    if (recorder == nullptr) return;
    const auto end = Now();
    if (longest_start == 0 || end - start > longest_end - longest_start) {
      longest_start = start;
      longest_end = end;
      longest_band = band;
      longest_owner = owner;
    }
  }
  __aicore__ inline void Record(ReplicaTraceStage stage, uint64_t start, uint64_t end,
                                uint32_t index = 0, uint32_t owner = UINT32_MAX) const {
    RecordReplicaStage(recorder, stage, projection, start, end, index, owner);
  }
  __aicore__ inline void RecordReduction(uint64_t start, uint64_t end) const {
    Record(ReplicaTraceStage::OWNER_REDUCE, start, end);
    if (longest_start != 0) {
      Record(ReplicaTraceStage::LONGEST_READY_WAIT, longest_start, longest_end,
             longest_band, physical_base + longest_owner);
    }
  }
};

// Appended after the intact runtime and its explicit worker queues.
struct ReplicaLaunch {
  uint64_t magic, home, epoch;
  uint64_t ready[2], local[2], guest[2];
  uint64_t gradient;
  uint64_t role, bases, area, done;
};
constexpr uint64_t kReplicaLaunch = 0x4d4f4f4e45505752ULL;
constexpr uint32_t kReplicaLaunchVersion = 2;
static_assert(sizeof(ReplicaLaunch) == 112);

struct FrozenExpertBank {
  uint64_t magic, home, weight[2];
};
constexpr uint64_t kFrozenExpertBank = 0x48594d4f4542414eULL;
static_assert(sizeof(FrozenExpertBank) == 32);

__aicore__ inline uint64_t GetWeightExtensionOffset(GM_ADDR runtime) {
  using MulticoreRuntime::ATOMIC_ADD_VALUE_LEN;
  using MulticoreRuntime::WorkerQueue;
  using MulticoreRuntime::getAtomicAddValuesOffset;
  using MulticoreRuntime::usesExplicitWorkerQueues;
  uint64_t offset = getAtomicAddValuesOffset(runtime) + ATOMIC_ADD_VALUE_LEN * sizeof(int32_t);
  if (usesExplicitWorkerQueues(runtime)) {
    const auto header = reinterpret_cast<const __gm__ MulticoreRuntime::RuntimeHeader *>(runtime);
    offset += (header->num_workers / 2 + header->num_workers) * sizeof(WorkerQueue);
  }
  return (offset + 7) & ~7ULL;
}

__aicore__ inline const __gm__ ReplicaLaunch *GetReplicaLaunch(GM_ADDR runtime, GM_ADDR tiling) {
#if HMC_BF16_REPLICA_ENABLED
  const auto header = reinterpret_cast<const __gm__ MulticoreRuntime::RuntimeHeader *>(runtime);
  const uint64_t offset = GetWeightExtensionOffset(runtime);
  constexpr uint32_t kRuntimeBytesTilingIndex = 6;
  const uint64_t bytes = MulticoreRuntime::getExtraValueFromTiling(tiling, kRuntimeBytesTilingIndex);
  if (header->extension_offset == 0 && header->extension_version == 0 && bytes <= offset) return nullptr;
  if (header->extension_version != kReplicaLaunchVersion || header->extension_offset != offset) AscendC::Trap();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  if (bytes == offset + sizeof(FrozenExpertBank)) {
    const auto bank = reinterpret_cast<const __gm__ FrozenExpertBank *>(runtime + offset);
    if (bank->magic != kFrozenExpertBank || bank->home == 0) AscendC::Trap();
    return nullptr;
  }
  if (bytes != offset + sizeof(ReplicaLaunch) &&
      bytes != offset + sizeof(ReplicaLaunch) + sizeof(FrozenExpertBank)) AscendC::Trap();
#else
  if (bytes != offset + sizeof(ReplicaLaunch)) AscendC::Trap();
#endif
  const auto record = reinterpret_cast<const __gm__ ReplicaLaunch *>(runtime + offset);
  if (record->magic != kReplicaLaunch) AscendC::Trap();
  return record;
#else
  return nullptr;
#endif
}

__aicore__ inline const __gm__ FrozenExpertBank *GetFrozenExpertBank(
    GM_ADDR runtime, GM_ADDR tiling, const __gm__ ReplicaLaunch *replica) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  const auto offset = GetWeightExtensionOffset(runtime) + (replica == nullptr ? 0 : sizeof(ReplicaLaunch));
  if (MulticoreRuntime::getExtraValueFromTiling(tiling, 6) == offset + sizeof(FrozenExpertBank)) {
    const auto bank = reinterpret_cast<const __gm__ FrozenExpertBank *>(runtime + offset);
    if (bank->magic != kFrozenExpertBank || bank->home == 0) AscendC::Trap();
    return bank;
  }
#endif
  return nullptr;
}

__aicore__ inline uint32_t TrainableBankExpert(uint32_t expert, const __gm__ FrozenExpertBank *bank) {
  return bank != nullptr && expert >= 2 * bank->home ? expert - bank->home : expert;
}

__aicore__ inline GM_ADDR ReplicaWeight(GM_ADDR ordinary, uint64_t matrix_bytes, uint32_t expert,
                                       uint32_t projection, const __gm__ ReplicaLaunch *launch,
                                       bool single_group, MulticoreRuntime::CycleTraceRecorder *trace,
                                       uint32_t profile_owner) {
  if (launch == nullptr) return ordinary;
  if (!single_group || launch->epoch == 0 || launch->epoch > 0x7fffffff ||
      launch->local[projection] == 0 || launch->guest[projection] == 0 ||
      launch->ready[projection] == 0) AscendC::Trap();
  if (expert < launch->home) {
    return reinterpret_cast<GM_ADDR>(launch->local[projection] + expert * matrix_bytes);
  }
  const uint32_t slot = expert - launch->home;
  const auto start = ReplicaTraceCycle(trace);
  WaitReplicaEpoch(launch->ready[projection] + slot * kReplicaFlagLineBytes, launch->epoch);
  RecordReplicaStage(trace, ReplicaTraceStage::WEIGHT_WAIT, projection, start, ReplicaTraceCycle(trace),
                     slot, profile_owner);
  return reinterpret_cast<GM_ADDR>(launch->guest[projection] + slot * matrix_bytes);
}

__aicore__ inline GM_ADDR BankWeight(GM_ADDR ordinary, uint64_t matrix_bytes, uint32_t expert,
                                    uint32_t projection, const __gm__ ReplicaLaunch *replica,
                                    const __gm__ FrozenExpertBank *bank, bool single_group,
                                    MulticoreRuntime::CycleTraceRecorder *trace, uint32_t profile_owner) {
  if (bank != nullptr && expert >= bank->home && expert < 2 * bank->home) {
    if (!single_group) AscendC::Trap();
    return reinterpret_cast<GM_ADDR>(bank->weight[projection] + (expert - bank->home) * matrix_bytes);
  }
  return ReplicaWeight(ordinary, matrix_bytes, TrainableBankExpert(expert, bank), projection,
                       replica, single_group, trace, profile_owner);
}

}  // namespace MulticoreMoE

#endif  // HMC_MOE_REPLICA_WEIGHT_READY_H
