// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common/mega_moe/transport_task.h"
#include "shmem.h"

namespace MulticoreMoE {
// Generation-separated source readiness and read completion are an MoE
// distributed-buffer protocol, independent of task queue selection.
struct InvocationProtocol {
 private:
  template <class Worker>
  __aicore__ static inline __gm__ int32_t *Credits(Worker &worker, uint64_t peers) {
    const auto offset = MulticoreRuntime::getRoceCreditsOffset(worker.runtime_event_capacity, peers);
    return reinterpret_cast<__gm__ int32_t *>(worker.input_list[Worker::EVENT_IDX] + offset);
  }

 public:
  template <class Worker>
  __aicore__ static inline int32_t ReceivedCredits(Worker &worker, uint32_t event) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
    using MulticoreRuntime::EventDesc;
    using MulticoreRuntime::EventType;
    using MulticoreRuntime::getAllEventsOffset;
    using MulticoreRuntime::getExtraValueFromTiling;
    using MulticoreRuntime::usesRoceCredits;
    if (usesRoceCredits(worker.runtimeConfigPtr)) {
      const auto *events =
        reinterpret_cast<__gm__ EventDesc *>(worker.runtimeConfigPtr + getAllEventsOffset(worker.runtimeConfigPtr));
      if (events[event].event_type == EventType::EVENT_ROCE_CREDIT) {
        const uint64_t peers = getExtraValueFromTiling(worker.input_list[Worker::TILING_IDX], 1);
        auto *credit = Credits(worker, peers) + event;
        int32_t total = 0;
        for (uint64_t peer = 0; peer < peers; ++peer, credit += worker.runtime_event_capacity) {
          dcci_cachelines(reinterpret_cast<GM_ADDR>(credit), sizeof(int32_t));
          total += *reinterpret_cast<__gm__ volatile int32_t *>(credit);
        }
        return total;
      }
    }
#endif
    return 0;
  }

  template <typename T, class Worker>
  __aicore__ static inline bool TransferRoce(Worker &worker, const MulticoreRuntime::TaskDesc &task) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(__DAV_C220_CUBE__)
    using MulticoreRuntime::getExtraValueFromTiling;
    using MulticoreRuntime::TaskType;
    using MulticoreRuntime::usesRoceCredits;
    const bool put = task.task_type == TaskType::TASK_SHMEM_PUT_MEM_SIGNAL;
    if (!usesRoceCredits(worker.runtimeConfigPtr) || (!put && task.task_type != TaskType::TASK_SHMEM_GET_MEM)) {
      return false;
    }
    const auto metadata = worker.input_list[Worker::TILING_IDX];
    const uint64_t peers = getExtraValueFromTiling(metadata, 1);
    if (task.task_split_num < peers || task.task_split_num % peers != 0) AscendC::Trap();
    const auto peer = task.task_index / (task.task_split_num / peers);
    if (!plane::uses_roce(peer)) return false;
    ExecuteTransfer<T>(task, worker.input_list, metadata, worker.input_list[Worker::EVENT_IDX], true);
    if (put) {
      // RoCE on arch22 has no remote int32 ADD. The sole QP owner sends
      // its cumulative count into a slot owned by this source on the receiver.
      const uint64_t stride = worker.runtime_event_capacity;
      auto *credits = Credits(worker, peers);
      auto *sent = credits + (peers + peer) * stride + task.trigger_event;
      dcci_cachelines(reinterpret_cast<GM_ADDR>(sent), sizeof(int32_t));
      const uint32_t completed = static_cast<uint32_t>(++*sent);
      dcci_cachelines(reinterpret_cast<GM_ADDR>(sent), sizeof(int32_t));
      // A zero threshold publishes immediately. Combine counts even empty fragments
      // but publishes only after this peer's final payload and optional probability.
      if (completed < task.extra_value_0) return true;
      AscendC::PipeBarrier<PIPE_ALL>();
      auto *received = credits + plane::my_pe() * stride + task.trigger_event;
      plane::put_complete<int32_t>(reinterpret_cast<GM_ADDR>(received), reinterpret_cast<GM_ADDR>(sent), 1, peer,
                                   plane::TransferEngine::Roce);
    }
    return true;
#else
    return false;
#endif
  }

  template <class Worker>
  __aicore__ static inline void Publish(Worker &worker, const MulticoreRuntime::ReadyHandshakeMeta &meta,
                                        bool completion) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
    using MulticoreRuntime::DATA_CACHE_LINE_SIZE;
    using MulticoreRuntime::getExtraValueFromTiling;
    using MulticoreRuntime::INT32_T_SIZE;
    int64_t ep = getExtraValueFromTiling(worker.input_list[Worker::TILING_IDX], 1);
    int64_t rank = getExtraValueFromTiling(worker.input_list[Worker::TILING_IDX], 0) % ep;
    constexpr uint32_t ready_stride = DATA_CACHE_LINE_SIZE / INT32_T_SIZE;
    __gm__ int32_t *ready = (__gm__ int32_t *)(worker.input_list[Worker::EVENT_IDX]) + worker.runtime_event_capacity;
    if (completion) {
      ready += (ep + 1) * ready_stride;
    }

    GlobalTensor<int32_t> ready_state;
    ready_state.SetGlobalBuffer(ready, static_cast<uint32_t>((ep + 1) * ready_stride));
    uint32_t generation_index = static_cast<uint32_t>(ep) * ready_stride;
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
      ready_state[generation_index]);
    int32_t previous_generation = ready_state.GetValue(generation_index);
    if (previous_generation == INT32_MAX) {
      AscendC::Trap();
    }
    int32_t generation = previous_generation + 1;
    ready_state.SetValue(generation_index, generation);
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
      ready_state[generation_index]);
    PipeBarrier<PIPE_ALL>();

    uint32_t round = 0;
    for (int64_t distance = 1; distance < ep; distance *= 2, ++round) {
      int64_t target = (rank + distance) % ep;
      __gm__ int32_t *round_ready = ready + round * ready_stride;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
      if (MulticoreRuntime::usesRoceCredits(worker.runtimeConfigPtr) && plane::uses_roce(target)) {
        plane::put_complete<int32_t>(reinterpret_cast<GM_ADDR>(round_ready),
                                     reinterpret_cast<GM_ADDR>(ready + generation_index), 1, target,
                                     plane::TransferEngine::Roce);
      } else {
#endif
        aclshmemx_signal_op(round_ready, generation, ACLSHMEM_SIGNAL_SET, static_cast<int>(target));
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
      }
#endif
      aclshmem_signal_wait_until(round_ready, ACLSHMEM_CMP_GE, generation);
    }
    if (!completion) {
      worker.TriggerEvent(meta.ready_event);
    }
#endif
  }
};
}  // namespace MulticoreMoE
