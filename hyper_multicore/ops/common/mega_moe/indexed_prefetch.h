// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include "common/mega_moe/replica_weight_ready.h"
#include "data_plane/rma.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_replica_edges.h"

#if HMC_INDEXED_QUEUE_RETURN
#include "adapters/arch35/mx_replica_prefetch.h"
#else
#include "adapters/arch22/replica_prefetch.h"
namespace MulticoreMx {
__aicore__ inline MxReplicaQueues GetMxReplicaQueues(bool) { return {0U, kMxReplicaHelpers}; }
__aicore__ inline uint32_t FirstMxReplicaQp(bool) { return 0; }
}  // namespace MulticoreMx
#endif

namespace MulticoreMx {

#if HMC_INDEXED_QUEUE_RETURN
__aicore__ inline void PutReplicaWeightMte(GM_ADDR destination, GM_ADDR source, uint64_t bytes, int32_t peer) {
  namespace shmem = hyper_multicore::shmem;
  uint64_t ub_address, ub_bytes;
  if (!shmem::cann::device::query_mte_resources(peer, ub_address, ub_bytes) || ub_bytes < 32 ||
      ub_bytes > UINT32_MAX) AscendC::Trap();
  auto *ub = reinterpret_cast<__ubuf__ uint8_t *>(ub_address);
  // The generic SDK Put can select UDMA QP0 even in an explicit MTE schedule.
  // Replica helpers must not share the token workers' UDMA queues.
  constexpr uint32_t max_bytes = 1U << 28;
  for (uint64_t offset = 0; offset < bytes; offset += max_bytes) {
    const uint32_t chunk = bytes - offset < max_bytes ? static_cast<uint32_t>(bytes - offset) : max_bytes;
    shmem::cann::device::mte_put_nbi(destination + offset, source + offset, ub,
                                    static_cast<uint32_t>(ub_bytes), chunk, peer, EVENT_ID0);
    shmem::cann::device::mte_quiet();
  }
}
#endif

__aicore__ inline void PublishMxWeight(const __gm__ MxWeightReady *weights,
                                       uint32_t projection, uint32_t slot, uint32_t part,
                                       uint32_t peer, bool udma, uint32_t qp) {
  // The guest must see the scale as well as the data before any Cube read.
#if HMC_INDEXED_QUEUE_RETURN
  if (udma) aclshmemx_udma_qp_quiet(peer, qp);
#endif
  auto ready = reinterpret_cast<__gm__ int32_t *>(weights->ready[projection] +
      (slot * kMxReplicaHelpers + part) * MulticoreRuntime::kReplicaFlagLineBytes);
  aclshmemx_signal_op(ready, weights->epoch, ACLSHMEM_SIGNAL_SET, peer);
}

__aicore__ inline void CheckMxWeightBatch(const __gm__ MxLaunchDescriptor *launch,
                                          const __gm__ MxWeightReady *launch_weights, bool backward) {
  const uint64_t home = launch_weights->home, slots = launch_weights->slots;
  const uint64_t epoch = launch_weights->epoch;
  const auto mode = launch_weights->mode;
  if (mode != (backward ? kMxBackwardWeightBatch : 2)) AscendC::Trap();
  const uint32_t rank = launch->rank, ep = launch->ep;
  if (rank >= ep || home == 0 || slots == 0 || home + slots != launch->experts / ep ||
      epoch == 0 || epoch > INT32_MAX || launch_weights->copies == 0 ||
      launch_weights->credit == 0 || launch_weights->credit % 64 != 0) AscendC::Trap();
}

__aicore__ inline void GrantMxWeightCredits(const __gm__ MxWeightReady *launch_weights,
                                           const __gm__ int32_t *copies, uint32_t rank, uint32_t ep) {
  const uint64_t home = launch_weights->home, slots = launch_weights->slots;
  const uint64_t epoch = launch_weights->epoch;
  constexpr uint64_t line = MulticoreRuntime::kReplicaFlagLineBytes;
  // A receiver grants credit from its own invocation after the previous readers finish.
  for (uint32_t slot = 0; slot < slots; ++slot) {
    const int32_t logical = copies[rank * slots + slot];
    if (logical == -1) continue;
    if (logical < 0 || logical >= ep * home || logical / home == rank) AscendC::Trap();
    auto credit = reinterpret_cast<__gm__ int32_t *>(launch_weights->credit + (rank * slots + slot) * line);
    aclshmemx_signal_op(credit, epoch, ACLSHMEM_SIGNAL_SET, logical / home);
  }
}

struct MxWeightBatch {
  GM_ADDR *inputs;
  const __gm__ MxLaunchDescriptor *launch;
  const __gm__ MxWeightReady *weights;
  const __gm__ int32_t *copies;
  uint64_t home;
  uint64_t slots;
  uint32_t port;
  uint32_t part;
  uint32_t qp;
#if !HMC_INDEXED_QUEUE_RETURN
  uint32_t team;
#endif

  __aicore__ inline uint64_t ProjectionBytes(uint32_t logical, uint32_t source, uint32_t guest) const {
    const uint64_t trainable = launch->joint_stride ? home / 2 : home;
    if (!trainable || logical % home >= trainable) AscendC::Trap();
    const uint64_t bytes = launch->buffer_bytes[source] / trainable;
    if (!bytes || bytes % 32 != 0 || bytes * trainable != launch->buffer_bytes[source] ||
        bytes * slots != launch->buffer_bytes[guest]) AscendC::Trap();
    return bytes;
  }

  __aicore__ inline void PutProjection(uint32_t projection, uint32_t peer, uint32_t slot, uint32_t logical,
                                       const uint32_t *sources) const {
    constexpr uint64_t line = MulticoreRuntime::kReplicaFlagLineBytes;
#if HMC_INDEXED_QUEUE_RETURN
    const bool udma = MxUdmaPeer(peer);
#else
    constexpr bool udma = false;
#endif
    MulticoreRuntime::WaitReplicaEpoch(weights->credit + (peer * slots + slot) * line, weights->epoch);
    const uint32_t fields = launch->magic == INDEXED_BF16_MAGIC ? 1 : 2;
    for (uint32_t field = 2 * projection; field < 2 * projection + fields; ++field) {
      const uint32_t source = sources[field], guest = port - 4 + field;
      const uint64_t bytes = ProjectionBytes(logical, source, guest);
      const uint64_t start = (bytes / 32 * part / kMxReplicaHelpers) * 32;
      const uint64_t end = (bytes / 32 * (part + 1) / kMxReplicaHelpers) * 32;
      if (start == end) continue;
      auto destination = inputs[guest] + slot * bytes + start;
      auto origin = inputs[source] + (logical % home) * bytes + start;
#if HMC_INDEXED_QUEUE_RETURN
      if (udma) {
        PutMxWeightUdma(destination, origin, end - start, peer, qp);
        continue;
      }
#endif
      PutReplicaWeightMte(destination, origin, end - start, peer);
    }
    if (!udma || slot + 1 != slots) {
      PublishMxWeight(weights, projection, slot, part, peer, udma, qp);
    }
  }

  __aicore__ inline void Send(uint32_t projection, const uint32_t *sources) const {
    const uint32_t rank = launch->rank, ep = launch->ep;
#if !HMC_INDEXED_QUEUE_RETURN
    // A mapped peer needs no queue reservation. Each team still publishes
    // the same four readiness flags per guest, including for repeated owners.
    const uint32_t teams = launch->cube_count / kMxReplicaHelpers;
    uint32_t edge = 0;
#endif
    for (uint32_t peer = 0; peer < ep; ++peer) {
      for (uint32_t slot = 0; slot < slots; ++slot) {
        const int32_t logical = copies[peer * slots + slot];
        if (logical < 0 || logical / home != rank) continue;
        if (peer == rank) AscendC::Trap();
#if !HMC_INDEXED_QUEUE_RETURN
        if (edge++ % teams != team) continue;
#endif
        PutProjection(projection, peer, slot, logical, sources);
      }
    }
#if HMC_INDEXED_QUEUE_RETURN
    // Only the last slot may leave an outstanding data/scale pair per QP.
    for (uint32_t peer = 0; peer < ep; ++peer) {
      const int32_t logical = copies[(peer + 1) * slots - 1];
      if (logical >= 0 && logical / home == rank && MxUdmaPeer(peer)) {
        PublishMxWeight(weights, projection, slots - 1, part, peer, true, qp);
      }
    }
#endif
  }
};

__aicore__ inline void SendMxProjections(const MxWeightBatch &batch, bool backward) {
  // These ports are the phase-current weights and scales appended by the MX launcher.
  const uint32_t sources[4] = {backward ? 11U : 5U, backward ? 29U : 23U,
                               backward ? 7U : 9U, backward ? 25U : 24U};
  for (uint32_t index = 0; index < 2; ++index) {
    const uint32_t projection = MulticoreMoE::ReplicaProjection(backward, index);
    batch.Send(projection, sources);
  }
}

__aicore__ inline bool HasMxWeightPacket(const __gm__ MxLaunchDescriptor *launch, bool indexed, bool backward,
                                         uint32_t port) {
  if (!indexed && !backward && !HasMxReplicaTail(MxReplicaOperandCount(launch), kMxForwardWeightPort)) return false;
  if (IsMxDeviceWeight(launch->buffer_bytes[port], port)) return true;
  if (indexed) AscendC::Trap();
  return false;
}

__aicore__ inline void PrefetchMxReplicaWeights(GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch,
                                               uint32_t worker, bool indexed_backward = false) {
  constexpr uint32_t width = kMxReplicaHelpers;
  const uint32_t teams = MulticoreRuntime::IndexedArch::kQueueReturn ? 1 : launch->cube_count / width;
  if (!teams) AscendC::Trap();
  if (worker % 2 != 0 || worker / 2 >= teams * width) return;
  const bool indexed = launch->version != MX_REPLICA_VERSION;
  const bool backward = indexed ? indexed_backward :
                        HasMxReplicaTail(MxReplicaOperandCount(launch), kMxBackwardReturnPort);
  const uint32_t port = (backward ? kMxBackwardWeightPort : kMxForwardWeightPort) + (indexed ? 2 : 0);
  if (!HasMxWeightPacket(launch, indexed, backward, port)) return;
  auto launch_weights = reinterpret_cast<const __gm__ MxWeightReady *>(inputs[port]);
  CheckMxWeightBatch(launch, launch_weights, backward);
  const auto copies = reinterpret_cast<const __gm__ int32_t *>(launch_weights->copies);
  const uint32_t part = worker / 2 % width;
#if HMC_INDEXED_QUEUE_RETURN
  const auto queues = GetMxReplicaQueues(indexed);
  if (part >= queues.lanes) return;
  if (part == 0) GrantMxWeightCredits(launch_weights, copies, launch->rank, launch->ep);
  for (uint32_t stripe = part; stripe < width; stripe += queues.lanes) {
    const MxWeightBatch batch{inputs, launch, launch_weights, copies, launch_weights->home,
                              launch_weights->slots, port, stripe, queues.first + part};
    SendMxProjections(batch, backward);
  }
#else
  if (worker == 0) GrantMxWeightCredits(launch_weights, copies, launch->rank, launch->ep);
  const MxWeightBatch batch{inputs, launch, launch_weights, copies, launch_weights->home,
                            launch_weights->slots, port, part, 0, worker / 2 / width};
  SendMxProjections(batch, backward);
#endif
}

}  // namespace MulticoreMx
