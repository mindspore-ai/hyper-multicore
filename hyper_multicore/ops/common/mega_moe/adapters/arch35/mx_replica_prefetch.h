// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include "common/mega_moe/replica_weight_ready.h"
#include "data_plane/rma.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_replica_edges.h"

namespace MulticoreMx {

__aicore__ inline void PutA5ReplicaWeightMte(GM_ADDR destination, GM_ADDR source, uint64_t bytes, int32_t peer) {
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

__aicore__ inline MxReplicaQueues GetMxReplicaQueues(bool indexed) {
  const auto queues = MxReplicaQueueLayout(hyper_multicore::shmem::cann::device::udma_qp_count(), indexed);
  if (!queues.lanes) AscendC::Trap();
  return queues;
}

__aicore__ inline void PutMxWeightUdma(GM_ADDR destination, GM_ADDR source, uint64_t bytes,
                                      uint32_t peer, uint32_t qp) {
  namespace device = hyper_multicore::shmem::cann::device;
  uint64_t ub_address, ub_bytes;
  if (!device::query_mte_resources(peer, ub_address, ub_bytes) ||
      ub_bytes < ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE || qp >= device::udma_qp_count()) AscendC::Trap();
  auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(ub_address);
  while (bytes) {
    const uint32_t size = bytes < (1U << 28) ? bytes : (1U << 28);
    aclshmemx_udma_qp_put_nbi<uint8_t>(destination, source, scratch, size, peer, qp, 0);
    destination += size;
    source += size;
    bytes -= size;
    if (bytes) aclshmemx_udma_qp_quiet(peer, qp);
  }
}

__aicore__ inline bool MxUdmaPeer(uint32_t peer) {
  return (aclshmemi_get_state()->topo_list[peer] & ACLSHMEM_TRANSPORT_UDMA) != 0;
}

__aicore__ inline void PublishMxWeight(const __gm__ MxWeightReady *weights,
                                       uint32_t projection, uint32_t slot, uint32_t part,
                                       uint32_t peer) {
  // The guest must see the scale as well as the data before any Cube read.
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
                                           __gm__ int32_t *copies, uint32_t rank, uint32_t ep) {
  const uint64_t home = launch_weights->home, slots = launch_weights->slots;
  const uint64_t epoch = launch_weights->epoch;
  constexpr uint64_t line = MulticoreRuntime::kReplicaFlagLineBytes;
  // A receiver grants credit from its own invocation after the previous readers finish.
  for (uint32_t slot = 0; slot < slots; ++slot) {
    const int32_t logical = AscendC::ReadGmByPassDCache(copies + rank * slots + slot);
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
  __gm__ int32_t *copies;
  uint64_t home;
  uint64_t slots;
  uint32_t port;
  uint32_t part;
  uint32_t qp;

  __aicore__ inline void PutProjection(uint32_t projection, uint32_t peer, uint32_t slot, uint32_t logical,
                                       const uint32_t *sources, bool udma) const {
    constexpr uint64_t line = MulticoreRuntime::kReplicaFlagLineBytes;
    MulticoreRuntime::WaitReplicaEpoch(weights->credit + (peer * slots + slot) * line, weights->epoch);
    for (uint32_t field = 2 * projection; field < 2 * projection + 2; ++field) {
      const uint32_t source = sources[field], guest = port - 4 + field;
      const uint64_t bytes = launch->buffer_bytes[source] / home;
      if (!bytes || bytes % 32 != 0 || bytes * home != launch->buffer_bytes[source] ||
          bytes * slots != launch->buffer_bytes[guest]) AscendC::Trap();
      const uint64_t start = (bytes / 32 * part / kMxReplicaHelpers) * 32;
      const uint64_t end = (bytes / 32 * (part + 1) / kMxReplicaHelpers) * 32;
      if (start == end) continue;
      auto destination = inputs[guest] + slot * bytes + start;
      auto origin = inputs[source] + (logical % home) * bytes + start;
      if (udma) PutMxWeightUdma(destination, origin, end - start, peer, qp);
      else PutA5ReplicaWeightMte(destination, origin, end - start, peer);
    }
    if (!udma) PublishMxWeight(weights, projection, slot, part, peer);
  }

  __aicore__ inline void SendBatch(uint32_t projection, const uint32_t *sources,
                                   uint32_t first_peer, uint32_t first_slot) const {
    const uint32_t peers = MxWeightPosts::PeerCount(launch->ep - first_peer);
    const uint32_t count = MxWeightPosts::SlotCount(slots - first_slot);
    MxWeightPosts sent{};
    for (uint32_t i = 0; i < peers; ++i) {
      const uint32_t peer = first_peer + i;
      for (uint32_t j = 0; j < count; ++j) {
        const uint32_t slot = first_slot + j;
        const int32_t logical = AscendC::ReadGmByPassDCache(copies + peer * slots + slot);
        if (logical < 0 || logical / home != launch->rank) continue;
        if (peer == launch->rank) AscendC::Trap();
        const bool udma = MxUdmaPeer(peer);
        PutProjection(projection, peer, slot, logical, sources, udma);
        if (udma) sent.Mark(i, j);
      }
    }
    for (uint32_t i = 0; i < peers; ++i) {
      if (!sent.mask[i]) continue;
      const uint32_t peer = first_peer + i;
      aclshmemx_udma_qp_quiet(peer, qp);
      for (uint32_t j = 0; j < count; ++j) {
        if (sent.Contains(i, j)) PublishMxWeight(weights, projection, first_slot + j, part, peer);
      }
    }
  }

  __aicore__ inline void Send(uint32_t projection, const uint32_t *sources) const {
    // Keep each peer's slot order and cap outstanding data/scale pairs per QP.
    for (uint32_t p = 0; p < launch->ep; p += MxWeightPosts::kPeers) {
      for (uint32_t s = 0; s < slots; s += MxWeightPosts::kSlots) {
        SendBatch(projection, sources, p, s);
      }
    }
  }
};

__aicore__ inline void SendMxProjections(MxWeightBatch &batch, bool backward, uint32_t lanes) {
  // These ports are the phase-current weights and scales appended by the MX launcher.
  const uint32_t sources[4] = {backward ? 11U : 5U, backward ? 29U : 23U,
                               backward ? 7U : 9U, backward ? 25U : 24U};
  const uint32_t lane = batch.part;
  for (uint32_t index = 0; index < 2; ++index) {
    const uint32_t projection = backward ? 1 - index : index;
    for (batch.part = lane; batch.part < kMxReplicaHelpers; batch.part += lanes) {
      batch.Send(projection, sources);
    }
  }
}

__aicore__ inline void PrefetchMxReplicaWeights(GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch,
                                               uint32_t worker, bool indexed_backward = false) {
  if (worker % 2 != 0 || worker / 2 >= kMxReplicaHelpers) return;
  const bool indexed = launch->version != MX_REPLICA_VERSION;
  const bool backward = indexed ? indexed_backward :
                        HasMxReplicaTail(MxReplicaOperandCount(launch), kMxBackwardReturnPort);
  if (!indexed && !backward && !HasMxReplicaTail(MxReplicaOperandCount(launch), kMxForwardWeightPort)) return;
  const uint32_t port = (backward ? kMxBackwardWeightPort : kMxForwardWeightPort) + (indexed ? 2 : 0);
  if (!IsMxDeviceWeight(launch->buffer_bytes[port], port)) {
    if (indexed) AscendC::Trap();
    return;
  }
  auto launch_weights = reinterpret_cast<const __gm__ MxWeightReady *>(inputs[port]);
  CheckMxWeightBatch(launch, launch_weights, backward);
  const auto copies = reinterpret_cast<__gm__ int32_t *>(launch_weights->copies);
  const auto queues = GetMxReplicaQueues(indexed);
  const uint32_t lane = worker / 2;
  if (lane >= queues.lanes) return;
  if (lane == 0) GrantMxWeightCredits(launch_weights, copies, launch->rank, launch->ep);
  MxWeightBatch batch{inputs, launch, launch_weights, copies, launch_weights->home,
                      launch_weights->slots, port, lane, queues.first + lane};
  SendMxProjections(batch, backward, queues.lanes);
}

}  // namespace MulticoreMx
