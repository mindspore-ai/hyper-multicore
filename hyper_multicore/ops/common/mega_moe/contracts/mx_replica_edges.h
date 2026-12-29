// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <cstdint>
#include "moe_inline.h"

namespace MulticoreMx {
constexpr uint32_t kMxReplicaHelpers = 4;
constexpr uint32_t kMxGroupedGradientRecord = 17;
constexpr uint32_t kMxMaxGradientTeams = 4;
constexpr uint32_t kMappedGradientTeams = 6;

// One physical lane owns each (peer, QP) for prefetch and the subsequent FP32 return.
// The four logical stripes, their ready flags and the command layout stay fixed.
struct MxReplicaQueues {
  uint32_t first, lanes;
};

HMC_MOE_INLINE MxReplicaQueues MxReplicaQueueLayout(uint32_t count, bool indexed) {
  const uint32_t first = indexed && count > 5 ? 2U : 1U;
  const uint32_t available = count > first ? count - first : 0;
  return {first, available < kMxReplicaHelpers ? available : kMxReplicaHelpers};
}

constexpr uint32_t kMxForwardWeightPort = 31;
constexpr uint32_t kMxBackwardWeightPort = 37;
constexpr uint32_t kMxBackwardGroupsPort = 19;
constexpr uint32_t kMxBackwardReturnPort = 40;
// Indexed Push keeps the two B0 probability operands before the guest banks.
constexpr uint32_t kIndexedForwardWeightPort = kMxForwardWeightPort + 2;
constexpr uint32_t kIndexedBackwardWeightPort = kMxBackwardWeightPort + 2;
constexpr uint32_t kIndexedBackwardReturnPort = kMxBackwardReturnPort + 2;

// Weighted expert graphs append the probability workspace and origin after
// the replica records. Ordinary B0 and local expert graphs have neither record.
HMC_MOE_INLINE bool HasMxReplicaTail(uint32_t count, uint32_t last_port) {
  return count == last_port + 1 || count == last_port + 3;
}

struct MxGradientTeam {
  uint32_t id, lane, count;
  // Nonzero only when several peers contribute to one destination and other
  // destinations have independent writers. Otherwise use the peer ordinal.
  uint64_t targets = 0;
};

// Keep all contributions to one FP32 accumulator on a single team. Repeated
// destinations cost at least two reads, so assign them before singletons.
// Each lane visits its assigned peers in the original order in both projections.
struct MxGradientTargets {
  uint64_t seen = 0, repeated = 0;
  uint32_t distinct = 0, edges = 0;

  HMC_MOE_INLINE void Add(uint32_t expert) {
    const uint64_t bit = 1ULL << expert;
    repeated |= seen & bit;
    distinct += (seen & bit) == 0;
    seen |= bit;
    ++edges;
  }

  HMC_MOE_INLINE void Assign(MxGradientTeam &team, uint32_t workers) const {
    if (distinct < 2 || workers < 2 + 2 * kMxReplicaHelpers) return;
    const bool four = edges >= 4 && workers >= 2 + 6 * kMxReplicaHelpers;
    team.count = four && distinct > 2 ? (distinct < 4 ? distinct : 4) : 2;
    Balance<kMxMaxGradientTeams>(team);
  }

  HMC_MOE_INLINE void AssignMapped(MxGradientTeam &team, uint32_t workers, uint32_t capacity) const {
    // Each mapped reader group has four independent stripes and no QP ownership.
    const uint32_t groups = workers / (2 * kMxReplicaHelpers);
    const uint32_t limit = groups < capacity ? groups : capacity;
    if (distinct < 2 || limit < 2) return;
    team.count = distinct < limit ? distinct : limit;
    Balance<kMappedGradientTeams>(team);
  }

 private:
  template <uint32_t MaxTeams>
  HMC_MOE_INLINE void Balance(MxGradientTeam &team) const {
    if (team.id >= team.count || !repeated) return;
    uint32_t load[MaxTeams] = {};
    for (uint32_t weight = 2; weight > 0; --weight) {
      uint64_t todo = weight == 2 ? repeated : seen ^ repeated;
      while (todo) {
        const uint64_t bit = todo & (0ULL - todo);
        uint32_t next = 0;
        for (uint32_t i = 1; i < team.count; ++i) {
          if (load[i] < load[next]) next = i;
        }
        load[next] += weight;
        if (team.id == next) team.targets |= bit;
        todo ^= bit;
      }
    }
  }
};

HMC_MOE_INLINE bool MxGradientAssigned(const MxGradientTeam &team, uint32_t expert, uint32_t ordinal) {
  if (team.targets) return (team.targets & (1ULL << expert)) != 0;
  return ordinal % team.count == team.id;
}

// The original four even helpers own team 0. Odd AIV 1 owns termination.
// Other odd workers may join only after their final QP0 operation and quiet.
HMC_MOE_INLINE MxGradientTeam MxGradientWorker(uint32_t worker) {
  if (worker % 2 == 0 || worker == 1) {
    return {0, worker == 1 ? kMxReplicaHelpers : worker / 2, 1};
  }
  const uint32_t ordinal = (worker - 3) / 2;
  return {1 + ordinal / kMxReplicaHelpers, ordinal % kMxReplicaHelpers, 1};
}

// Odd workers drain token transfers before the final routed Cube joins.
// Worker 1 completes the Pull handshake. Use worker 0 for the last stripe
// instead, leaving the producer publisher on the first free transport lane.
HMC_MOE_INLINE MxGradientTeam MappedGradientWorker(uint32_t worker, uint32_t workers) {
  if (worker == 1 || (worker && worker % 2 == 0)) return {0, kMxReplicaHelpers, 1};
  const uint32_t ordinal = worker ? (worker - 3) / 2 : workers / 2 - 1;
  return {ordinal / kMxReplicaHelpers, ordinal % kMxReplicaHelpers, 1};
}

struct MxWeightReady {
  uint64_t epoch, ready[2], home, slots, copies, credit, mode;
};
static_assert(sizeof(MxWeightReady) == 8 * sizeof(uint64_t));

// Modes 1 and 2 are forward-only. Mode 3 transfers QP ownership to the
// backward gradient readers after both projections finish on the sender.
constexpr uint64_t kMxBackwardWeightBatch = 3;

HMC_MOE_INLINE bool IsMxDeviceWeight(uint64_t bytes, uint32_t port) {
  return (port == kMxForwardWeightPort || port == kMxBackwardWeightPort ||
          port == kIndexedForwardWeightPort || port == kIndexedBackwardWeightPort) && bytes == sizeof(MxWeightReady);
}
}  // namespace MulticoreMx
