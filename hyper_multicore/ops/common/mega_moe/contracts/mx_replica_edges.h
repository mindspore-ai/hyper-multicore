// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <cstdint>
#include "moe_inline.h"

namespace MulticoreMx {
constexpr uint32_t kMxReplicaHelpers = 4;
constexpr uint32_t kMxGroupedGradientRecord = 17;
constexpr uint32_t kMxMaxGradientTeams = 4;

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

// Keep all contributions to one FP32 accumulator AND all edges from one remote
// peer (shared QP lane+first) on a single team via union-find connected
// components over home_expert indices (<= 64). Each lane visits its assigned
// peers in the original order in both projections.
struct MxGradientTargets {
  static constexpr uint32_t kMaxHome = 8 * sizeof(uint64_t);
  uint64_t seen = 0, repeated = 0;
  uint32_t distinct = 0, edges = 0;
  uint8_t parent[kMaxHome] = {};
  uint16_t weight[kMaxHome] = {};

  HMC_MOE_INLINE uint32_t Find(uint32_t expert) const {
    while (parent[expert] != expert) expert = parent[expert];
    return expert;
  }

  HMC_MOE_INLINE void Add(uint32_t expert) {
    const uint64_t bit = 1ULL << expert;
    if ((seen & bit) == 0) {
      parent[expert] = static_cast<uint8_t>(expert);
      weight[expert] = 0;
      ++distinct;
      seen |= bit;
    } else {
      repeated |= bit;
    }
    ++weight[Find(expert)];
    ++edges;
  }

  HMC_MOE_INLINE void Union(uint32_t a, uint32_t b) {
    uint32_t ra = Find(a);
    uint32_t rb = Find(b);
    if (ra == rb) return;
    // Keep the lowest expert index as the deterministic component root.
    if (rb < ra) {
      const uint32_t tmp = ra;
      ra = rb;
      rb = tmp;
    }
    parent[rb] = static_cast<uint8_t>(ra);
    weight[ra] += weight[rb];
    weight[rb] = 0;
  }

  HMC_MOE_INLINE uint64_t RootMask(uint32_t &comp_count) const {
    uint64_t roots = 0;
    for (uint32_t i = 0; i < kMaxHome; ++i) {
      const uint64_t bit = 1ULL << i;
      if ((seen & bit) != 0 && parent[i] == i) {
        roots |= bit;
        ++comp_count;
      }
    }
    return roots;
  }

  HMC_MOE_INLINE uint32_t HeaviestRoot(uint64_t available) const {
    uint32_t best = kMaxHome;
    uint32_t best_weight = 0;
    for (uint32_t i = 0; i < kMaxHome; ++i) {
      if ((available & (1ULL << i)) != 0 && (best == kMaxHome || weight[i] > best_weight)) {
        best = i;
        best_weight = weight[i];
      }
    }
    return best;
  }

  HMC_MOE_INLINE uint64_t TargetsForRoots(uint64_t team_roots) const {
    uint64_t mask = 0;
    for (uint32_t i = 0; i < kMaxHome; ++i) {
      const uint64_t bit = 1ULL << i;
      if ((seen & bit) != 0 && (team_roots & (1ULL << Find(i))) != 0) mask |= bit;
    }
    return mask;
  }

  HMC_MOE_INLINE void Assign(MxGradientTeam &team, uint32_t workers) const {
    if (distinct < 2 || workers < 2 + 2 * kMxReplicaHelpers) return;
    uint32_t comp_count = 0;
    const uint64_t roots = RootMask(comp_count);
    if (comp_count < 2) return;
    const bool four = edges >= 4 && workers >= 2 + 6 * kMxReplicaHelpers;
    team.count = four && comp_count > 2 ? (comp_count < kMxMaxGradientTeams ? comp_count : kMxMaxGradientTeams) : 2;
    if (team.id >= team.count) return;
    // Greedy LPT over component roots; lowest root index breaks weight ties.
    uint32_t load[kMxMaxGradientTeams] = {};
    uint64_t assigned = 0;
    uint64_t team_roots = 0;
    for (uint32_t step = 0; step < comp_count; ++step) {
      const uint32_t best = HeaviestRoot(roots & ~assigned);
      assigned |= 1ULL << best;
      uint32_t next = 0;
      for (uint32_t t = 1; t < team.count; ++t) {
        if (load[t] < load[next]) next = t;
      }
      load[next] += weight[best];
      if (team.id == next) team_roots |= 1ULL << best;
    }
    team.targets = TargetsForRoots(team_roots);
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

// Spend one 64-byte stack line on outstanding UDMA posts. A bit covers
// both fields of one projection. Drain before reusing any bit or QP.
struct MxWeightPosts {
  static constexpr uint32_t kPeers = 64 / sizeof(uint8_t);
  static constexpr uint32_t kSlots = 8 * sizeof(uint8_t);
  uint8_t mask[kPeers];

  HMC_MOE_INLINE static uint32_t PeerCount(uint32_t remaining) {
    return remaining < kPeers ? remaining : kPeers;
  }

  HMC_MOE_INLINE static uint32_t SlotCount(uint32_t remaining) {
    return remaining < kSlots ? remaining : kSlots;
  }

  HMC_MOE_INLINE void Mark(uint32_t peer, uint32_t slot) {
    mask[peer] |= static_cast<uint8_t>(1U << slot);
  }

  HMC_MOE_INLINE bool Contains(uint32_t peer, uint32_t slot) const {
    return (mask[peer] & (1U << slot)) != 0;
  }
};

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
