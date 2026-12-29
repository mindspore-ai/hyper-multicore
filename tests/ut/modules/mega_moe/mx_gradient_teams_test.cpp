// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
// CPU verification of conflict-free multi-slot gradient team assignment.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <vector>

#include "common/mega_moe/contracts/mx_replica_edges.h"

namespace {

struct Edge {
  uint32_t peer;
  uint32_t home_expert;
};

struct TeamResult {
  uint32_t count = 0;
  std::vector<uint64_t> targets;
};

TeamResult RunAssign(const std::vector<int32_t> &copies, uint32_t ep, uint32_t slots,
                     uint32_t home, uint32_t rank, uint32_t workers) {
  MulticoreMx::MxGradientTeam teams[MulticoreMx::kMxMaxGradientTeams];
  for (uint32_t t = 0; t < MulticoreMx::kMxMaxGradientTeams; ++t) {
    teams[t] = {t, 0, 1, 0};
  }
  if (home <= 64) {
    for (uint32_t t = 0; t < MulticoreMx::kMxMaxGradientTeams; ++t) {
      MulticoreMx::MxGradientTargets targets;
      for (uint32_t peer = 0; peer < ep; ++peer) {
        int32_t first = -1;
        for (uint32_t slot = 0; slot < slots; ++slot) {
          const int32_t expert = copies[peer * slots + slot];
          if (expert < 0 || static_cast<uint32_t>(expert) / home != rank) continue;
          const uint32_t local = static_cast<uint32_t>(expert) % home;
          targets.Add(local);
          if (first < 0) first = static_cast<int32_t>(local);
          else targets.Union(static_cast<uint32_t>(first), local);
        }
      }
      targets.Assign(teams[t], workers);
    }
  }
  const uint32_t count = teams[0].count;
  assert(count >= 1 && count <= MulticoreMx::kMxMaxGradientTeams);
  for (uint32_t t = 1; t < count; ++t) {
    assert(teams[t].count == count);
  }
  TeamResult result{count, {}};
  for (uint32_t t = 0; t < count; ++t) {
    result.targets.push_back(teams[t].targets);
  }
  return result;
}

std::vector<Edge> CollectOwnedEdges(const std::vector<int32_t> &copies, uint32_t ep,
                                    uint32_t slots, uint32_t home, uint32_t rank) {
  std::vector<Edge> edges;
  for (uint32_t i = 0; i < ep * slots; ++i) {
    const int32_t expert = copies[i];
    if (expert < 0 || static_cast<uint32_t>(expert) / home != rank) continue;
    edges.push_back({i / slots, static_cast<uint32_t>(expert) % home});
  }
  return edges;
}

void VerifyAssignment(const std::vector<int32_t> &copies, uint32_t ep, uint32_t slots,
                      uint32_t home, uint32_t rank, uint32_t workers) {
  const auto edges = CollectOwnedEdges(copies, ep, slots, home, rank);
  const auto res = RunAssign(copies, ep, slots, home, rank, workers);
  // Deterministic check: calling twice yields identical count and bitmasks.
  const auto res2 = RunAssign(copies, ep, slots, home, rank, workers);
  assert(res.count == res2.count && res.targets == res2.targets);

  std::vector<uint32_t> edge_counts(edges.size(), 0);
  std::map<uint32_t, uint32_t> peer_team;
  std::map<uint32_t, uint32_t> expert_team;
  std::vector<std::vector<uint32_t>> team_order(res.count);

  for (uint32_t t = 0; t < res.count; ++t) {
    MulticoreMx::MxGradientTeam team{t, 0, res.count, res.targets[t]};
    uint32_t ordinal = 0;
    for (size_t e = 0; e < edges.size(); ++e) {
      if (MulticoreMx::MxGradientAssigned(team, edges[e].home_expert, ordinal++)) {
        edge_counts[e] += 1;
        team_order[t].push_back(static_cast<uint32_t>(e));
        auto pit = peer_team.find(edges[e].peer);
        if (pit != peer_team.end()) {
          // Zero (peer, qp) conflict across teams.
          assert(pit->second == t);
        } else {
          peer_team[edges[e].peer] = t;
        }
        auto eit = expert_team.find(edges[e].home_expert);
        if (eit != expert_team.end()) {
          // Zero home_expert FP32 accumulator race across teams.
          assert(eit->second == t);
        } else {
          expert_team[edges[e].home_expert] = t;
        }
      }
    }
    // Each team visits its edges in strictly ascending original order.
    for (size_t k = 1; k < team_order[t].size(); ++k) {
      assert(team_order[t][k - 1] < team_order[t][k]);
    }
  }
  // Exact edge coverage: every owned edge assigned to exactly one team.
  for (size_t e = 0; e < edges.size(); ++e) {
    assert(edge_counts[e] == 1);
  }
}

void TestMultiSlotRepairGetsParallelTeams() {
  // EP32, slots=5, home=8: rank 0 owns experts 0..7.
  // Populate slots 0..3 (repair scenario!) across disjoint peers/experts.
  const uint32_t ep = 32, slots = 5, home = 8, rank = 0, workers = 64;
  std::vector<int32_t> copies(ep * slots, -1);
  // Peer 1 holds 2 slots -> experts 0 and 1 (must share 1 team).
  copies[1 * slots + 0] = 0;
  copies[1 * slots + 1] = 1;
  // Peer 2 holds 1 slot -> expert 1 (must join peer 1's team due to expert 1).
  copies[2 * slots + 0] = 1;
  // Peer 3 holds 2 slots -> experts 2 and 3 (independent component).
  copies[3 * slots + 0] = 2;
  copies[3 * slots + 2] = 3;
  // Peer 4 holds 1 slot -> expert 4 (independent component).
  copies[4 * slots + 1] = 4;
  // Peer 5 holds 1 slot -> expert 5 (independent component).
  copies[5 * slots + 3] = 5;
  VerifyAssignment(copies, ep, slots, home, rank, workers);
  const auto res = RunAssign(copies, ep, slots, home, rank, workers);
  // Four independent components -> MUST NOT degrade to 1 team!
  assert(res.count == 4);
}

void TestTransitiveChainStaysTogether() {
  // Peer 1: (0, 1), Peer 2: (1, 2), Peer 3: (2, 3) -> single component!
  const uint32_t ep = 32, slots = 5, home = 8, rank = 0, workers = 64;
  std::vector<int32_t> copies(ep * slots, -1);
  copies[1 * slots + 0] = 0;
  copies[1 * slots + 1] = 1;
  copies[2 * slots + 0] = 1;
  copies[2 * slots + 1] = 2;
  copies[3 * slots + 0] = 2;
  copies[3 * slots + 1] = 3;
  VerifyAssignment(copies, ep, slots, home, rank, workers);
  assert(RunAssign(copies, ep, slots, home, rank, workers).count == 1);

  // Add an unrelated expert 7 on peer 10 -> exactly 2 components!
  copies[10 * slots + 0] = 7;
  VerifyAssignment(copies, ep, slots, home, rank, workers);
  assert(RunAssign(copies, ep, slots, home, rank, workers).count == 2);
}

void TestFallbacks() {
  const uint32_t ep = 32, slots = 5, home = 8, rank = 0;
  std::vector<int32_t> copies(ep * slots, -1);
  // Empty.
  VerifyAssignment(copies, ep, slots, home, rank, 64);
  assert(RunAssign(copies, ep, slots, home, rank, 64).count == 1);

  // Single expert read by multiple peers.
  copies[1 * slots + 0] = 2;
  copies[2 * slots + 4] = 2;
  VerifyAssignment(copies, ep, slots, home, rank, 64);
  assert(RunAssign(copies, ep, slots, home, rank, 64).count == 1);

  // 4 independent components with worker limits.
  copies.assign(ep * slots, -1);
  copies[1 * slots + 0] = 0;
  copies[2 * slots + 1] = 1;
  copies[3 * slots + 2] = 2;
  copies[4 * slots + 3] = 3;
  assert(RunAssign(copies, ep, slots, home, rank, 9).count == 1);
  assert(RunAssign(copies, ep, slots, home, rank, 10).count == 2);
  assert(RunAssign(copies, ep, slots, home, rank, 25).count == 2);
  assert(RunAssign(copies, ep, slots, home, rank, 26).count == 4);

  // Large home (> 64) falls back cleanly to single team.
  std::vector<int32_t> big(ep * slots, -1);
  big[1 * slots + 0] = 0;
  big[2 * slots + 0] = 1;
  assert(RunAssign(big, ep, slots, 65, 0, 64).count == 1);

  // home == 64 works cleanly with bit 63.
  std::vector<int32_t> edge64(ep * slots, -1);
  edge64[1 * slots + 0] = 0;
  edge64[2 * slots + 0] = 63;
  edge64[3 * slots + 0] = 62;
  edge64[4 * slots + 0] = 61;
  VerifyAssignment(edge64, ep, slots, 64, 0, 64);
  assert(RunAssign(edge64, ep, slots, 64, 0, 64).count == 4);
}

void TestWeightPosts() {
  using Posts = MulticoreMx::MxWeightPosts;
  for (uint32_t peers : {1, 8, 16, 32, 63, 64, 65, 129}) {
    for (uint32_t slots : {1, 5, 8, 9, 17, 32}) {
      std::vector<uint32_t> next(peers);
      for (uint32_t p = 0; p < peers; p += Posts::kPeers) {
        for (uint32_t s = 0; s < slots; s += Posts::kSlots) {
          Posts sent{};
          const auto np = Posts::PeerCount(peers - p);
          const auto ns = Posts::SlotCount(slots - s);
          for (uint32_t i = 0; i < np; ++i) {
            for (uint32_t j = 0; j < ns; ++j) {
              assert(!sent.Contains(i, j));
              if ((p + i + s + j) % 3) sent.Mark(i, j);
            }
          }
          for (uint32_t i = 0; i < np; ++i) {
            for (uint32_t j = 0; j < ns; ++j) {
              assert(next.at(p + i)++ == s + j);
              assert(sent.Contains(i, j) == ((p + i + s + j) % 3 != 0));
            }
          }
        }
      }
      for (uint32_t n : next) assert(n == slots);
    }
  }
}

void TestRandomizedEp32MultiSlot() {
  std::mt19937 rng(20261225);
  const uint32_t ep = 32, slots = 5, home = 8, workers = 64;
  uint32_t parallel_cases = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    const uint32_t rank = trial % ep;
    std::vector<int32_t> copies(ep * slots, -1);
    std::uniform_int_distribution<uint32_t> edge_dist(1, 20);
    std::uniform_int_distribution<uint32_t> peer_dist(0, ep - 1);
    std::uniform_int_distribution<uint32_t> slot_dist(0, slots - 1);
    std::uniform_int_distribution<uint32_t> exp_dist(0, home - 1);
    const uint32_t target_edges = edge_dist(rng);
    for (uint32_t e = 0; e < target_edges; ++e) {
      const uint32_t peer = peer_dist(rng);
      if (peer == rank) continue;
      const uint32_t slot = slot_dist(rng);
      // Mix owned experts and unrelated experts from other ranks.
      if (e % 3 == 0) {
        const uint32_t other = (rank + 1 + (e % (ep - 1))) % ep;
        copies[peer * slots + slot] = static_cast<int32_t>(other * home + exp_dist(rng));
      } else {
        copies[peer * slots + slot] = static_cast<int32_t>(rank * home + exp_dist(rng));
      }
    }
    VerifyAssignment(copies, ep, slots, home, rank, workers);
    if (RunAssign(copies, ep, slots, home, rank, workers).count > 1) {
      ++parallel_cases;
    }
  }
  assert(parallel_cases > 1000);
  std::printf("mx_gradient_teams_test: PASS (2000 random EP32 slots=5 trials, %u multi-team)\n", parallel_cases);
}

}  // namespace

int main() {
  TestWeightPosts();
  TestMultiSlotRepairGetsParallelTeams();
  TestTransitiveChainStaysTogether();
  TestFallbacks();
  TestRandomizedEp32MultiSlot();
  return 0;
}
