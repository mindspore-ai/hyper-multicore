// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "replica_capacity.h"
#include "replica_cuts.h"

namespace hyper_multicore::moe_route {
// Keep the same eight-word scratch stride on AIV and CPU.
HMC_MOE_INLINE int32_t ReplicaStride(int32_t peers) { return (peers + 7) / 8 * 8; }

// The owner keeps complete MXFP8 reduction groups. Only the end of an
// expert (on the guest) may be a partial group.
HMC_MOE_INLINE int32_t ReplicaKeep(int32_t rows, int32_t excess) {
    return (rows - excess) / 64 * 64;
}

template <class Tensor>
HMC_MOE_INLINE void FindReplicaPeak(Tensor loads, Tensor copies, int32_t peers,
                                       int32_t &peak, int32_t &owner, int32_t &frozen) {
    for (int32_t i = 0; i < peers; ++i) {
        const auto rows = loads.GetValue(i);
        if (rows > peak) {
            owner = i;
            peak = rows;
        }
        if (copies.GetValue(i) >= 0 && rows > frozen) frozen = rows;
    }
}

template <class Tensor>
HMC_MOE_INLINE void FindReplicaGuest(Tensor loads, Tensor nodes,
    Tensor copies, Tensor degree, Tensor access,
    int32_t peers, int32_t owner, int32_t upper, bool mapped, int32_t &guest, int32_t &cold) {
    const int32_t node = nodes.GetValue(owner);
    for (int32_t i = 0; i < peers; ++i) {
        const int32_t candidate = loads.GetValue(i);
        const bool local = nodes.GetValue(i) == node;
        if (candidate >= upper || (!local && !mapped) || copies.GetValue(i) >= 0 || degree.GetValue(i) ||
            !access.GetValue(owner * peers + i)) continue;
        // Prefer a local guest when the loads tie.
        if (guest >= 0 && (candidate > cold ||
            (candidate == cold && (!local || nodes.GetValue(guest) == node)))) continue;
        guest = i;
        cold = candidate;
    }
}

template <class Tensor>
HMC_MOE_INLINE void FindReplicaExpert(Tensor totals, int32_t owner, int32_t home,
                                        int32_t spare, int32_t &expert, int32_t &rows) {
    for (int32_t e = owner * home; e < (owner + 1) * home; ++e) {
        const auto available = totals.GetValue(e);
        const auto n = available < 0 ? -available : available;
        if (n > rows && (n - 1) % 64 + 1 <= spare) {
            rows = n;
            expert = e;
        }
    }
}

template <class Tensor>
HMC_MOE_INLINE void CommitReplicaPrefix(Tensor totals, Tensor loads,
    Tensor copies, Tensor scratch, int32_t peers, int32_t home, int32_t count,
    int32_t best, int32_t best_peak, bool prefer_whole) {
    const auto order = scratch[peers], before = scratch[2 * peers];
    for (int32_t i = count - 1; i >= 0; --i) {
        const auto guest = order.GetValue(i), expert = copies.GetValue(guest);
        const auto rows = before.GetValue(guest);
        totals.SetValue(expert, rows);
        if (best < 0) {
            const auto owner = expert / home, moved = rows - scratch.GetValue(guest);
            loads.SetValue(owner, loads.GetValue(owner) + moved);
            loads.SetValue(guest, loads.GetValue(guest) - moved);
        }
        if (i >= best) {
            copies.SetValue(guest, -1);
        } else if (prefer_whole && scratch.GetValue(guest) <= best_peak - loads.GetValue(guest)) {
            // Guests neither send nor accept a second edge. Their loads are
            // unchanged by any discarded suffix, even on a plateau of ties.
            scratch.SetValue(guest, 0);
        }
    }
}

HMC_MOE_INLINE int32_t ChooseReplicaKeep(int32_t rows, int32_t spare, int32_t peak, int32_t limit, int32_t cold) {
    // Keep complete K64 groups. If one transfer cannot repair an
    // overflow, fill the guest as far as alignment permits and continue.
    const int32_t minimum = rows <= spare ? 0 : ((int64_t{rows} - spare + 63) / 64) * 64;
    const int32_t maximum = ReplicaKeep(rows, peak - limit);
    const int64_t target = (2LL * rows - peak + cold + 64) / 128 * 64;
    const auto desired = target < maximum ? target : maximum;
    return desired > minimum ? desired : minimum;
}

// Revisit the global peak after each move. Multiple equally hot owners must
// be allowed to make progress before the global peak strictly decreases.
// Keep both the retained prefix by guest and the accepted transfer order.
template <class Tensor>
HMC_MOE_INLINE bool MultiOwnerPlan(Tensor totals, Tensor nodes,
                                      Tensor access, Tensor copies,
                                      Tensor loads, Tensor scratch,
                                      int32_t peers, int32_t home, int32_t cap, bool prefer_whole, bool mapped,
                                      bool split = false) {
    const auto degree = loads[ReplicaStride(peers)];
    const auto order = scratch[peers];
    const auto before = scratch[2 * peers];
    for (int32_t i = 0; i < peers; ++i) degree.SetValue(i, 0);
    int32_t best = -1, best_peak = cap, count = 0;
    while (count < peers) {
        int32_t peak = 0, owner = 0, frozen = -1;
        FindReplicaPeak(loads, copies, peers, peak, owner, frozen);
        if (peak <= cap && (best < 0 || peak < best_peak)) {
            best_peak = peak;
            best = count;
        }
        // No forwarding from a guest. The optional fanout budget never
        // prevents additional edges needed to meet the hard receive limit.
        if (peak == frozen || (peak <= cap && degree.GetValue(owner) >= 4)) break;
        const int32_t upper = peak < cap ? peak : cap;
        int32_t guest = -1, cold = upper;
        FindReplicaGuest(loads, nodes, copies, degree, access, peers, owner, upper, mapped, guest, cold);
        if (guest < 0) break;
        const int32_t limit = peak > cap ? cap : peak - 1;
        int32_t spare = limit - cold;
        int32_t expert = -1, rows = 0;
        FindReplicaExpert(totals, owner, home, spare, expert, rows);
        if (expert < 0) break;
        const int32_t keep = ChooseReplicaKeep(rows, spare, peak, limit, cold);
        copies.SetValue(guest, expert);
        scratch.SetValue(guest, keep);
        order.SetValue(count++, guest);
        // A negative total is the K64 prefix available for a second
        // guest. Zero closes the expert. Undo in reverse order on failure.
        before.SetValue(guest, rows);
        totals.SetValue(expert, split && totals.GetValue(expert) > 0 ? -keep : 0);
        degree.SetValue(owner, degree.GetValue(owner) + 1);
        loads.SetValue(owner, peak - (rows - keep));
        loads.SetValue(guest, cold + (rows - keep));
    }
    CommitReplicaPrefix(totals, loads, copies, scratch, peers, home, count, best, best_peak, prefer_whole);
    return best >= 0;
}

// Try the mean plus one expert, then 1.5 times the mean and the hard limit.
// Each failed attempt restores the exact original loads and expert totals.
template <class Tensor>
HMC_MOE_INLINE int32_t MatchReplicas(Tensor totals, Tensor nodes,
                                        Tensor access, Tensor copies,
                                        Tensor loads, Tensor scratch,
                                        int32_t peers, int32_t home, int32_t cap, int32_t receive_percent,
                                        bool &matched) {
    int32_t largest_expert = 0;
    int64_t total_rows = 0;
    for (int32_t peer = 0; peer < peers; ++peer) {
        int32_t rows = 0;
        for (int32_t id = peer * home; id < (peer + 1) * home; ++id) {
            const auto count = totals.GetValue(id);
            rows += count;
            if (count > largest_expert) largest_expert = count;
        }
        loads.SetValue(peer, rows);
        total_rows += rows;
    }
    cap = hyper_multicore::moe_route::ReplicaReceiveLimit(total_rows, peers, receive_percent, cap);
    const int64_t divisor = 128LL * peers, scale = 64LL * peers * home;
    const int64_t target = (3 * total_rows + divisor - 1) / divisor * 64;
    const int32_t goal = target < cap ? static_cast<int32_t>(target) : cap;
    const int64_t fill = ((home + 1LL) * total_rows + scale - 1) / scale * 64;
    matched = (fill < goal && largest_expert <= 3 * fill &&
               MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home,
                              static_cast<int32_t>(fill), false, true, true)) ||
        MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, goal, false, true, true) ||
        (goal < cap && MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, cap,
                                      false, true, true)) ||
        MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, cap, true, true) ||
        MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, cap, true, false);
    return cap;
}

template <class Plan, class Tensor>
HMC_MOE_INLINE bool RepairReplicaCapacity(Plan &plan, Tensor totals, Tensor access,
    Tensor loads, Tensor logical, int32_t limit,
    int32_t cap, int32_t slots, int32_t receive_percent) {
    // Try the full slot budget at the live target first. The K64
    // envelope is only a fallback for a failed construction.
    if (!plan.Repair(totals, access, loads, logical, limit)) {
        const auto bound = hyper_multicore::moe_route::ReplicaRepairLimit(
            limit, cap, slots, receive_percent);
        if (bound <= limit) return false;
        plan.Clear();
        return plan.Repair(totals, access, loads, logical, bound);
    }
    return true;
}

template <class Tensor>
HMC_MOE_INLINE void OrderReplicaCuts(Tensor copies, Tensor limits,
    Tensor lower, Tensor upper, Tensor first,
    Tensor second, int32_t peers, int32_t width, int32_t guest_offset) {
    for (int32_t g = 0; g < peers; ++g) {
        const auto expert = copies.GetValue(g);
        if (expert < 0) continue;
        const auto cut = limits.GetValue(g);
        if (cut < lower.GetValue(expert)) {
            upper.SetValue(expert, lower.GetValue(expert));
            second.SetValue(expert, first.GetValue(expert));
            lower.SetValue(expert, cut);
            first.SetValue(expert, g * width + guest_offset);
        } else {
            upper.SetValue(expert, cut);
            second.SetValue(expert, g * width + guest_offset);
        }
    }
}

HMC_MOE_INLINE int32_t ClampReplicaCut(int32_t n, int32_t size) {
    return n <= 0 ? 0 : (n < size ? n : size);
}

// Cuts are global occurrence indices. Project the intersection with one source's prefix range.
HMC_MOE_INLINE int32_t ReplicaRows(int32_t begin, int32_t end, int32_t prefix, int32_t size) {
    const int32_t base = prefix - size;
    return ClampReplicaCut(end - base, size) - ClampReplicaCut(begin - base, size);
}

template <class Tensor>
HMC_MOE_INLINE int32_t SelectHotReplicas(ReplicaCapacityPlan<Tensor> &plan, Tensor totals,
    Tensor nodes, Tensor access, Tensor copies, Tensor loads, Tensor remap, Tensor logical,
    int32_t cap, int32_t receive_percent, bool exchange, bool &multi) {
    const int32_t peers = plan.peers, home = plan.home, slots = plan.slots, peer_stride = ReplicaStride(peers);
    for (int32_t peer = 0; peer < peers; ++peer) copies.SetValue(peer, -1);
    const auto limit = MatchReplicas(totals, nodes, access, copies, loads, remap, peers, home, cap,
                                     receive_percent, multi);
    if (multi) {
        // Reuse the input row, transfer order and load scratch. All three
        // are dead after matching. No additional GM, UB or host decision.
        ReplicaCuts<Tensor> cuts{
            totals, remap, logical, remap[peers], loads, loads[peer_stride], home};
        cuts.Adjust(copies, peers);
        if (exchange) {
            cuts.Exchange(copies, nodes, access, loads[2 * peer_stride], peers);
        }
    }
    // The single-slot route stays in the final, banded position. Only
    // a failed match needs a wider set of K64 intervals and receivers.
    plan.Clear();
    if (multi) {
        if (copies.GetValue(0) < 0) remap.SetValue(0, INT32_MAX);
        for (int32_t g = 0; g < peers; ++g) plan.ids.SetValue((g + 1) * slots - 1, copies.GetValue(g));
    } else {
        if (!RepairReplicaCapacity(plan, totals, access, loads, logical, limit, cap, slots, receive_percent)) return -1;
        // Suppress the narrow source-spreading pass. A negative keep
        // never denotes a valid K64 prefix.
        for (int32_t g = 0; g < peers; ++g) copies.SetValue(g, -1);
        remap.SetValue(0, -1);
    }
    return limit;
}
}  // namespace hyper_multicore::moe_route
