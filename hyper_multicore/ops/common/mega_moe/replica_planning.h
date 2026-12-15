// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "adapters/arch_traits.h"
#include "route_metadata.h"
#include "replica_validation.h"
#include "guest_bands.h"
#include "replica_cuts.h"
#include "replica_balance.h"
#include "moon_ep_plan.h"

namespace hyper_multicore::moe_route {
// The host passes the same band layout to placement and offset construction.
// MoonEP uses a distinct placement policy and no transfer bands.
constexpr int32_t kSpreadBands = 1;
constexpr int32_t kMoonEP = 2;
constexpr int32_t kOrderedBands = 3;

// Read the same columns from each source, padding each UB row to eight words.
__aicore__ inline void LoadReplicaColumns(LocalTensor<int32_t> out, GM_ADDR input, int32_t offset,
                                          int32_t peers, int32_t stride, int32_t width) {
    GlobalTensor<int32_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(input) + offset);
    const DataCopyExtParams copy{static_cast<uint16_t>(peers), static_cast<uint32_t>(width * 4),
                                 static_cast<uint32_t>((stride - width) * 4), 0, 0};
    const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyPad(out, source, copy, pad);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
}

__aicore__ inline void CheckGuestColumn(int32_t i, int32_t columns, int32_t width, int32_t home) {
    if (i < 0 || i >= columns || i % width != home) AscendC::Trap();
}

template <class Output>
__aicore__ inline void LogicalRowStarts(LocalTensor<int32_t> counts, Output out, LocalTensor<int32_t> first,
    LocalTensor<int32_t> second, int32_t p, int32_t width, int32_t home) {
    const int32_t e = p * width;
    for (int32_t i = 0; i < p; ++i) out.SetValue(i * width + home, 0);
    int64_t prefix = 0;
    for (int32_t peer = 0; peer < p; ++peer) {
        for (int32_t j = 0; j < home; ++j) {
            const int32_t id = peer * home + j, owner = peer * width + j;
            const int32_t key = first.GetValue(id);
            const int32_t a = key < 0 ? ~key : key;
            if (key >= 0) {
                out.SetValue(owner, prefix);
                prefix += counts.GetValue(owner);
            }
            if (a == owner) continue;
            CheckGuestColumn(a, e, width, home);
            out.SetValue(a, prefix);
            prefix += counts.GetValue(a);
            const int32_t b = second.GetValue(id);
            if (b != owner) {
                CheckGuestColumn(b, e, width, home);
                if (b == a) AscendC::Trap();
                out.SetValue(b, prefix);
                prefix += counts.GetValue(b);
            }
            if (key < 0) {
                out.SetValue(owner, prefix);
                prefix += counts.GetValue(owner);
            }
        }
    }
}

// The owner keeps complete MXFP8 reduction groups. Only the end of an
// expert (on the guest) may be a partial group.
__aicore__ inline int32_t ReplicaKeep(int32_t rows, int32_t excess) {
    return (rows - excess) / 64 * 64;
}

__aicore__ inline void FindReplicaPeak(LocalTensor<int32_t> loads, LocalTensor<int32_t> copies, int32_t peers,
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

__aicore__ inline void FindReplicaGuest(LocalTensor<int32_t> loads, LocalTensor<int32_t> nodes,
    LocalTensor<int32_t> copies, LocalTensor<int32_t> degree, LocalTensor<int32_t> access,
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

__aicore__ inline void FindReplicaExpert(LocalTensor<int32_t> totals, int32_t start, int32_t end,
                                        int32_t spare, int32_t &expert, int32_t &rows) {
    for (int32_t e = start; e < end; ++e) {
        const auto available = totals.GetValue(e);
        const auto n = available < 0 ? -available : available;
        if (n > rows && (n - 1) % 64 + 1 <= spare) {
            rows = n;
            expert = e;
        }
    }
}

__aicore__ inline void CommitReplicaPrefix(LocalTensor<int32_t> totals, LocalTensor<int32_t> loads,
    LocalTensor<int32_t> copies, LocalTensor<int32_t> scratch, int32_t peers, int32_t home, int32_t count,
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

__aicore__ inline int32_t ChooseReplicaKeep(int32_t rows, int32_t spare, int32_t peak, int32_t limit, int32_t cold) {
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
__aicore__ inline bool MultiOwnerPlan(LocalTensor<int32_t> totals, LocalTensor<int32_t> nodes,
                                      LocalTensor<int32_t> access, LocalTensor<int32_t> copies,
                                      LocalTensor<int32_t> loads, LocalTensor<int32_t> scratch,
                                      int32_t peers, int32_t home, int32_t eligible, int32_t cap,
                                      bool prefer_whole, bool mapped,
                                      bool split = false) {
    const auto degree = loads[Aligned(peers)];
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
        FindReplicaExpert(totals, owner * home, owner * home + eligible, spare, expert, rows);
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
__aicore__ inline int32_t MatchReplicas(LocalTensor<int32_t> totals, LocalTensor<int32_t> nodes,
                                        LocalTensor<int32_t> access, LocalTensor<int32_t> copies,
                                        LocalTensor<int32_t> loads, LocalTensor<int32_t> scratch,
                                        int32_t peers, int32_t home, int32_t cap, int32_t receive_percent,
                                        bool &matched, int32_t eligible) {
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
               MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, eligible,
                              static_cast<int32_t>(fill), false, true, true)) ||
        MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, eligible, goal, false, true, true) ||
        (goal < cap && MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, eligible, cap,
                                      false, true, true)) ||
        MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, eligible, cap, true, true) ||
        MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, eligible, cap, true, false);
    return cap;
}

// Totals are dead after planning. Publish the capacity and empty decision
// on this same line before the existing inter-lane decision fence.
__aicore__ inline void PublishReplicaDecision(GM_ADDR reduced, LocalTensor<int32_t> totals,
                                              LocalTensor<int32_t> ids, int32_t count, int32_t limit) {
    int32_t active = 0;
    for (int32_t i = 0; i < count; ++i) active |= ids.GetValue(i) >= 0;
    totals.SetValue(0, limit);
    totals.SetValue(1, active);
    Store(reduced, totals, 2);
}

// A3 BF16 returns partials in bands. Spend available guest slots on a
// near-mean plan before the single-guest and mandatory repair paths.
__aicore__ inline bool TryBalance(ReplicaCapacityPlan<LocalTensor<int32_t>> plan, LocalTensor<int32_t> totals,
                                  LocalTensor<int32_t> access, LocalTensor<int32_t> logical,
                                  LocalTensor<int32_t> loads, int64_t sum, int32_t limit) {
    if constexpr (!MulticoreRuntime::IndexedArch::kBalanceBeforeMatching) return false;
    if (plan.slots == 1 || sum == 0) return false;
    ReplicaBalance<LocalTensor<int32_t>> balance{logical, loads, loads[Aligned(plan.peers)], plan};
    const int64_t divisor = 64LL * plan.peers;
    const int64_t target = (sum * 65 + divisor - 1) / divisor;
    return balance.Build(totals, access, target < limit ? static_cast<int32_t>(target) : limit);
}

__aicore__ inline int64_t LoadReplicaTotals(LocalTensor<int32_t> totals, GM_ADDR reduced, int32_t experts,
                                             int32_t peers, int32_t source_cap, int32_t top_k) {
    // Every source is checked by the rendering pass. Until then, bound
    // the sum so even a malformed wire cannot overflow an owner load.
    Load(totals, reduced, experts);
    int64_t sum = 0;
    for (int32_t e = 0; e < experts; ++e) sum += totals.GetValue(e);
    if (sum > static_cast<int64_t>(peers) * source_cap * top_k) AscendC::Trap();
    return sum;
}

template <class Tensor>
__aicore__ inline void FinishReplicaMatches(ReplicaCapacityPlan<Tensor> plan, Tensor totals, Tensor remap,
                                           Tensor logical, Tensor loads, Tensor copies, Tensor nodes,
                                           Tensor access, int32_t policy) {
    const int32_t peers = plan.peers, home = plan.home, slots = plan.slots;
    const int32_t peer_stride = Aligned(peers);
    // Reuse the input row, transfer order and load scratch. All three
    // are dead after matching. No additional GM, UB or host decision.
    hyper_multicore::moe_route::ReplicaCuts<Tensor> cuts{
        totals, remap, logical, remap[peers], loads, loads[peer_stride], home};
    cuts.Adjust(copies, peers);
    if (policy == kSpreadBands || policy == kOrderedBands) {
        cuts.Exchange(copies, nodes, access, loads[2 * peer_stride], peers);
    }
    // Keep the single-slot route in the final, banded position.
    plan.Clear();
    if (copies.GetValue(0) < 0) remap.SetValue(0, INT32_MAX);
    for (int32_t g = 0; g < peers; ++g) plan.ids.SetValue((g + 1) * slots - 1, copies.GetValue(g));
}

template <bool Indexed = false>
__aicore__ inline void DecideReplicaPlan(
    GM_ADDR node_ids, GM_ADDR mte_edges, GM_ADDR copy_table, GM_ADDR local_map,
    GM_ADDR reduced, int32_t peers, int32_t home, int32_t cap, int32_t source_cap, int32_t top_k,
    int32_t receive_percent, int32_t bytes, int32_t policy, int32_t slots, GM_ADDR expanded,
    int32_t fixed_tail = 0) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, bytes);
    const auto memory = scratch.Get<int32_t>();
    const int32_t experts = peers * home, peer_stride = Aligned(peers);
    const auto logical = memory;
    const auto totals = logical[Aligned(3 + experts)];
    const auto remap = totals[Aligned(experts)];
    const auto access = remap[Aligned(3 * peers)];
    const auto nodes = access[Aligned(peers * peers)];
    const auto loads = nodes[peer_stride];
    const auto copies = loads[4 * peer_stride];

    Load(nodes, node_ids, peers);
    Load(access, mte_edges, peers * peers);
    const int64_t sum = LoadReplicaTotals(totals, reduced, experts, peers, source_cap, top_k);
    for (int32_t peer = 0; peer < peers; ++peer) copies.SetValue(peer, -1);
    const int32_t count = peers * slots, pitch = Aligned(count);
    const auto ids = copies[peer_stride];
    hyper_multicore::moe_route::ReplicaCapacityPlan<LocalTensor<int32_t>> plan{
        ids, ids[pitch], ids[2 * pitch], peers, home, slots, fixed_tail};
    // Both banks contribute to the load. Only the first bank can lend a weight.
    if (policy == kMoonEP) {
        hyper_multicore::moe_route::MoonEPPlan<LocalTensor<int32_t>> moon{
            totals, logical, ids[3 * pitch], loads, loads[peer_stride], loads[2 * peer_stride], plan};
        if (!moon.Build(static_cast<int32_t>(sum), access)) AscendC::Trap();
        remap.SetValue(0, -1);
        Store(expanded, ids, count);
        Store(expanded + pitch * sizeof(int32_t), plan.begin, count);
        Store(expanded + 2 * pitch * sizeof(int32_t), plan.end, count);
        Store(local_map, remap, peers);
        if constexpr (Indexed) {
            PublishReplicaDecision(reduced, totals, ids, count, ReplicaReceiveLimit(sum, peers, receive_percent, cap));
        }
        return;
    }
    bool multi = false;
    const int32_t limit = ReplicaReceiveLimit(sum, peers, receive_percent, cap);
    const bool balanced = TryBalance(plan, totals, access, logical, loads, sum, limit);
    if (!balanced) {
        MatchReplicas(totals, nodes, access, copies, loads, remap, peers, home, cap,
                      receive_percent, multi, home - plan.fixed_tail);
    }
    if (multi) {
        FinishReplicaMatches(plan, totals, remap, logical, loads, copies, nodes, access, policy);
    } else {
        if (!balanced && !plan.Fit(totals, access, loads, logical, limit, cap, receive_percent)) AscendC::Trap();
        // Suppress the narrow source-spreading pass. A negative keep
        // never denotes a valid K64 prefix.
        for (int32_t g = 0; g < peers; ++g) copies.SetValue(g, -1);
        remap.SetValue(0, -1);
        Store(expanded + pitch * sizeof(int32_t), plan.begin, count);
        Store(expanded + 2 * pitch * sizeof(int32_t), plan.end, count);
    }
    Store(expanded, ids, count);
    Store(copy_table, copies, peers);
    Store(local_map, remap, peers);
    if constexpr (Indexed) {
        PublishReplicaDecision(reduced, totals, ids, count, ReplicaRepairLimit(limit, cap, slots, receive_percent));
    }
}
constexpr int32_t kReplicaColumns = 16;

// One AIV per 64-byte stripe of experts. Before rendering, the padded wire
// stores inclusive source prefixes. No per-source workspace is allocated.
__aicore__ inline void ReduceReplicaPrefixes(GM_ADDR input, GM_ADDR prefixes, GM_ADDR totals,
                                          int32_t peers, int32_t experts, int32_t out_stride, int32_t source_cap,
    int32_t block, int32_t input_stride) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, (peers + 1) * kReplicaColumns * sizeof(int32_t));
    const auto data = scratch.Get<int32_t>();
    const auto sums = data[peers * kReplicaColumns];
    const int32_t begin = block * kReplicaColumns;
    const int32_t width = experts - begin < kReplicaColumns ? experts - begin : kReplicaColumns;
    const int32_t pitch = Aligned(width);
    LoadReplicaColumns(data, input, 3 + begin, peers, input_stride, width);
    for (int32_t j = 0; j < width; ++j) {
        int32_t sum = 0;
        for (int32_t i = 0; i < peers; ++i) {
            const int32_t pos = i * pitch + j, count = data.GetValue(pos);
            sum += count >= 0 && count <= source_cap ? count : 0;
            data.SetValue(pos, sum);
        }
        sums.SetValue(j, sum);
    }
    Store(totals + begin * sizeof(int32_t), sums, width);
    GlobalTensor<int32_t> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(prefixes) + begin);
    const DataCopyExtParams copy{static_cast<uint16_t>(peers), static_cast<uint32_t>(width * 4), 0,
                                 static_cast<uint32_t>((out_stride - width) * 4), 0};
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(target, data, copy);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// A source consumes its own prefix row before overwriting it with the wire.
// Cuts are global occurrence indices. Sort the two cuts before clipping
// either to the source, even when both lie before its first row.
__aicore__ inline void RenderBandedGuest(LocalTensor<int32_t> local, LocalTensor<int32_t> first,
    LocalTensor<int32_t> second, LocalTensor<int32_t> out, int32_t g, int32_t e, int32_t slot, int32_t rows) {
    const int32_t n = local.GetValue(8 * g), m = local.GetValue(8 * g + 1);
    const int32_t x = first.GetValue(e), y = second.GetValue(e);
    const bool last = local.GetValue(8 * g + 2);
    const bool swap = local.GetValue(8 * g + 3);
    if (n < 0 || n > rows || m < 0 || m > rows - n ||
        (y == slot && (swap || n + m != rows))) AscendC::Trap();
    out.SetValue(3 + slot, n);
    out.SetValue(3 + x, m);
    if (y != slot) out.SetValue(3 + y, rows - n - m);
    const int32_t head = swap ? y : x;
    first.SetValue(e, last ? ~head : head);
    second.SetValue(e, swap ? x : y);
}

__aicore__ inline void OrderReplicaCuts(LocalTensor<int32_t> copies, LocalTensor<int32_t> limits,
    LocalTensor<int32_t> lower, LocalTensor<int32_t> upper, LocalTensor<int32_t> first,
    LocalTensor<int32_t> second, int32_t peers, int32_t width, int32_t home) {
    for (int32_t g = 0; g < peers; ++g) {
        const auto expert = copies.GetValue(g);
        if (expert < 0) continue;
        const auto cut = limits.GetValue(g);
        if (cut < lower.GetValue(expert)) {
            upper.SetValue(expert, lower.GetValue(expert));
            second.SetValue(expert, first.GetValue(expert));
            lower.SetValue(expert, cut);
            first.SetValue(expert, g * width + home);
        } else {
            upper.SetValue(expert, cut);
            second.SetValue(expert, g * width + home);
        }
    }
}

__aicore__ inline void RenderSplitGuests(LocalTensor<int32_t> copies, LocalTensor<int32_t> limits,
    LocalTensor<int32_t> prefixes, LocalTensor<int32_t> map, LocalTensor<int32_t> out,
    int32_t peers, int32_t home, GM_ADDR table, int32_t src) {
    const int32_t width = home + 1, experts = peers * home;
    const auto lower = map[experts], first = map[2 * experts];
    const auto upper = map[3 * experts], second = map[4 * experts];
    OrderReplicaCuts(copies, limits, lower, upper, first, second, peers, width, home);
    const auto local = map[table ? Aligned(5 * experts) : 0];
    if (table) LoadReplicaColumns(local, table, 8 * src, peers, 8 * peers, 8);
    for (int32_t g = 0; g < peers; ++g) {
        const auto e = copies.GetValue(g);
        if (e < 0 || first.GetValue(e) != g * width + home) continue;
        const int32_t slot = e + e / home, rows = out.GetValue(3 + slot);
        if (table) {
            // A swapped pair may refer to g again after publishing its map.
            if (limits.GetValue(g) != lower.GetValue(e)) continue;
            RenderBandedGuest(local, first, second, out, g, e, slot, rows);
            continue;
        }
        const auto end = prefixes.GetValue(e), start = end - rows;
        const auto a = lower.GetValue(e), b = upper.GetValue(e);
        const int32_t lo = a <= start ? 0 : (a >= end ? rows : a - start);
        const int32_t hi = b <= start ? 0 : (b >= end ? rows : b - start);
        out.SetValue(3 + slot, lo);
        out.SetValue(3 + first.GetValue(e), hi - lo);
        if (hi < rows) out.SetValue(3 + second.GetValue(e), rows - hi);
        lower.SetValue(e, lo);
        upper.SetValue(e, hi);
    }
}

__aicore__ inline void ExpandReplicaSlots(LocalTensor<int32_t> out, LocalTensor<int32_t> map,
    LocalTensor<int32_t> wide, LocalTensor<int32_t> starts, int32_t peers, int32_t home, int32_t width) {
    for (int32_t i = 0; i < 3; ++i) wide.SetValue(i, out.GetValue(i));
    for (int32_t p = 0; p < peers; ++p) {
        for (int32_t j = 0; j < width; ++j) {
            const int32_t dst = p * width + j;
            const int32_t src = p * (home + 1) + (j < home ? j : home);
            const bool active = j < home || j == width - 1;
            wide.SetValue(3 + dst, active ? out.GetValue(3 + src) : 0);
            starts.SetValue(dst, active ? map.GetValue(src) : 0);
        }
    }
}

__aicore__ inline int32_t ClampReplicaCut(int32_t n, int32_t size) {
    return n <= 0 ? 0 : (n < size ? n : size);
}

// Each physical slot has one contiguous interval in the permuted source.
// Preserve the ordinary source order (including a swapped pair) on the fast
// path. The repair path cuts the concatenation of the sources in rank order.
__aicore__ inline void RenderCapacityRows(LocalTensor<int32_t> out, LocalTensor<int32_t> prefixes,
    LocalTensor<int32_t> map, LocalTensor<int32_t> wide, LocalTensor<int32_t> starts, GM_ADDR expanded,
    int32_t peers, int32_t home, int32_t slots, bool repair, bool moon) {
    const int32_t experts = peers * home, width = home + slots;
    if (!repair) LogicalRowStarts(out[3], map, map[2 * experts], map[4 * experts], peers, home + 1, home);
    ExpandReplicaSlots(out, map, wide, starts, peers, home, width);
    if (!repair) return;
    const int32_t count = peers * slots, pitch = Aligned(count);
    const auto ids = map, lower = map[pitch], upper = map[2 * pitch];
    Load(ids, expanded, count);
    Load(lower, expanded + pitch * sizeof(int32_t), count);
    Load(upper, expanded + 2 * pitch * sizeof(int32_t), count);
    for (int32_t i = 0; i < count; ++i) {
        const int32_t e = ids.GetValue(i);
        if (e < 0) continue;
        const int32_t source = e / home * (home + 1) + e % home;
        const int32_t owner = e / home * width + e % home;
        const int32_t guest = i / slots * width + home + i % slots;
        const int32_t size = out.GetValue(3 + source);
        const int32_t base = prefixes.GetValue(e) - size;
        const int32_t left = lower.GetValue(i) - base, right = upper.GetValue(i) - base;
        const int32_t lo = ClampReplicaCut(left, size);
        const int32_t hi = ClampReplicaCut(right, size);
        const int32_t n = hi - lo;
        starts.SetValue(guest, starts.GetValue(owner) + lo);
        wide.SetValue(3 + guest, n);
        wide.SetValue(3 + owner, wide.GetValue(3 + owner) - n);
    }
    // MoonEP keeps the owner's interval in destination order. Move its
    // start only after every guest has read the original logical base.
    if (moon) {
        for (int32_t i = 0; i < count; ++i) {
            const int32_t e = ids.GetValue(i);
            if (e < 0 || i / slots >= e / home) continue;
            const int32_t owner = e / home * width + e % home;
            const int32_t guest = i / slots * width + home + i % slots;
            starts.SetValue(owner, starts.GetValue(owner) + wide.GetValue(3 + guest));
        }
    }
}

__aicore__ inline void RenderReplicaRow(
    GM_ADDR input, GM_ADDR output, GM_ADDR copy_table, GM_ADDR keep, GM_ADDR local_map,
    int32_t peers, int32_t home, int32_t source_cap, int32_t top_k, int32_t out_stride,
    int32_t bytes, GM_ADDR table, int32_t slots, GM_ADDR expanded, bool moon,
    int32_t src, int32_t input_stride) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, bytes);
    const int32_t experts = peers * home, width = home + 1;
    const int32_t in_stride = 3 + experts, nout = 3 + peers * width;
    const auto in = scratch.Get<int32_t>();
    const auto prefixes = in[Aligned(in_stride)];
    const auto copies = prefixes[Aligned(experts)];
    const auto limits = copies[Aligned(peers)];
    const auto out = limits[Aligned(peers)];
    const auto map = out[Aligned(nout)];
    auto row = output + src * out_stride * sizeof(int32_t);
    Load(in, input + src * input_stride * sizeof(int32_t), in_stride);
    Load(prefixes, row, experts);
    if (!moon) Load(copies, copy_table, peers);
    Load(limits, keep, peers);
    const auto tokens = in.GetValue(1);
    bool valid = !in.GetValue(0) && tokens >= 0 && tokens <= source_cap;
    int64_t submitted = 0;
    for (int32_t i = 0; i < peers; ++i) {
        for (int32_t j = 0; j < home; ++j) {
            const int32_t id = i * home + j, slot = i * width + j;
            const auto count = in.GetValue(3 + id);
            valid &= count >= 0 && count <= tokens && count <= source_cap;
            const int32_t rows = valid ? count : 0;
            out.SetValue(3 + slot, rows);
            map.SetValue(id, valid ? static_cast<int32_t>(submitted) : 0);
            map.SetValue(experts + id, INT32_MAX);
            map.SetValue(2 * experts + id, slot);
            map.SetValue(3 * experts + id, INT32_MAX);
            map.SetValue(4 * experts + id, slot);
            submitted += count;
            valid &= submitted <= static_cast<int64_t>(source_cap) * top_k;
        }
        out.SetValue(3 + i * width + home, 0);
    }
    valid &= submitted == static_cast<int64_t>(tokens) * top_k;
    out.SetValue(0, valid ? 0 : 1);
    out.SetValue(1, tokens);
    out.SetValue(2, in.GetValue(2));
    const bool repair = limits.GetValue(0) < 0;
    if (!repair) RenderSplitGuests(copies, limits, prefixes, map, out, peers, home, table, src);
    const int32_t columns = experts + peers * slots;
    // The original map stores the starting offset by logical expert.
    if (repair) {
        for (int32_t i = experts - 1; i >= 0; --i) map.SetValue(i + i / home, map.GetValue(i));
        for (int32_t i = 1; i <= peers; ++i) map.SetValue(i * width - 1, 0);
    }
    const auto wide = map[Aligned(5 * experts) + 8 * peers];
    const auto starts = wide[Aligned(columns + 3)];
    RenderCapacityRows(out, prefixes, map, wide, starts, expanded, peers, home, slots, repair, moon);
    Store(row, wide, columns + 3);
    Store(local_map + src * ((columns + 15) / 16 * 16) * sizeof(int32_t), starts, columns);
}
}  // namespace hyper_multicore::moe_route
