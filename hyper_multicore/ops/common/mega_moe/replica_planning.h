// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "route_metadata.h"
#include "replica_validation.h"
#include "guest_bands.h"
#include "replica_cuts.h"
#include "replica_quota.h"
#include "moon_ep_plan.h"

namespace hyper_multicore::moe_route {
// The host passes the same band layout to placement and offset construction.
// MoonEP uses a distinct placement policy and no transfer bands.
constexpr int32_t kSpreadBands = 1;
constexpr int32_t kMoonEP = 2;
constexpr int32_t kOrderedBands = 3;

// Direct UB pointer view eliminates AscendC LocalTensor descriptor copies and
// IO-typed scalar accessors inside tight single-core planning loops.
template <typename T>
struct RawUbView {
    __ubuf__ T *ptr;
    __aicore__ inline T GetValue(int32_t i) const { return ptr[i]; }
    __aicore__ inline void SetValue(int32_t i, T v) const { ptr[i] = v; }
    __aicore__ inline RawUbView operator[](int32_t off) const { return {ptr + off}; }
};

template <typename T>
__aicore__ inline RawUbView<T> AsRawUb(const LocalTensor<T> &tensor) {
    return {reinterpret_cast<__ubuf__ T *>(tensor.GetPhyAddr())};
}

// Stack-resident scalar view for bounded planning arrays to avoid repeated UB reads/writes.
template <typename T>
struct StackView {
    T *ptr;
    __aicore__ inline T GetValue(int32_t i) const { return ptr[i]; }
    __aicore__ inline void SetValue(int32_t i, T v) const { ptr[i] = v; }
    __aicore__ inline StackView operator[](int32_t off) const { return {ptr + off}; }
};

struct BitAccessView {
    const uint32_t *masks;
    int32_t peers;
    __aicore__ inline int32_t GetValue(int32_t idx) const {
        return static_cast<int32_t>((masks[idx / peers] >> (idx % peers)) & 1U);
    }
};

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

template <class Tensor, class Output>
__aicore__ inline void LogicalRowStarts(Tensor counts, Output out, Tensor first,
    Tensor second, int32_t p, int32_t width, int32_t home) {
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

template <class Tensor>
__aicore__ inline void FindReplicaPeak(Tensor loads, Tensor copies, int32_t peers,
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

template <class Tensor, class Access = Tensor>
__aicore__ inline void FindReplicaGuest(Tensor loads, Tensor nodes,
    Tensor copies, Tensor degree, Access access,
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
__aicore__ inline void FindReplicaExpert(Tensor totals, int32_t owner, int32_t home,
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
__aicore__ inline void CommitReplicaPrefix(Tensor totals, Tensor loads,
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
template <class Tensor, class Access = Tensor>
__aicore__ inline bool MultiOwnerPlan(Tensor totals, Tensor nodes,
                                      Access access, Tensor copies,
                                      Tensor loads, Tensor scratch,
                                      int32_t peers, int32_t home, int32_t cap, bool prefer_whole, bool mapped,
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
        FindReplicaExpert(totals, owner, home, spare, expert, rows);
        if (expert < 0) break;
        // A near-capacity expert can dominate a lightly loaded guest. When the owner
        // must offload over half, allow only the excess plus one K64 round-off.
        const int32_t excess = peak - limit;
        if (split && totals.GetValue(expert) > 0 && rows >= cap - cap / home &&
            rows > 2LL * cold && excess > rows / 2 && spare > excess + 63LL) {
            spare = excess + 63;
        }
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

__aicore__ inline bool CanTightenReplicaLimit(int64_t proposed, int64_t fill, int32_t goal, int32_t largest) {
    return proposed < fill && proposed < goal && largest <= 3 * proposed;
}

template <class Tensor>
__aicore__ inline int64_t CountReplicaRows(Tensor totals, Tensor loads, int32_t peers, int32_t home, int32_t &largest) {
    int64_t total_rows = 0;
    for (int32_t peer = 0; peer < peers; ++peer) {
        int32_t rows = 0;
        for (int32_t id = peer * home; id < (peer + 1) * home; ++id) {
            const auto count = totals.GetValue(id);
            rows += count;
            if (count > largest) largest = count;
        }
        loads.SetValue(peer, rows);
        total_rows += rows;
    }
    return total_rows;
}

template <class Tensor, class Access>
__aicore__ inline bool MatchRelaxed(Tensor totals, Tensor nodes, Access access, Tensor copies, Tensor loads,
    Tensor scratch, int32_t peers, int32_t home, int32_t largest_expert, int64_t fill, int32_t goal, int32_t cap) {
    return (fill < goal && largest_expert <= 3 * fill &&
               MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home,
                              static_cast<int32_t>(fill), false, true, true)) ||
        MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, goal, false, true, true) ||
        (goal < cap && MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, cap,
                                      false, true, true)) ||
        MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, cap, true, true) ||
        MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home, cap, true, false);
}

// Try the mean plus one expert, then 1.5 times the mean and the hard limit.
// Each failed attempt restores the exact original loads and expert totals.
template <class Tensor, class Access = Tensor>
__aicore__ inline int32_t MatchReplicas(Tensor totals, Tensor nodes,
                                        Access access, Tensor copies,
                                        Tensor loads, Tensor scratch,
                                        int32_t peers, int32_t home, int32_t cap, int32_t receive_percent,
                                        bool &matched, int32_t tight_fill = 0) {
    int32_t largest_expert = 0;
    const int64_t total_rows = CountReplicaRows(totals, loads, peers, home, largest_expert);
    cap = hyper_multicore::moe_route::ReplicaReceiveLimit(total_rows, peers, receive_percent, cap);
    const int64_t divisor = 128LL * peers, scale = 64LL * peers * home;
    const int64_t target = (3 * total_rows + divisor - 1) / divisor * 64;
    const int32_t goal = target < cap ? static_cast<int32_t>(target) : cap;
    const int64_t fill = ((home + 1LL) * total_rows + scale - 1) / scale * 64;
    const int64_t pct_scale = 6400LL * peers;
    const int64_t f108 = (108LL * total_rows + pct_scale - 1) / pct_scale * 64;
    const int64_t f105 = (105LL * total_rows + pct_scale - 1) / pct_scale * 64;
    const int64_t f103 = (103LL * total_rows + pct_scale - 1) / pct_scale * 64;
    matched = false;
    if (tight_fill >= 3 && CanTightenReplicaLimit(f103, fill, goal, largest_expert)) {
        matched = MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home,
                                 static_cast<int32_t>(f103), false, true, true);
    }
    if (!matched && tight_fill >= 2 && CanTightenReplicaLimit(f105, fill, goal, largest_expert)) {
        matched = MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home,
                                 static_cast<int32_t>(f105), false, true, true);
    }
    if (!matched && tight_fill >= 1 && CanTightenReplicaLimit(f108, fill, goal, largest_expert)) {
        matched = MultiOwnerPlan(totals, nodes, access, copies, loads, scratch, peers, home,
                                 static_cast<int32_t>(f108), false, true, true);
    }
    if (!matched) {
        matched = MatchRelaxed(totals, nodes, access, copies, loads, scratch, peers, home,
                               largest_expert, fill, goal, cap);
    }
    return cap;
}

template <class Plan, class Tensor>
__aicore__ inline void RepairReplicaCapacity(Plan &plan, Tensor totals, Tensor access,
    Tensor loads, Tensor logical, int32_t limit,
    int32_t cap, int32_t slots, int32_t receive_percent) {
    // Try the full slot budget at the live target first. The K64
    // envelope is only a fallback for a failed construction.
    if (!plan.Repair(totals, access, loads, logical, limit)) {
        const auto bound = hyper_multicore::moe_route::ReplicaRepairLimit(
            limit, cap, slots, receive_percent);
        if (bound <= limit) AscendC::Trap();
        plan.Clear();
        if (!plan.Repair(totals, access, loads, logical, bound)) AscendC::Trap();
    }
}

// Totals are dead after planning. Publish the capacity and empty decision
// on this same line before the existing inter-lane decision fence.
template <class Tensor>
__aicore__ inline void PublishReplicaDecision(GM_ADDR reduced, LocalTensor<int32_t> totals_t,
                                              Tensor totals, Tensor ids, int32_t count, int32_t limit) {
    int32_t active = 0;
    for (int32_t i = 0; i < count; ++i) active |= ids.GetValue(i) >= 0;
    totals.SetValue(0, limit);
    totals.SetValue(1, active);
    Store(reduced, totals_t, 2);
}

struct ReplicaViews {
    RawUbView<int32_t> totals, nodes, access, copies, loads, remap, logical, ids;
};

using RawReplicaPlan = ReplicaCapacityPlan<RawUbView<int32_t>>;

__aicore__ inline void UpdateCuts(const ReplicaViews &v, int32_t peers, int32_t home, int32_t policy) {
    const auto stride = Aligned(peers);
    ReplicaCuts<RawUbView<int32_t>> cuts{
        v.totals, v.remap, v.logical, v.remap[peers], v.loads, v.loads[stride], home};
    cuts.Adjust(v.copies, peers);
    if (policy == kSpreadBands || policy == kOrderedBands) {
        cuts.Exchange(v.copies, v.nodes, v.access, v.loads[2 * stride], peers);
    }
}

__aicore__ inline void RepairUnmatchedPlan(RawReplicaPlan &plan, const ReplicaViews &v, int32_t limit,
    int32_t cap, int32_t peers, int32_t slots, int32_t receive_percent) {
    RepairReplicaCapacity(plan, v.totals, v.access, v.loads, v.logical, limit, cap, slots, receive_percent);
    // A negative keep tells the renderer that the narrow spreading pass cannot be used.
    for (int32_t g = 0; g < peers; ++g) v.copies.SetValue(g, -1);
    v.remap.SetValue(0, -1);
}

// Stack bounds are storage capacities. Larger plans use the checked UB layout.
constexpr int kPeerMaskBits = sizeof(uint32_t) * 8;
// One KiB each for totals and logical IDs, independent of the peer access masks.
constexpr int kStackExpertCapacity = 1024 / sizeof(int32_t);
__aicore__ inline bool FitsMatchStack(int32_t peers, int32_t home) {
    return peers > 0 && home > 0 && Aligned(peers) <= kPeerMaskBits &&
           home <= kStackExpertCapacity / peers;
}

__aicore__ inline int32_t MatchStackReplicas(RawReplicaPlan &plan, const ReplicaViews &v, int32_t peers,
    int32_t home, int32_t slots, int32_t cap, int32_t receive_percent, int32_t policy, int32_t tight_fill,
    bool &multi, int32_t &active) {
    const int32_t experts = peers * home, peer_stride = Aligned(peers);
    int32_t totals_s[kStackExpertCapacity];
    int32_t nodes_s[kPeerMaskBits];
    int32_t copies_s[kPeerMaskBits];
    int32_t loads_s[4 * kPeerMaskBits];
    int32_t remap_s[3 * kPeerMaskBits];
    int32_t logical_s[kStackExpertCapacity];
    uint32_t access_mask[kPeerMaskBits];
    // The caller has checked the aggregate row bound before choosing the storage layout.
    for (int32_t e = 0; e < experts; ++e) totals_s[e] = v.totals.GetValue(e);
    for (int32_t p = 0; p < peers; ++p) {
        nodes_s[p] = v.nodes.GetValue(p);
        copies_s[p] = -1;
        uint32_t mask = 0;
        const int32_t row_off = p * peers;
        for (int32_t q = 0; q < peers; ++q) {
            if (v.access.GetValue(row_off + q)) mask |= (1U << q);
        }
        access_mask[p] = mask;
    }
    StackView<int32_t> sv_totals{totals_s};
    StackView<int32_t> sv_nodes{nodes_s};
    StackView<int32_t> sv_copies{copies_s};
    StackView<int32_t> sv_loads{loads_s};
    StackView<int32_t> sv_remap{remap_s};
    StackView<int32_t> sv_logical{logical_s};
    BitAccessView bv_access{access_mask, peers};
    const int32_t limit = MatchReplicas(sv_totals, sv_nodes, bv_access, sv_copies, sv_loads, sv_remap,
                                        peers, home, cap, receive_percent, multi, tight_fill);
    plan.Clear();
    if (multi) {
        hyper_multicore::moe_route::ReplicaCuts<StackView<int32_t>> cuts{
            sv_totals, sv_remap, sv_logical, sv_remap[peers], sv_loads, sv_loads[peer_stride], home};
        cuts.Adjust(sv_copies, peers);
        if (policy == kSpreadBands || policy == kOrderedBands) {
            cuts.Exchange(sv_copies, sv_nodes, bv_access, sv_loads[2 * peer_stride], peers);
        }
        if (copies_s[0] < 0) remap_s[0] = INT32_MAX;
        for (int32_t g = 0; g < peers; ++g) {
            const int32_t c = copies_s[g];
            v.copies.SetValue(g, c);
            v.remap.SetValue(g, remap_s[g]);
            v.ids.SetValue((g + 1) * slots - 1, c);
            active |= (c >= 0);
        }
    } else {
        // Failed matching restores the exact totals and loads for the general capacity repair.
        for (int32_t e = 0; e < experts; ++e) v.totals.SetValue(e, totals_s[e]);
        for (int32_t p = 0; p < peers; ++p) v.loads.SetValue(p, loads_s[p]);
        RepairUnmatchedPlan(plan, v, limit, cap, peers, slots, receive_percent);
    }
    return limit;
}

__aicore__ inline int32_t MatchUbReplicas(RawReplicaPlan &plan, const ReplicaViews &v, int32_t peers,
    int32_t home, int32_t slots, int32_t cap, int32_t receive_percent, int32_t policy, int32_t tight_fill,
    bool &multi) {
    const int32_t limit = MatchReplicas(v.totals, v.nodes, v.access, v.copies, v.loads, v.remap,
                                        peers, home, cap, receive_percent, multi, tight_fill);
    if (multi) UpdateCuts(v, peers, home, policy);
    plan.Clear();
    if (multi) {
        if (v.copies.GetValue(0) < 0) v.remap.SetValue(0, INT32_MAX);
        for (int32_t g = 0; g < peers; ++g) v.ids.SetValue((g + 1) * slots - 1, v.copies.GetValue(g));
    } else {
        RepairUnmatchedPlan(plan, v, limit, cap, peers, slots, receive_percent);
    }
    return limit;
}

__aicore__ inline int32_t HasReplicas(RawUbView<int32_t> ids, int32_t count) {
    int32_t active = 0;
    for (int32_t i = 0; i < count; ++i) active |= ids.GetValue(i) >= 0;
    return active;
}

template <bool Indexed = false>
__aicore__ inline void DecideReplicaPlan(
    GM_ADDR node_ids, GM_ADDR mte_edges, GM_ADDR copy_table, GM_ADDR local_map,
    GM_ADDR reduced, int32_t peers, int32_t home, int32_t cap, int32_t source_cap, int32_t top_k,
    int32_t receive_percent, int32_t bytes, int32_t policy, int32_t slots, GM_ADDR expanded,
    int32_t tight_fill = 0) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, bytes);
    const auto memory = scratch.Get<int32_t>();
    const int32_t experts = peers * home, peer_stride = Aligned(peers);
    const auto logical_t = memory;
    const auto totals_t = logical_t[Aligned(3 + experts)];
    const auto remap_t = totals_t[Aligned(experts)];
    const auto access_t = remap_t[Aligned(3 * peers)];
    const auto nodes_t = access_t[Aligned(peers * peers)];
    const auto loads_t = nodes_t[peer_stride];
    const auto copies_t = loads_t[4 * peer_stride];
    const int32_t count = peers * slots, pitch = Aligned(count);
    const auto ids_t = copies_t[peer_stride];

    // Batch all three independent GM->UB transfers behind a single MTE2_S fence.
    LoadAsync(nodes_t, node_ids, peers);
    LoadAsync(access_t, mte_edges, peers * peers);
    LoadAsync(totals_t, reduced, experts);
    WaitLoad();

    const auto logical = AsRawUb(logical_t);
    const auto totals = AsRawUb(totals_t);
    const auto remap = AsRawUb(remap_t);
    const auto access = AsRawUb(access_t);
    const auto nodes = AsRawUb(nodes_t);
    const auto loads = AsRawUb(loads_t);
    const auto copies = AsRawUb(copies_t);
    const auto ids = AsRawUb(ids_t);

    int64_t sum = 0;
    for (int32_t e = 0; e < experts; ++e) sum += totals.GetValue(e);
    if (sum > static_cast<int64_t>(peers) * source_cap * top_k) AscendC::Trap();
    for (int32_t peer = 0; peer < peers; ++peer) copies.SetValue(peer, -1);
    hyper_multicore::moe_route::ReplicaCapacityPlan<RawUbView<int32_t>> plan{
        ids, ids[pitch], ids[2 * pitch], peers, home, slots};
    if (policy == kMoonEP) {
        hyper_multicore::moe_route::MoonEPPlan<RawUbView<int32_t>> moon{
            totals, logical, ids[3 * pitch], loads, loads[peer_stride], loads[2 * peer_stride], plan};
        if (!moon.Build(static_cast<int32_t>(sum), access)) AscendC::Trap();
        remap.SetValue(0, -1);
        if constexpr (Indexed) {
            const int32_t active = HasReplicas(ids, count);
            totals.SetValue(0, ReplicaReceiveLimit(sum, peers, receive_percent, cap));
            totals.SetValue(1, active);
        }
        BeginStore();
        StoreAsync(expanded, ids_t, count);
        StoreAsync(expanded + pitch * sizeof(int32_t), ids_t[pitch], count);
        StoreAsync(expanded + 2 * pitch * sizeof(int32_t), ids_t[2 * pitch], count);
        StoreAsync(local_map, remap_t, peers);
        if constexpr (Indexed) StoreAsync(reduced, totals_t, 2);
        WaitStore();
        return;
    }
    const ReplicaViews views{totals, nodes, access, copies, loads, remap, logical, ids};
    bool multi = false;
    int32_t active = 0;
    int32_t limit = 0;
    const bool stack = FitsMatchStack(peers, home);
    if (stack) {
        limit = MatchStackReplicas(plan, views, peers, home, slots, cap, receive_percent, policy, tight_fill,
                                   multi, active);
    } else {
        limit = MatchUbReplicas(plan, views, peers, home, slots, cap, receive_percent, policy, tight_fill, multi);
    }
    if constexpr (Indexed) {
        const int32_t pub_limit = ReplicaRepairLimit(limit, cap, slots, receive_percent);
        if (!stack || !multi) active = HasReplicas(ids, count);
        totals.SetValue(0, pub_limit);
        totals.SetValue(1, active);
    }
    // Batch all output UB->GM transfers behind a single S_MTE3/MTE3_S fence pair.
    BeginStore();
    if (!multi) {
        StoreAsync(expanded + pitch * sizeof(int32_t), ids_t[pitch], count);
        StoreAsync(expanded + 2 * pitch * sizeof(int32_t), ids_t[2 * pitch], count);
    }
    StoreAsync(expanded, ids_t, count);
    StoreAsync(copy_table, copies_t, peers);
    StoreAsync(local_map, remap_t, peers);
    if constexpr (Indexed) StoreAsync(reduced, totals_t, 2);
    WaitStore();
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
    const auto data_v = AsRawUb(data);
    const auto sums_v = AsRawUb(sums);
    for (int32_t j = 0; j < width; ++j) {
        int32_t sum = 0;
        for (int32_t i = 0; i < peers; ++i) {
            const int32_t pos = i * pitch + j, count = data_v.GetValue(pos);
            sum += count >= 0 && count <= source_cap ? count : 0;
            data_v.SetValue(pos, sum);
        }
        sums_v.SetValue(j, sum);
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
template <class Tensor>
__aicore__ inline void RenderBandedGuest(Tensor local, Tensor first,
    Tensor second, Tensor out, int32_t g, int32_t e, int32_t slot, int32_t rows) {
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

template <class CopyTensor, class Tensor>
__aicore__ inline void OrderReplicaCuts(CopyTensor copies, CopyTensor limits,
    Tensor lower, Tensor upper, Tensor first,
    Tensor second, int32_t peers, int32_t width, int32_t home) {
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

__aicore__ inline int32_t LocalCut(int32_t cut, int32_t start, int32_t end, int32_t rows) {
    return cut <= start ? 0 : (cut >= end ? rows : cut - start);
}

__aicore__ inline bool CanSpreadSingleGuest(bool spread, int32_t lower, int32_t upper, int32_t rows) {
    return spread && upper == INT32_MAX && lower > 0 && rows > 0;
}

template <class CopyTensor, class Tensor>
__aicore__ inline void RenderSplitGuests(CopyTensor copies, CopyTensor limits,
    Tensor prefixes, LocalTensor<int32_t> map_t, Tensor map, Tensor out,
    int32_t peers, int32_t home, GM_ADDR table, int32_t src, GM_ADDR quotas) {
    const int32_t width = home + 1, experts = peers * home;
    const auto lower = map[experts], first = map[2 * experts];
    const auto upper = map[3 * experts], second = map[4 * experts];
    OrderReplicaCuts(copies, limits, lower, upper, first, second, peers, width, home);
    const auto local_t = map_t[Aligned(5 * experts)];
    const auto local = map[Aligned(5 * experts)];
    if (table) LoadReplicaColumns(local_t, table, 8 * src, peers, 8 * peers, 8);
    // Unlike compact rendering, this path consumes the entire quota row before
    // the wide output is written. It may reuse the adjacent wide row as scratch.
    if (quotas) Load(local_t, quotas, experts);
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
        int32_t lo = LocalCut(a, start, end, rows);
        const int32_t hi = LocalCut(b, start, end, rows);
        const int32_t guest = first.GetValue(e);
        if (CanSpreadSingleGuest(quotas != nullptr, a, b, rows)) {
            if (SingleGuestRows(local.GetValue(e), {start, end}, a, lo, peers)) first.SetValue(e, ~guest);
            if (lo < 0 || lo > rows) AscendC::Trap();
        }
        out.SetValue(3 + slot, lo);
        out.SetValue(3 + guest, hi - lo);
        if (hi < rows) out.SetValue(3 + second.GetValue(e), rows - hi);
        lower.SetValue(e, lo);
        upper.SetValue(e, hi);
    }
}

template <class Tensor>
__aicore__ inline void ExpandReplicaSlots(Tensor out, Tensor map,
    Tensor wide, Tensor starts, int32_t peers, int32_t home, int32_t width) {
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
template <class Tensor>
__aicore__ inline void RenderCapacityRows(Tensor out, Tensor prefixes,
    LocalTensor<int32_t> map_t, Tensor map, Tensor wide, Tensor starts, GM_ADDR expanded,
    int32_t peers, int32_t home, int32_t slots, bool repair, bool moon) {
    const int32_t experts = peers * home, width = home + slots;
    if (!repair) LogicalRowStarts(out[3], map, map[2 * experts], map[4 * experts], peers, home + 1, home);
    ExpandReplicaSlots(out, map, wide, starts, peers, home, width);
    if (!repair) return;
    const int32_t count = peers * slots, pitch = Aligned(count);
    const auto ids = map, lower = map[pitch], upper = map[2 * pitch];
    SetFlag<HardEvent::S_MTE2>(0);
    WaitFlag<HardEvent::S_MTE2>(0);
    LoadAsync(map_t, expanded, count);
    LoadAsync(map_t[pitch], expanded + pitch * sizeof(int32_t), count);
    LoadAsync(map_t[2 * pitch], expanded + 2 * pitch * sizeof(int32_t), count);
    WaitLoad();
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

__aicore__ inline void ReadCompactCounts(RawUbView<int32_t> in, RawUbView<int32_t> wide,
    RawUbView<int32_t> starts, int32_t *row_counts, int32_t peers, int32_t home, int32_t wide_width,
    int32_t source_cap, int32_t top_k) {
    const int32_t tokens = in.GetValue(1);
    bool valid = !in.GetValue(0) && tokens >= 0 && tokens <= source_cap;
    int64_t submitted = 0;
    for (int32_t i = 0; i < peers; ++i) {
        for (int32_t j = 0; j < home; ++j) {
            const int32_t id = i * home + j;
            const auto count = in.GetValue(3 + id);
            valid &= count >= 0 && count <= tokens && count <= source_cap;
            row_counts[id] = valid ? count : 0;
            submitted += count;
            valid &= submitted <= static_cast<int64_t>(source_cap) * top_k;
        }
    }
    valid &= submitted == static_cast<int64_t>(tokens) * top_k;
    wide.SetValue(0, valid ? 0 : 1);
    wide.SetValue(1, tokens);
    wide.SetValue(2, in.GetValue(2));
    for (int32_t p = 0; p < peers; ++p) {
        for (int32_t j = home; j < wide_width; ++j) {
            const int32_t dst = p * wide_width + j;
            wide.SetValue(3 + dst, 0);
            starts.SetValue(dst, 0);
        }
    }
}

struct ReplicaSplit {
    int32_t expert;
    int32_t lower;
    int32_t upper;
    int32_t first_g;
    int32_t second_g;
    int32_t owner_rows;
    int32_t guest_a_dst;
    int32_t guest_a_rows;
    int32_t guest_b_dst;
    int32_t guest_b_rows;
    bool reverse;
    bool has_second;
};

__aicore__ inline int32_t IndexReplicaSplits(RawUbView<int32_t> copies, RawUbView<int32_t> limits,
    int32_t peers, int32_t experts, int8_t *split_idx, ReplicaSplit *splits) {
    for (int32_t i = 0; i < experts; ++i) split_idx[i] = -1;
    int32_t num_splits = 0;
    for (int32_t g = 0; g < peers; ++g) {
        const int32_t e = copies.GetValue(g);
        if (e < 0) continue;
        const int32_t cut = limits.GetValue(g);
        int8_t idx = split_idx[e];
        if (idx < 0) {
            idx = static_cast<int8_t>(num_splits++);
            split_idx[e] = idx;
            splits[idx] = {e, cut, INT32_MAX, g, -1, 0, 0, 0, 0, 0, false, false};
        } else {
            ReplicaSplit &sp = splits[idx];
            if (cut < sp.lower) {
                sp.upper = sp.lower;
                sp.second_g = sp.first_g;
                sp.lower = cut;
                sp.first_g = g;
            } else {
                sp.upper = cut;
                sp.second_g = g;
            }
        }
    }
    return num_splits;
}

__aicore__ inline void SetLocalSplit(ReplicaSplit &sp, const int32_t *row_counts, RawUbView<int32_t> prefixes,
    RawUbView<int32_t> local, int32_t wide_width, bool spread, int32_t peers) {
    const int32_t e = sp.expert;
    const int32_t rows = row_counts[e];
    const int32_t end = prefixes.GetValue(e), start = end - rows;
    const int32_t a = sp.lower, b = sp.upper;
    int32_t lo = LocalCut(a, start, end, rows);
    const int32_t hi = LocalCut(b, start, end, rows);
    sp.reverse = false;
    if (CanSpreadSingleGuest(spread, a, b, rows)) {
        if (SingleGuestRows(local.GetValue(e), {start, end}, a, lo, peers)) sp.reverse = true;
        if (lo < 0 || lo > rows) AscendC::Trap();
    }
    sp.owner_rows = lo;
    sp.guest_a_dst = sp.first_g * wide_width + wide_width - 1;
    sp.guest_a_rows = hi - lo;
    sp.has_second = sp.second_g >= 0;
    if (sp.has_second) {
        if (sp.second_g == sp.first_g) AscendC::Trap();
        sp.guest_b_dst = sp.second_g * wide_width + wide_width - 1;
        sp.guest_b_rows = hi < rows ? rows - hi : 0;
    }
}

__aicore__ inline void WriteRowOffsets(RawUbView<int32_t> wide, RawUbView<int32_t> starts, int32_t peers,
    int32_t home, int32_t wide_width, const int32_t *row_counts, const int8_t *split_idx, const ReplicaSplit *splits) {
    int64_t prefix = 0;
    for (int32_t p = 0; p < peers; ++p) {
        for (int32_t j = 0; j < home; ++j) {
            const int32_t id = p * home + j;
            const int32_t owner_dst = p * wide_width + j;
            const int8_t idx = split_idx[id];
            if (idx < 0) {
                const int32_t r = row_counts[id];
                starts.SetValue(owner_dst, static_cast<int32_t>(prefix));
                wide.SetValue(3 + owner_dst, r);
                prefix += r;
            } else {
                const ReplicaSplit &sp = splits[idx];
                if (!sp.reverse) {
                    starts.SetValue(owner_dst, static_cast<int32_t>(prefix));
                    wide.SetValue(3 + owner_dst, sp.owner_rows);
                    prefix += sp.owner_rows;
                }
                starts.SetValue(sp.guest_a_dst, static_cast<int32_t>(prefix));
                wide.SetValue(3 + sp.guest_a_dst, sp.guest_a_rows);
                prefix += sp.guest_a_rows;
                if (sp.has_second) {
                    starts.SetValue(sp.guest_b_dst, static_cast<int32_t>(prefix));
                    wide.SetValue(3 + sp.guest_b_dst, sp.guest_b_rows);
                    prefix += sp.guest_b_rows;
                }
                if (sp.reverse) {
                    starts.SetValue(owner_dst, static_cast<int32_t>(prefix));
                    wide.SetValue(3 + owner_dst, sp.owner_rows);
                    prefix += sp.owner_rows;
                }
            }
        }
    }
}

__aicore__ inline void RenderCompactRow(GM_ADDR row, GM_ADDR source_starts, LocalTensor<int32_t> map_t,
    RawUbView<int32_t> in, RawUbView<int32_t> prefixes, RawUbView<int32_t> copies, RawUbView<int32_t> limits,
    int32_t peers, int32_t home, int32_t slots, bool spread, int32_t source_cap, int32_t top_k) {
    const int32_t experts = peers * home, columns = experts + peers * slots;
    const auto local_t = map_t[Aligned(5 * experts)];
    if (spread) {
        SetFlag<HardEvent::S_MTE2>(0);
        WaitFlag<HardEvent::S_MTE2>(0);
        LoadAsync(local_t, source_starts, experts);
        WaitLoad();
    }
    const auto wide_t = map_t[Aligned(5 * experts) + 8 * peers];
    const auto starts_t = wide_t[Aligned(columns + 3)];
    const auto wide = AsRawUb(wide_t);
    const auto starts = AsRawUb(starts_t);
    const auto local = AsRawUb(local_t);
    const int32_t wide_width = home + slots;
    int32_t row_counts[kStackExpertCapacity];
    ReadCompactCounts(in, wide, starts, row_counts, peers, home, wide_width, source_cap, top_k);
    int8_t split_idx[kStackExpertCapacity];
    ReplicaSplit splits[kPeerMaskBits];
    const int32_t count = IndexReplicaSplits(copies, limits, peers, experts, split_idx, splits);
    for (int32_t idx = 0; idx < count; ++idx) {
        SetLocalSplit(splits[idx], row_counts, prefixes, local, wide_width, spread, peers);
    }
    WriteRowOffsets(wide, starts, peers, home, wide_width, row_counts, split_idx, splits);
    BeginStore();
    StoreAsync(row, wide_t, columns + 3);
    StoreAsync(source_starts, starts_t, columns);
    WaitStore();
}

__aicore__ inline void ReadGeneralCounts(RawUbView<int32_t> in, RawUbView<int32_t> out, RawUbView<int32_t> map,
    int32_t peers, int32_t home, int32_t source_cap, int32_t top_k) {
    const int32_t experts = peers * home, width = home + 1;
    const int32_t tokens = in.GetValue(1);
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
}

__aicore__ inline bool CanRenderCompact(bool moon, GM_ADDR table, int32_t peers, int32_t home) {
    return !moon && table == nullptr && FitsMatchStack(peers, home) &&
           Aligned(peers * home) <= 8 * peers;
}

__aicore__ inline void RenderReplicaRow(
    GM_ADDR input, GM_ADDR output, GM_ADDR copy_table, GM_ADDR keep, GM_ADDR local_map,
    int32_t peers, int32_t home, int32_t source_cap, int32_t top_k, int32_t out_stride,
    int32_t bytes, GM_ADDR table, int32_t slots, GM_ADDR expanded, bool moon,
    int32_t src, int32_t input_stride, bool spread = false) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, bytes);
    const int32_t experts = peers * home, width = home + 1;
    const int32_t in_stride = 3 + experts, nout = 3 + peers * width;
    const auto in_t = scratch.Get<int32_t>();
    const auto prefixes_t = in_t[Aligned(in_stride)];
    const auto copies_t = prefixes_t[Aligned(experts)];
    const auto limits_t = copies_t[Aligned(peers)];
    const auto out_t = limits_t[Aligned(peers)];
    const auto map_t = out_t[Aligned(nout)];
    auto row = output + src * out_stride * sizeof(int32_t);
    LoadAsync(in_t, input + src * input_stride * sizeof(int32_t), in_stride);
    LoadAsync(prefixes_t, row, experts);
    if (!moon) LoadAsync(copies_t, copy_table, peers);
    LoadAsync(limits_t, keep, peers);
    WaitLoad();
    const int32_t columns = experts + peers * slots;
    const auto source_starts = local_map + src * ((columns + 15) / 16 * 16) * sizeof(int32_t);
    const bool fast_path = CanRenderCompact(moon, table, peers, home);
    const auto in = AsRawUb(in_t);
    const auto prefixes = AsRawUb(prefixes_t);
    const auto copies = AsRawUb(copies_t);
    const auto limits = AsRawUb(limits_t);
    const auto out = AsRawUb(out_t);
    const auto map = AsRawUb(map_t);
    const bool repair = limits.GetValue(0) < 0;
    if (fast_path && !repair) {
        RenderCompactRow(row, source_starts, map_t, in, prefixes, copies, limits, peers, home, slots, spread,
                         source_cap, top_k);
        return;
    }
    ReadGeneralCounts(in, out, map, peers, home, source_cap, top_k);
    if (!repair) {
        if (!moon && peers <= kPeerMaskBits) {
            int32_t copies_s[kPeerMaskBits];
            int32_t limits_s[kPeerMaskBits];
            for (int32_t p = 0; p < peers; ++p) {
                copies_s[p] = copies.GetValue(p);
                limits_s[p] = limits.GetValue(p);
            }
            RenderSplitGuests(StackView<int32_t>{copies_s}, StackView<int32_t>{limits_s}, prefixes, map_t, map, out,
                              peers, home, table, src, spread ? source_starts : nullptr);
        } else {
            RenderSplitGuests(copies, limits, prefixes, map_t, map, out, peers, home, table, src,
                              spread ? source_starts : nullptr);
        }
    }
    // The original map stores the starting offset by logical expert.
    if (repair) {
        for (int32_t i = experts - 1; i >= 0; --i) map.SetValue(i + i / home, map.GetValue(i));
        for (int32_t i = 1; i <= peers; ++i) map.SetValue(i * width - 1, 0);
    }
    const auto wide_t = map_t[Aligned(5 * experts) + 8 * peers];
    const auto starts_t = wide_t[Aligned(columns + 3)];
    RenderCapacityRows(out, prefixes, map_t, map, AsRawUb(wide_t), AsRawUb(starts_t), expanded,
                       peers, home, slots, repair, moon);
    BeginStore();
    StoreAsync(row, wide_t, columns + 3);
    StoreAsync(source_starts, starts_t, columns);
    WaitStore();
}
}  // namespace hyper_multicore::moe_route
