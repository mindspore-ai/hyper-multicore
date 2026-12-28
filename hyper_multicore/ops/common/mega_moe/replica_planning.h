// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "route_metadata.h"
#include "replica_validation.h"
#include "guest_bands.h"
#include "replica_selection.h"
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

template <bool Indexed = false>
__aicore__ inline void DecideReplicaPlan(
    GM_ADDR node_ids, GM_ADDR mte_edges, GM_ADDR copy_table, GM_ADDR local_map,
    GM_ADDR reduced, int32_t peers, int32_t home, int32_t cap, int32_t source_cap, int32_t top_k,
    int32_t receive_percent, int32_t bytes, int32_t policy, int32_t slots, GM_ADDR expanded) {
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
    // Every source is checked by the rendering pass. Until then, bound
    // the sum so even a malformed wire cannot overflow an owner load.
    Load(totals, reduced, experts);
    int64_t sum = 0;
    for (int32_t e = 0; e < experts; ++e) sum += totals.GetValue(e);
    if (sum > static_cast<int64_t>(peers) * source_cap * top_k) AscendC::Trap();
    const int32_t count = peers * slots, pitch = Aligned(count);
    const auto ids = copies[peer_stride];
    hyper_multicore::moe_route::ReplicaCapacityPlan<LocalTensor<int32_t>> plan{
        ids, ids[pitch], ids[2 * pitch], peers, home, slots};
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
    const auto limit = SelectHotReplicas(plan, totals, nodes, access, copies, loads, remap, logical,
        cap, receive_percent, policy == kSpreadBands || policy == kOrderedBands, multi);
    if (limit < 0) AscendC::Trap();
    if (!multi) {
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
        const int32_t base = prefixes.GetValue(e) - rows;
        const int32_t lo = ClampReplicaCut(lower.GetValue(e) - base, rows);
        const int32_t hi = ClampReplicaCut(upper.GetValue(e) - base, rows);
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
        const int32_t prefix = prefixes.GetValue(e);
        const int32_t lo = ClampReplicaCut(lower.GetValue(i) - (prefix - size), size);
        const int32_t n = ReplicaRows(lower.GetValue(i), upper.GetValue(i), prefix, size);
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
