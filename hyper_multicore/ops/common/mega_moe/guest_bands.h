// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "contracts/mx_row_wave.h"

namespace hyper_multicore::moe_route {
// Preserve source order and split at most one sender per home. For each
// nonempty half the first/last sender contributes the missing zero-length
// credits, so every nonempty send must finish before the counter reaches P.
// Only the local task posts the credits of an entirely empty half.
template <typename Tensor>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline void HomePrefixRow(Tensor counts, Tensor parts, int32_t peers, int32_t pitch,
                          int32_t slot, int32_t rank, int32_t peer, int32_t rows) {
    const int32_t cut = static_cast<int32_t>(MulticoreMx::MxRowWaveCut(rows));
    int32_t cursor = 0, left = 0, right = 0, start = 0;
    for (int32_t s = 0; s < peers; ++s) {
        const int32_t n = counts.GetValue(s * pitch + slot);
        if (s == rank) start = cursor;
        left += n && cursor < cut;
        cursor += n;
        right += n && cursor > cut;
    }
    const int32_t size = counts.GetValue(rank * pitch + slot);
    const int32_t first = start >= cut ? 0 : (start + size <= cut ? size : cut - start);
    const int32_t a = first ? 1 + (start == 0 ? peers - left : 0) : (!cut && rank == peer ? peers : 0);
    const int32_t b = size > first ? 1 + (start + size == rows ? peers - right : 0) :
                                     (cut == rows && rank == peer ? peers : 0);
    parts.SetValue(2 * slot, first);
    parts.SetValue(2 * slot + 1, a | (b << 16));
}

// A contested domain is neutral. Only prefer a source when the assignment
// can eliminate a transfer to another node without changing a K64 boundary.
struct SourceDomains {
    int32_t left;
    int32_t right;
    int32_t other;

#ifdef __NPU_ARCH__
    __aicore__
#endif
    inline int32_t Priority(int32_t node) const {
        const bool a = node == left;
        const bool b = node == right || node == other;
        return a == b ? 1 : (a ? 0 : 2);
    }
};

// Divide the complete K64 groups between waves without changing their order within a source.
template <bool Local, typename Tensor>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline void AssignK64Waves(Tensor counts, Tensor bands, int32_t peers, int32_t pitch, int32_t slot,
                           int32_t start, int32_t cut, int32_t cursor, bool mix, int32_t base, const int32_t *space) {
    constexpr int groups = Local ? 3 : 1;
    // Allocate movable groups by priority, proportionally within each class.
    // The original single-class rounding is unchanged on a uniform topology.
    int32_t left = (cut - base) / 64;
    int32_t target[groups], assigned[groups] = {}, seen[groups] = {};
    for (int i = 0; i < groups; ++i) {
        target[i] = left < space[i] ? left : space[i];
        left -= target[i];
    }
    int32_t a = start, b = start + cut;
    for (int32_t s = 0; s < peers; ++s) {
        const int32_t n = counts.GetValue(s * pitch + slot);
        const int32_t i = 8 * s;
        int32_t first = cut <= cursor ? 0 : (cut - cursor < n ? cut - cursor : n);
        const bool reverse = mix && bands.GetValue(i + 2);
        if (mix) {
            const int32_t k = Local ? bands.GetValue(i + 3) : 0;
            const int32_t width = space[k] ? space[k] : 1;
            seen[k] += bands.GetValue(i + 1);
            const int64_t product = static_cast<int64_t>(seen[k]) * target[k];
            const int32_t upto = static_cast<int32_t>((product + width / 2) / width);
            first = bands.GetValue(i) + (upto - assigned[k]) * 64;
            assigned[k] = upto;
        }
        bands.SetValue(i, reverse ? n - first : 0);
        bands.SetValue(i + 1, reverse ? 0 : first);
        bands.SetValue(i + 2, a);
        bands.SetValue(i + 3, b);
        bands.SetValue(i + 4, first);
        bands.SetValue(i + 5, n - first);
        bands.SetValue(i + 6, 0);
        bands.SetValue(i + 7, 0);
        cursor += n;
        a += first;
        b += n - first;
    }
}

// One 32-byte record per source. The two logical offsets are relative to
// the sender's original interval. Physical offsets are absolute row indices.
// Split each interval at most once. Two sources sharing a K64 group must
// send that entire group in the same wave, in the original order.
template <bool Local, typename Tensor>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline void SplitK64Intervals(Tensor counts, Tensor bands, int32_t peers, int32_t pitch,
                              int32_t slot, int32_t start, int32_t rows, int32_t cut, bool spread,
                              Tensor nodes, SourceDomains domains) {
    int32_t cursor = rows, base = 0, slack = 0;
    constexpr int groups = Local ? 3 : 1;
    int32_t space[groups] = {};
    bool early = false;
    // Keep the final partial group at the end. Each eligible interval
    // changes wave once, so only complete groups may move between waves.
    for (int32_t s = peers - 1; s >= 0; --s) {
        const int32_t n = counts.GetValue(s * pitch + slot);
        const int32_t hi = cursor;
        cursor -= n;
        const int64_t left = (static_cast<int64_t>(cursor) + 63) / 64 * 64;
        const int32_t right = hi / 64 * 64;
        const bool toggle = n > 0 && left <= right;
        const int32_t fixed = toggle ? (early ? hi - right : static_cast<int32_t>(left) - cursor) : (early ? n : 0);
        const int32_t movable = toggle ? right - static_cast<int32_t>(left) : 0;
        bands.SetValue(8 * s, fixed);
        bands.SetValue(8 * s + 1, movable / 64);
        bands.SetValue(8 * s + 2, static_cast<int32_t>(toggle && early));
        int32_t priority = 0;
        if constexpr (Local) {
            priority = domains.Priority(nodes.GetValue(s));
            bands.SetValue(8 * s + 3, priority);
        }
        space[priority] += movable / 64;
        base += fixed;
        slack += movable;
        if (toggle) early = !early;
    }
    const bool mix = spread && base <= cut && cut <= base + slack;
    AssignK64Waves<Local>(counts, bands, peers, pitch, slot, start, cut, cursor, mix, base, space);
}

template <typename Tensor>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline void GuestBandRows(Tensor counts, Tensor bands, int32_t peers, int32_t pitch,
                          int32_t slot, int32_t start, int32_t rows, bool spread = true) {
    SplitK64Intervals<false>(counts, bands, peers, pitch, slot, start, rows,
                           static_cast<int32_t>(MulticoreMx::MxRowWaveCut(rows)), spread && int64_t{rows} >= int64_t{peers} * 2 * 64, counts, {});
}

// Recursively partition the source intervals. Keep the original owner and
// guest totals. Each source sends at most one contiguous run to each slot.
// The output is private to the logical-offset path (one record per source).
template <bool Local, typename Tensor>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline void SpreadReplicaRows(Tensor counts, Tensor parts, Tensor guests, int32_t peers,
                              int32_t rows, int32_t lower, int32_t upper, Tensor nodes, SourceDomains domains) {
    SplitK64Intervals<Local>(counts, parts, peers, 8, 0, 0, rows, lower, true, nodes, domains);
    if (upper < rows) {
        SplitK64Intervals<Local>(parts, guests, peers, 8, 5, 0, rows - lower, upper - lower, true,
                                 nodes, {domains.right, domains.other, domains.other});
    }
    for (int32_t s = 0; s < peers; ++s) {
        const int32_t i = 8 * s;
        const int32_t owner_last = parts.GetValue(i) > 0;
        const int32_t swap_guests = upper < rows && guests.GetValue(i) > 0;
        parts.SetValue(i, parts.GetValue(i + 4));
        parts.SetValue(i + 1, upper < rows ? guests.GetValue(i + 4) : parts.GetValue(i + 5));
        parts.SetValue(i + 2, owner_last);
        parts.SetValue(i + 3, swap_guests);
    }
}
}  // namespace hyper_multicore::moe_route
