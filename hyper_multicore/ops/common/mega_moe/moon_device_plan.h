// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "moon_ep_plan.h"

namespace hyper_multicore::moe_route {
// Independent placement for external weight owners. A cut is always in
// global source order: home first, then guests by destination rank.
template <class Tensor>
struct MoonDevicePlan {
    MoonEPPlan<Tensor> match;
    Tensor nodes, access, used;
    int32_t limit;

    // A rank must process all rows and drain its longest expert. Reuse
    // the same load + longest-slot estimate as ReplicaCuts::Fit.
    HMC_MOE_INLINE int32_t Longest(int32_t rank, int32_t skip) const {
        const auto &plan = match.output;
        int32_t longest = 0;
        for (int32_t j = 0; j < plan.home; ++j) {
            const int32_t e = rank * plan.home + j;
            const int32_t n = match.retained.GetValue(e);
            if (e != skip && n > longest) longest = n;
        }
        for (int32_t j = 0; j < used.GetValue(rank); ++j) {
            const int32_t i = rank * plan.slots + j;
            const int32_t n = plan.end.GetValue(i) - plan.begin.GetValue(i);
            if (n > longest) longest = n;
        }
        return longest;
    }

    // Find the crossing of the decreasing owner and increasing receiver
    // costs. With x rows moved the four lines are A+N-2x, A+S-x,
    // B+D+x and B+G+2x. Clamp to available space before K64 rounding.
    HMC_MOE_INLINE int32_t Transfer(int32_t e, int32_t dst, int32_t guest, int32_t cap) const {
        const int32_t src = e / match.output.home;
        const int32_t n = match.retained.GetValue(e);
        const int64_t gap = int64_t(match.balance.GetValue(src)) - match.balance.GetValue(dst);
        const int32_t other = Longest(src, e), cold = Longest(dst, -1);
        const int64_t a = (gap + n - cold) / 3, b = (gap + n - guest) / 4;
        const int64_t c = (gap + other - cold) / 2, d = (gap + other - guest) / 3;
        const int64_t first = a < b ? a : b, second = c < d ? c : d;
        const int64_t target = first > second ? first : second;
        const int32_t free = cap - match.balance.GetValue(dst);
        if (target <= 0 || free <= 0) return 0;
        const int32_t keep = target >= n ? 0 : static_cast<int32_t>((n - target + 32) / 64 * 64);
        const int32_t cut = n - keep <= free ? keep : static_cast<int32_t>((int64_t(n) - free + 63) / 64 * 64);
        return cut < n ? n - cut : 0;
    }

    // Extend the first interval on existing edges. Then pair unused ranks
    // only within the current directional inter-server peak. Every new
    // endpoint participates once, so it cannot create a fan-out bottleneck.
    HMC_MOE_INLINE void Rebalance(int32_t peak) {
        auto &plan = match.output;
        const int32_t p = plan.peers, h = plan.home;
        auto loads = match.balance, longest = match.cursor;
        const int32_t cap = loads.GetValue(match.Largest(loads, 0, p));
        for (int32_t r = 0; r < p; ++r) longest.SetValue(r, 0);
        for (int32_t i = 0; i < p * plan.slots; ++i) {
            const int32_t e = plan.ids.GetValue(i);
            if (e < 0) continue;
            const int32_t src = e / h, dst = i / plan.slots;
            longest.SetValue(src, -1);
            longest.SetValue(dst, -1);
            const int32_t start = plan.begin.GetValue(i);
            if (start != match.retained.GetValue(e)) continue;
            const int32_t move = Transfer(e, dst, plan.end.GetValue(i) - start, cap);
            plan.begin.SetValue(i, start - move);
            match.retained.SetValue(e, start - move);
            loads.SetValue(src, loads.GetValue(src) - move);
            loads.SetValue(dst, loads.GetValue(dst) + move);
        }
        RefineUnused(cap, peak);
    }

    // The first pass retired both endpoints of each mandatory transfer.
    // Cache the largest slot on each remaining rank in the dead cursor
    // plane. Once the bottleneck is a retired rank, another copy cannot
    // reduce this bound.
    HMC_MOE_INLINE void RefineUnused(int32_t cap, int32_t peak) {
        auto &plan = match.output;
        const int32_t p = plan.peers, h = plan.home;
        auto loads = match.balance, longest = match.cursor;
        int64_t floor = 0;
        for (int32_t r = 0; r < p; ++r) {
            const int32_t n = Longest(r, -1);
            if (longest.GetValue(r) >= 0) longest.SetValue(r, n);
            else if (int64_t(loads.GetValue(r)) + n > floor) floor = int64_t(loads.GetValue(r)) + n;
        }
        for (int32_t step = 0; step < p / 2; ++step) {
            int32_t src = -1, dst = -1;
            int64_t high = 0, low = INT64_MAX;
            for (int32_t r = 0; r < p; ++r) {
                if (longest.GetValue(r) < 0) continue;
                const int64_t cost = int64_t(loads.GetValue(r)) + longest.GetValue(r);
                if (cost > high) {
                    src = r;
                    high = cost;
                }
            }
            if (src < 0 || high <= floor) break;
            longest.SetValue(src, -1);
            const int32_t from = nodes.GetValue(src);
            for (int32_t r = 0; r < p; ++r) {
                if (longest.GetValue(r) < 0 || !access.GetValue(src * p + r)) continue;
                const int32_t to = nodes.GetValue(r);
                if (from != to && (match.donor.GetValue(from) >= peak || match.quota.GetValue(to) >= peak)) continue;
                const int64_t cost = int64_t(loads.GetValue(r)) + longest.GetValue(r);
                if (cost < low) {
                    dst = r;
                    low = cost;
                }
            }
            if (dst < 0) break;
            const int32_t e = match.Largest(match.retained, src * h, h);
            const int32_t n = match.retained.GetValue(e), move = Transfer(e, dst, 0, cap);
            // Avoid paying for tiny improvements or a new receiver tail.
            if (move < 64 || low + move >= high || int64_t(loads.GetValue(dst)) + 2LL * move >= high) break;
            plan.Append(dst, 0, e, n - move, n);
            match.retained.SetValue(e, n - move);
            used.SetValue(dst, 1);
            const int64_t left = int64_t(loads.GetValue(src)) - move + Longest(src, -1);
            const int64_t right = int64_t(loads.GetValue(dst)) + move + Longest(dst, -1);
            if (left > floor) floor = left;
            if (right > floor) floor = right;
            longest.SetValue(dst, -1);
            const int32_t to = nodes.GetValue(dst);
            if (from != to) {
                match.donor.SetValue(from, match.donor.GetValue(from) + 1);
                match.quota.SetValue(to, match.quota.GetValue(to) + 1);
            }
        }
    }

    // Prefer a transfer that removes the overload. Compare the projected
    // directional server peaks before the number of cross-server transfers.
    HMC_MOE_INLINE bool Shed() {
        auto &plan = match.output;
        const int32_t p = plan.peers, h = plan.home;
        auto loads = match.balance, sent = match.donor, received = match.quota;
        plan.Clear();
        for (int32_t r = 0; r < p; ++r) {
            int32_t load = 0;
            for (int32_t e = r * h; e < (r + 1) * h; ++e) {
                const int32_t n = match.totals.GetValue(e);
                match.retained.SetValue(e, n);
                load += n;
            }
            loads.SetValue(r, load);
            used.SetValue(r, 0);
            sent.SetValue(r, 0);
            received.SetValue(r, 0);
        }
        int32_t peak = 0;
        for (int32_t step = 0; step <= p * plan.slots; ++step) {
            const int32_t src = match.Largest(loads, 0, p);
            const int32_t excess = loads.GetValue(src) - limit;
            if (excess <= 0) {
                Rebalance(peak);
                return true;
            }
            const int32_t e = match.Largest(match.retained, src * h, h);
            const int32_t n = match.retained.GetValue(e);
            const int32_t from = nodes.GetValue(src);
            int32_t dst = -1, best = 0, best_peak = 0, best_remote = 0;
            for (int32_t r = 0; r < p; ++r) {
                const int32_t free = limit - loads.GetValue(r);
                if (free <= 0 || used.GetValue(r) >= plan.slots || !access.GetValue(src * p + r)) continue;
                // A second suffix of the same expert must precede the first
                // one in destination order. Never duplicate a guest on a rank.
                if (n < match.totals.GetValue(e) && r >= match.cursor.GetValue(e)) continue;
                const int32_t keep = n <= excess ? 0 : (n - excess) / 64 * 64;
                const int32_t cut = n - keep <= free ? keep : static_cast<int32_t>((int64_t(n) - free + 63) / 64 * 64);
                if (cut >= n) continue;
                const int32_t move = n - cut, to = nodes.GetValue(r), remote = from != to;
                int32_t next = peak;
                if (remote && sent.GetValue(from) >= next) next = sent.GetValue(from) + 1;
                if (remote && received.GetValue(to) >= next) next = received.GetValue(to) + 1;
                const bool full = move >= excess, was_full = best >= excess;
                const bool colder = dst < 0 || loads.GetValue(r) < loads.GetValue(dst);
                if (dst < 0 || (full && !was_full) || (full == was_full &&
                    (next < best_peak || (next == best_peak && (remote < best_remote ||
                     (remote == best_remote && (move > best || (move == best && colder)))))))) {
                    dst = r;
                    best = move;
                    best_peak = next;
                    best_remote = remote;
                }
            }
            if (dst < 0) return false;
            const int32_t to = nodes.GetValue(dst), slot = used.GetValue(dst);
            plan.Append(dst, slot, e, n - best, n);
            used.SetValue(dst, slot + 1);
            match.cursor.SetValue(e, dst);
            match.retained.SetValue(e, n - best);
            loads.SetValue(src, loads.GetValue(src) - best);
            loads.SetValue(dst, loads.GetValue(dst) + best);
            sent.SetValue(from, sent.GetValue(from) + best_remote);
            received.SetValue(to, received.GetValue(to) + best_remote);
            peak = best_peak;
        }
        return false;
    }

    // A donor may become a receiver. Rebuild the intervals in home-first
    // order, unlike the integrated Top8 policy's destination-first order.
    HMC_MOE_INLINE bool Balance(int32_t rows) {
        auto &plan = match.output;
        const int32_t p = plan.peers, h = plan.home;
        // The temporary [peers, home] quotas may be wider than the slot
        // budget. Reuse the cursor plane until actual intervals are emitted.
        const auto ids = plan.ids;
        plan.ids = match.cursor;
        match.Match(rows, 0);
        match.Assign();
        plan.ids = ids;
        plan.Clear();
        for (int32_t r = 0; r < p; ++r) {
            int32_t load = 0;
            for (int32_t j = 0; j < h; ++j) {
                const int32_t e = r * h + j, n = match.retained.GetValue(e);
                load += n == match.totals.GetValue(e) ? n : n / 64 * 64;
            }
            match.balance.SetValue(r, load);
        }
        for (int32_t r = 0; r < p; ++r) {
            const int32_t owner = match.donor.GetValue(r);
            int32_t load = match.balance.GetValue(r), used_slots = 0;
            for (int32_t j = 0; j < h; ++j) {
                const int32_t pos = r * h + j, n = match.cursor.GetValue(pos);
                if (!n) continue;
                const int32_t e = owner * h + j, start = match.retained.GetValue(e), stop = start + n;
                match.retained.SetValue(e, stop);
                const int32_t lo = start / 64 * 64;
                const int32_t hi = stop == match.totals.GetValue(e) ? stop : stop / 64 * 64;
                if (lo == hi) continue;
                if (!access.GetValue(owner * p + r) || hi - lo > limit - load) return false;
                if (used_slots >= plan.slots) return false;
                plan.Append(r, used_slots++, e, lo, hi);
                load += hi - lo;
            }
            if (load > limit) return false;
        }
        return true;
    }

    HMC_MOE_INLINE bool Build(int32_t rows) {
        // Node labels need not be dense. Replace each label by its first
        // rank, in reverse order to keep every earlier label intact.
        for (int32_t r = match.output.peers - 1; r >= 0; --r) {
            int32_t first = 0;
            while (first < r && nodes.GetValue(first) != nodes.GetValue(r)) ++first;
            nodes.SetValue(r, first);
        }
        if (Shed() || Balance(rows)) return true;
        // A failed search is not a proof of infeasibility. Return an empty
        // guest table and an explicit marker, never a partial placement.
        match.output.Clear();
        match.output.ids.SetValue(0, -2);
        return false;
    }
};
}  // namespace hyper_multicore::moe_route
