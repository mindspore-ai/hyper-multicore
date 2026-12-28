// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "contracts/moe_inline.h"

namespace hyper_multicore::moe_route {
// Each owner and its guests are a disjoint group. Guests have one extra
// slot each and never forward any rows. Their home slots are immutable.
template <typename Tensor>
struct ReplicaCuts {
    Tensor totals, keep;
    Tensor first, next, base, largest;
    int32_t home;

    // For a proposed bound on (row count + longest slot), each guest has
    // an independent upper limit. Give it as many complete groups as fit,
    // leaving at least one group for a second guest. This minimizes every
    // retained prefix simultaneously. Only the first guest may take a tail.
    template <bool write>
    HMC_MOE_INLINE bool Fit(int32_t owner, int32_t cap, int64_t bound) {
        int32_t rows = 0, longest = 0;
        for (int32_t e = owner * home; e < (owner + 1) * home; ++e) {
            int32_t n = totals.GetValue(e);
            for (int32_t g = first.GetValue(e); g >= 0; g = next.GetValue(g)) {
                const int32_t fixed = base.GetValue(g);
                const int64_t left = bound - fixed;
                int64_t space = left - largest.GetValue(g);
                if (space > left / 2) space = left / 2;
                if (space > cap - fixed) space = cap - fixed;
                if (space <= 0) return false;
                const int64_t reserve = next.GetValue(g) < 0 ? 0 : 64;
                const int64_t prefix = n > space ? (n - space + 63) / 64 * 64 : 0;
                const int64_t cut = prefix < reserve ? reserve : prefix;
                if (cut >= n) return false;
                n = static_cast<int32_t>(cut);
                if constexpr (write) keep.SetValue(g, n);
            }
            rows += n;
            if (n > longest) longest = n;
        }
        return rows <= cap && int64_t{rows} + longest <= bound;
    }

    HMC_MOE_INLINE void IndexGuests(Tensor copies, int32_t peers) {
        for (int32_t p = 0; p < peers; ++p) {
            int32_t rows = 0, longest = 0;
            for (int32_t e = p * home; e < (p + 1) * home; ++e) {
                const int32_t n = totals.GetValue(e);
                first.SetValue(e, -1);
                rows += n;
                if (n > longest) longest = n;
            }
            base.SetValue(p, rows);
            largest.SetValue(p, longest);
        }
        // Higher prefix first, independent of peer numbering.
        for (int32_t g = 0; g < peers; ++g) {
            const int32_t e = copies.GetValue(g);
            if (e < 0) continue;
            const int32_t prev = first.GetValue(e);
            if (prev < 0 || keep.GetValue(g) > keep.GetValue(prev)) {
                first.SetValue(e, g);
                next.SetValue(g, prev);
            } else {
                next.SetValue(prev, g);
                next.SetValue(g, -1);
            }
        }
    }

    HMC_MOE_INLINE void Adjust(Tensor copies, int32_t peers) {
        IndexGuests(copies, peers);
        for (int32_t p = 0; p < peers; ++p) {
            int32_t rows = base.GetValue(p), cap = 0;
            int64_t lo = 0;
            for (int32_t e = p * home; e < (p + 1) * home; ++e) {
                int32_t n = totals.GetValue(e);
                for (int32_t g = first.GetValue(e); g >= 0; g = next.GetValue(g)) {
                    const int32_t cut = keep.GetValue(g);
                    const int32_t moved = n - cut;
                    const int32_t load = base.GetValue(g) + moved;
                    if (load > cap) cap = load;
                    const int64_t min_g = int64_t{base.GetValue(g)} + largest.GetValue(g) + 1;
                    if (min_g > lo) lo = min_g;
                    rows -= moved;
                    n = cut;
                }
            }
            if (!cap) continue;
            if (rows > cap) cap = rows;
            // The accepted plan witnesses feasibility at twice its peak.
            int64_t hi = 2LL * cap;
            if (lo > hi) lo = hi;
            while (lo < hi) {
                const int64_t mid = (lo + hi) / 2;
                if (Fit<false>(p, cap, mid)) hi = mid;
                else lo = mid + 1;
            }
            Fit<true>(p, cap, hi);
        }
    }

    // The two bounds are those of the completed, re-centered plan. They
    // account for both the home prefix remaining at each owner and the new
    // longest slot at a receiver. Reuse next as a symmetric sibling map.
    HMC_MOE_INLINE int64_t GuestCost(int32_t receiver, int32_t rows) {
        const int32_t slot = largest.GetValue(receiver);
        return int64_t{base.GetValue(receiver)} + rows + (rows > slot ? rows : slot);
    }

    HMC_MOE_INLINE bool PreservesOrder(int32_t from, int32_t to) {
        const int32_t sibling = next.GetValue(from);
        return sibling < 0 || ((from < sibling) == (to < sibling));
    }

    HMC_MOE_INLINE void MeasureGuests(Tensor copies, Tensor incoming, int32_t peers, int32_t &cap, int64_t &bound) {
        // Call once after Adjust. Each incoming edge owns one slot and
        // never forwards rows. Each home expert has at most two guests.
        for (int32_t p = 0; p < peers; ++p) {
            int32_t rows = 0, longest = 0;
            for (int32_t e = p * home; e < (p + 1) * home; ++e) {
                int32_t n = totals.GetValue(e);
                const int32_t g = first.GetValue(e);
                if (g >= 0) {
                    incoming.SetValue(g, n - keep.GetValue(g));
                    n = keep.GetValue(g);
                    const int32_t other = next.GetValue(g);
                    if (other >= 0) {
                        incoming.SetValue(other, n - keep.GetValue(other));
                        next.SetValue(other, g);
                        n = keep.GetValue(other);
                    }
                }
                rows += n;
                if (n > longest) longest = n;
            }
            base.SetValue(p, rows);
            largest.SetValue(p, longest);
        }
        for (int32_t p = 0; p < peers; ++p) {
            const int32_t guest = copies.GetValue(p) < 0 ? 0 : incoming.GetValue(p);
            const int32_t load = base.GetValue(p) + guest;
            const int64_t cost = GuestCost(p, guest);
            if (load > cap) cap = load;
            if (cost > bound) bound = cost;
        }
    }

    template <class Access>
    HMC_MOE_INLINE bool CanExchange(Tensor nodes, Access access, int32_t peers, int32_t local,
                                    int32_t p, int32_t q, int32_t a, int32_t b) {
        return b >= 0 && local != nodes.GetValue(q) && local != nodes.GetValue(b / home) &&
               access.GetValue((a / home) * peers + q) && access.GetValue((b / home) * peers + p) &&
               PreservesOrder(p, q) && PreservesOrder(q, p);
    }

    template <class Access>
    HMC_MOE_INLINE int32_t ChooseExchange(Tensor copies, Tensor nodes, Access access, Tensor incoming,
                                         int32_t peers, int32_t p, int32_t a, int32_t cap, int64_t bound) {
        const int32_t local = nodes.GetValue(p);
        const int32_t left = incoming.GetValue(p);
        int32_t best = -1, best_diff = 0;
        bool best_pair = false;
        int64_t best_cost = 0;
        for (int32_t q = 0; q < peers; ++q) {
            const int32_t b = copies.GetValue(q);
            if (!CanExchange(nodes, access, peers, local, p, q, a, b)) continue;
            const int32_t right = incoming.GetValue(q);
            if (right > cap - base.GetValue(p) || left > cap - base.GetValue(q)) continue;
            const int64_t x = GuestCost(p, right), y = GuestCost(q, left);
            const int64_t cost = x > y ? x : y;
            if (cost > bound) continue;
            const bool pair = nodes.GetValue(b / home) == nodes.GetValue(q);
            const int32_t diff = left > right ? left - right : right - left;
            if (best < 0 || (pair != best_pair ? pair :
                (cost < best_cost || (cost == best_cost && diff < best_diff)))) {
                best = q;
                best_cost = cost;
                best_pair = pair;
                best_diff = diff;
            }
        }
        return best;
    }

    template <class Access>
    HMC_MOE_INLINE void Exchange(Tensor copies, Tensor nodes, Access access, Tensor incoming, int32_t peers) {
        int32_t cap = 0;
        int64_t bound = 0;
        MeasureGuests(copies, incoming, peers, cap, bound);
        // Each accepted transposition removes one or two same-host links.
        // Other experts retain both the size and order of their K64 pieces.
        for (int32_t p = 0; p < peers; ++p) {
            const int32_t a = copies.GetValue(p);
            const int32_t local = nodes.GetValue(p);
            if (a < 0 || nodes.GetValue(a / home) != local) continue;
            const int32_t best = ChooseExchange(copies, nodes, access, incoming, peers, p, a, cap, bound);
            if (best < 0) continue;
            const int32_t left = incoming.GetValue(p);
            const int32_t cut = keep.GetValue(p);
            const int32_t l = next.GetValue(p), r = next.GetValue(best);
            if (l >= 0) next.SetValue(l, best);
            if (r >= 0) next.SetValue(r, p);
            next.SetValue(p, r);
            next.SetValue(best, l);
            copies.SetValue(p, copies.GetValue(best));
            copies.SetValue(best, a);
            keep.SetValue(p, keep.GetValue(best));
            keep.SetValue(best, cut);
            incoming.SetValue(p, incoming.GetValue(best));
            incoming.SetValue(best, left);
        }
    }
};
}  // namespace hyper_multicore::moe_route
