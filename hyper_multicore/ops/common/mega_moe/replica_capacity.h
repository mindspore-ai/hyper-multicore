// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "contracts/moe_inline.h"

namespace hyper_multicore::moe_route {

// Both the planner and the final physical wire enforce the live group mean.
// The unpadded reservation is an independent upper bound. The host limits
// the group row count and the percentage to INT32, so their product fits.
HMC_MOE_INLINE int32_t ReplicaReceiveLimit(int64_t rows, int32_t peers, int32_t percent, int32_t reserved) {
    if (percent == 0) return reserved;
    const int64_t divisor = 100LL * peers;
    const auto limit = (rows * percent + divisor - 1) / divisor;
    return limit < reserved ? static_cast<int32_t>(limit) : reserved;
}

// With a = slots * percent / 100, a suffix can lose 63 rows to K64 rounding.
// floor(cap/(slots+1))-63 >= cap/a is sufficient. Only rescue a failed live
// plan, and never exceed the unpadded reservation, even for a tiny input.
HMC_MOE_INLINE int32_t ReplicaRepairLimit(int32_t live, int32_t reserved, int32_t slots, int32_t percent) {
    const int64_t a = static_cast<int64_t>(slots) * percent;
    const int64_t slack = a - 100LL * (slots + 1);
    if (slack <= 0 || !live) return live;
    // Factor out the integral part before multiplying by the slot count.
    const int64_t parts = slots + 1;
    const int64_t floor = 64 * parts + (6400 * parts * parts + slack - 1) / slack;
    if (floor <= live) return live;
    return floor < reserved ? static_cast<int32_t>(floor) : reserved;
}

// The three planes describe [expert, begin, end) for each receiving slot.
// A hot rank sends only original rows. A cold rank never forwards rows.
template <class Tensor>
struct ReplicaCapacityPlan {
    Tensor ids, begin, end;
    int32_t peers, home, slots;

    HMC_MOE_INLINE void Clear() {
        for (int32_t i = 0; i < peers * slots; ++i) {
            ids.SetValue(i, -1);
            begin.SetValue(i, 0);
            end.SetValue(i, 0);
        }
    }

    HMC_MOE_INLINE bool SelectCuts(Tensor totals, Tensor loads, Tensor retained, int32_t cap, int32_t chunk) {
        for (int32_t rank = 0; rank < peers; ++rank) {
            int32_t rows = 0;
            for (int32_t i = rank * home; i < (rank + 1) * home; ++i) {
                const int32_t n = totals.GetValue(i);
                rows += n;
                retained.SetValue(i, n);
            }
            loads.SetValue(rank, rows);
            // Select the largest suffixes first, then whole experts. Count
            // below in expert order so repeated cuts to one peer coalesce.
            while (rows > cap) {
                int32_t largest = rank * home;
                for (int32_t i = largest + 1; i < (rank + 1) * home; ++i) {
                    if (retained.GetValue(i) > retained.GetValue(largest)) largest = i;
                }
                const int32_t n = retained.GetValue(largest);
                const int32_t keep = n <= chunk ? 0 : (static_cast<int64_t>(n) - chunk + 63) / 64 * 64;
                if (keep >= n) return false;
                retained.SetValue(largest, keep);
                rows -= n - keep;
            }
        }
        return true;
    }

    HMC_MOE_INLINE int32_t Append(int32_t peer, int32_t slot, int32_t expert, int32_t cut, int32_t last) {
        const int32_t i = peer * slots + slot;
        // Merge adjacent chunks to avoid a second transfer of the same
        // expert. The next free slot is unchanged after merging.
        if (slot && ids.GetValue(i - 1) == expert) {
            begin.SetValue(i - 1, cut);
            return slot;
        }
        ids.SetValue(i, expert);
        begin.SetValue(i, cut);
        end.SetValue(i, last);
        return slot + 1;
    }

    HMC_MOE_INLINE bool Repair(Tensor totals, Tensor access, Tensor loads, Tensor retained, int32_t cap) {
        const int32_t chunk = cap / (slots + 1);
        if (chunk <= 0 || !SelectCuts(totals, loads, retained, cap, chunk)) return false;
        for (int32_t e = 0; e < peers * home; ++e) {
            int32_t last = totals.GetValue(e);
            const int32_t stop = retained.GetValue(e);
            for (int32_t peer = 0; last > stop && peer < peers; ++peer) {
                int32_t load = loads.GetValue(peer);
                if (!access.GetValue(e / home * peers + peer)) continue;
                int32_t slot = 0;
                while (slot < slots && ids.GetValue(peer * slots + slot) >= 0) ++slot;
                while (last > stop && slot < slots && cap - load >= chunk) {
                    const int32_t cut = last - stop <= chunk ? stop :
                        (static_cast<int64_t>(last) - chunk + 63) / 64 * 64;
                    if (cut >= last) return false;
                    slot = Append(peer, slot, e, cut, last);
                    load += last - cut;
                    last = cut;
                }
                loads.SetValue(peer, load);
            }
            if (last > stop) return false;
        }
        return true;
    }
};
}  // namespace hyper_multicore::moe_route
