// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "contracts/moe_inline.h"

namespace hyper_multicore::moe_route {

HMC_MOE_INLINE int64_t ReplicaChunkSlack(int32_t slots, int32_t percent) {
    return static_cast<int64_t>(slots) * percent - 100LL * (slots + 1);
}

// Each of the (slots + 1) equal pieces can lose 63 rows to K64 rounding.
// Only a failed live plan may use more rows, always within the unpadded reservation.
HMC_MOE_INLINE int32_t ReplicaRepairLimit(int32_t live, int32_t reserved, int32_t slots, int32_t percent) {
    if (!live || live >= reserved || !slots || !percent) return live;
    const int64_t slack = ReplicaChunkSlack(slots, percent);
    const int64_t parts = slots + 1;
    if (slack <= 0) {
        // A tight slot budget has no load-independent K64 threshold.
        // The live group mean is at most live * 100 / percent. Size
        // one piece for its share of that mean plus the rounding loss.
        const int64_t scale = static_cast<int64_t>(slots) * percent;
        const int64_t need = ((100LL * live + scale - 1) / scale + 63) * parts;
        return need < reserved ? static_cast<int32_t>(need) : reserved;
    }
    // Solve floor(cap / parts) - 63 >= cap * 100 / (slots * percent).
    const int64_t floor = 64 * parts + (6400 * parts * parts + slack - 1) / slack;
    if (floor <= live) return live;
    return floor < reserved ? static_cast<int32_t>(floor) : reserved;
}

enum class ReplicaPacking { Chunk, Fill, Excess };

// The three planes describe [expert, begin, end) for each receiving slot.
// A hot rank sends only original rows. A cold rank never forwards rows.
template <class Tensor>
struct ReplicaCapacityPlan {
    Tensor ids, begin, end;
    int32_t peers = 0, home = 0, slots = 0;
    int32_t fixed_tail = 0;

    HMC_MOE_INLINE void Clear() {
        for (int32_t i = 0; i < peers * slots; ++i) {
            ids.SetValue(i, -1);
            begin.SetValue(i, 0);
            end.SetValue(i, 0);
        }
    }

    HMC_MOE_INLINE bool SelectCuts(Tensor totals, Tensor loads, Tensor retained, int32_t cap, int32_t chunk,
                                   bool excess) {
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
                for (int32_t i = largest + 1; i < (rank + 1) * home - fixed_tail; ++i) {
                    if (retained.GetValue(i) > retained.GetValue(largest)) largest = i;
                }
                const int32_t n = retained.GetValue(largest);
                // Filling a guest may exhaust the remaining slots if each donor
                // exports a whole chunk. In that case keep the largest legal prefix.
                const int32_t keep = excess ? (rows - n >= cap ? 0 : (cap - (rows - n)) / 64 * 64) :
                    (n <= chunk ? 0 : (static_cast<int64_t>(n) - chunk + 63) / 64 * 64);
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
        if (slot && ids.GetValue(i - 1) == expert && begin.GetValue(i - 1) == last) {
            begin.SetValue(i - 1, cut);
            return slot;
        }
        ids.SetValue(i, expert);
        begin.SetValue(i, cut);
        end.SetValue(i, last);
        return slot + 1;
    }

    // Return the start of the suffix assigned to this peer. The unassigned
    // prefix remains available to later peers.
    HMC_MOE_INLINE int32_t AssignSuffix(int32_t peer, int32_t expert, int32_t last, int32_t stop,
                                       int32_t room, int32_t width) {
        int32_t slot = 0;
        while (slot < slots && ids.GetValue(peer * slots + slot) >= 0) ++slot;
        while (last > stop && slot < slots && room >= width) {
            const int32_t cut = last - stop <= width ? stop :
                (static_cast<int64_t>(last) - width + 63) / 64 * 64;
            if (cut >= last) break;
            slot = Append(peer, slot, expert, cut, last);
            room -= last - cut;
            last = cut;
        }
        return last;
    }

    HMC_MOE_INLINE bool Repair(Tensor totals, Tensor access, Tensor loads, Tensor retained, int32_t cap,
                              ReplicaPacking mode = ReplicaPacking::Chunk) {
        Clear();
        const bool pack = mode != ReplicaPacking::Chunk;
        // A chunk smaller than one K64 group cannot split an aligned expert.
        // At very small caps only whole experts can move.
        int32_t chunk = cap / (slots + 1);
        if (pack && chunk < 64) chunk = cap < 64 ? cap : 64;
        if (chunk <= 0 || !SelectCuts(totals, loads, retained, cap, chunk, mode == ReplicaPacking::Excess)) {
            return false;
        }
        for (int32_t e = 0; e < peers * home; ++e) {
            int32_t last = totals.GetValue(e);
            const int32_t stop = retained.GetValue(e);
            for (int32_t peer = 0; last > stop && peer < peers; ++peer) {
                const int32_t load = loads.GetValue(peer);
                if (load >= cap || !access.GetValue(e / home * peers + peer)) continue;
                // For a packed repair combine adjacent chunks before allocating
                // a slot, even when this is the guest's only available slot.
                const int32_t room = cap - load;
                const int32_t cut = AssignSuffix(peer, e, last, stop, room, pack ? room : chunk);
                loads.SetValue(peer, load + (last - cut));
                last = cut;
            }
            if (last > stop) return false;
        }
        return true;
    }

    HMC_MOE_INLINE bool Pack(Tensor totals, Tensor access, Tensor loads, Tensor retained, int32_t cap) {
        return Repair(totals, access, loads, retained, cap, ReplicaPacking::Fill) ||
               Repair(totals, access, loads, retained, cap, ReplicaPacking::Excess);
    }

    HMC_MOE_INLINE bool Fit(Tensor totals, Tensor access, Tensor loads, Tensor retained, int32_t live,
                            int32_t reserved, int32_t percent) {
        if (Repair(totals, access, loads, retained, live)) return true;
        // Keep the original equal-piece plans and their reduction order. A
        // tight budget used to stop after the live attempt, so first try to
        // pack within it before using any spare rows from the reservation.
        const int32_t bound = ReplicaRepairLimit(live, reserved, slots, percent);
        const bool slack = ReplicaChunkSlack(slots, percent) > 0;
        if (slack && bound > live && Repair(totals, access, loads, retained, bound)) return true;
        if (Pack(totals, access, loads, retained, live)) return true;
        if (bound <= live) return false;
        return (!slack && Repair(totals, access, loads, retained, bound)) ||
               Pack(totals, access, loads, retained, bound);
    }
};
}  // namespace hyper_multicore::moe_route
