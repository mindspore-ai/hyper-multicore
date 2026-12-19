// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "replica_capacity.h"

namespace hyper_multicore::moe_route {
// MoonEP uses one donor per destination. Keep only that donor's H counts
// instead of a [P, E] matrix. All storage is supplied by the route kernel.
template <class Tensor>
struct MoonEPPlan {
    Tensor totals, retained, cursor, balance, donor, quota;
    ReplicaCapacityPlan<Tensor> output;

    HMC_MOE_INLINE int32_t Largest(Tensor values, int32_t first, int32_t count) const {
        int32_t best = first;
        for (int32_t i = first + 1; i < first + count; ++i)
            if (values.GetValue(i) > values.GetValue(best)) best = i;
        return best;
    }

    HMC_MOE_INLINE void Match(int32_t rows, int32_t tolerance) {
        const int32_t peers = output.peers, home = output.home;
        for (int32_t r = 0; r < peers; ++r) {
            int32_t delta = -(rows / peers) - (r < rows % peers);
            for (int32_t e = r * home; e < (r + 1) * home; ++e) {
                const int32_t n = totals.GetValue(e);
                delta += n;
                retained.SetValue(e, n);
                cursor.SetValue(e, 0);
                output.ids.SetValue(e, 0);
            }
            balance.SetValue(r, delta);
            donor.SetValue(r, -1);
            quota.SetValue(r, 0);
        }
        // Fill the entire deficit, even if the donor becomes a receiver.
        // Every pass retires at least one rank. Ties prefer the lower rank.
        for (int32_t step = 0; step < peers; ++step) {
            const int32_t owner = Largest(balance, 0, peers);
            int32_t dst = 0;
            for (int32_t r = 1; r < peers; ++r)
                if (balance.GetValue(r) < balance.GetValue(dst)) dst = r;
            const int32_t need = -balance.GetValue(dst), extra = balance.GetValue(owner);
            if (extra <= tolerance && need <= tolerance) break;
            donor.SetValue(dst, owner);
            quota.SetValue(dst, need);
            balance.SetValue(owner, extra - need);
            balance.SetValue(dst, 0);
        }
    }

    HMC_MOE_INLINE void Assign() {
        const int32_t peers = output.peers, home = output.home;
        // Different donors consume disjoint retained counts. Taking the
        // largest quota globally preserves the order within every donor.
        for (;;) {
            const int32_t dst = Largest(quota, 0, peers);
            const int32_t need = quota.GetValue(dst);
            if (need == 0) return;
            const int32_t e = Largest(retained, donor.GetValue(dst) * home, home);
            const int32_t left = retained.GetValue(e);
            const int32_t n = left < need ? left : need;
            const int32_t pos = dst * home + e % home;
            output.ids.SetValue(pos, output.ids.GetValue(pos) + n);
            retained.SetValue(e, left - n);
            quota.SetValue(dst, need - n);
        }
    }

    // Slots are ordered by descending borrowed rows, then descending ID.
    HMC_MOE_INLINE void Insert(int32_t first, int32_t pos, int32_t e, int32_t lo, int32_t hi) {
        while (pos > first) {
            const int32_t prev = pos - 1;
            const int32_t n = output.end.GetValue(prev) - output.begin.GetValue(prev);
            if (n > hi - lo || (n == hi - lo && output.ids.GetValue(prev) > e)) break;
            output.ids.SetValue(pos, output.ids.GetValue(prev));
            output.begin.SetValue(pos, output.begin.GetValue(prev));
            output.end.SetValue(pos, output.end.GetValue(prev));
            --pos;
        }
        output.ids.SetValue(pos, e);
        output.begin.SetValue(pos, lo);
        output.end.SetValue(pos, hi);
    }

    HMC_MOE_INLINE bool Build(int32_t rows, Tensor access) {
        const int32_t home = output.home, peers = output.peers;
        const int32_t slack = rows / peers >= 3 * home * 64 ? home * 64 : 0;
        Match(rows, slack);
        Assign();
        // An expert's occurrences are consumed by destination rank, including
        // its owner. Only interior boundaries round down to column blocks.
        for (int32_t dst = 0; dst < peers; ++dst) {
            const int32_t first = dst * home, owner = donor.GetValue(dst);
            int32_t used = 0;
            for (int32_t j = 0; j < home; ++j) {
                const int32_t pos = first + j, n = output.ids.GetValue(pos);
                output.ids.SetValue(pos, -1);
                output.begin.SetValue(pos, 0);
                output.end.SetValue(pos, 0);
                cursor.SetValue(pos, cursor.GetValue(pos) + retained.GetValue(pos));
                if (!n) continue;
                const int32_t e = owner * home + j;
                const int32_t start = cursor.GetValue(e), stop = start + n;
                cursor.SetValue(e, stop);
                const int32_t lo = slack ? start / 64 * 64 : start;
                const int32_t hi = slack && stop < totals.GetValue(e) ? stop / 64 * 64 : stop;
                if (lo == hi) continue;
                if (!access.GetValue(owner * peers + dst)) return false;
                Insert(first, first + used++, e, lo, hi);
            }
        }
        return true;
    }
};
}  // namespace hyper_multicore::moe_route
