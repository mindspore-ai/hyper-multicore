// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "replica_capacity.h"

namespace hyper_multicore::moe_route {
// A BF16 owner may split several suffixes across the same set of cold
// ranks. Keep ownership disjoint so even BF16 leaves can reuse the inbox
// as FP32 accumulation scratch. A failed attempt changes only scratch.
template <class Tensor>
struct ReplicaBalance {
    Tensor retained, loads, used;
    ReplicaCapacityPlan<Tensor> plan{};

    HMC_MOE_INLINE int32_t Coldest(int32_t owner, Tensor access, int32_t target) const {
        int32_t guest = -1;
        for (int32_t g = 0; g < plan.peers; ++g) {
            if (loads.GetValue(g) < target && used.GetValue(g) < plan.slots &&
                access.GetValue(owner * plan.peers + g)) {
                guest = g;
                target = loads.GetValue(g);
            }
        }
        return guest;
    }

    HMC_MOE_INLINE bool Move(int32_t owner, int32_t guest, int32_t target) {
        int32_t expert = owner * plan.home;
        for (int32_t e = expert + 1; e < (owner + 1) * plan.home - plan.fixed_tail; ++e) {
            if (retained.GetValue(e) > retained.GetValue(expert)) expert = e;
        }
        const int32_t rows = retained.GetValue(expert);
        const int32_t spare = target - loads.GetValue(guest);
        const int32_t excess = loads.GetValue(owner) - target;
        // Keep a K64 prefix. Round the transfer up to cover the excess
        // unless that would overfill the guest.
        const int64_t minimum = rows <= spare ? 0 : ((int64_t{rows} - spare + 63) / 64) * 64;
        const int32_t desired = rows <= excess ? 0 : (rows - excess) / 64 * 64;
        if (minimum >= rows) return false;
        const int32_t cut = minimum > desired ? static_cast<int32_t>(minimum) : desired;
        used.SetValue(guest, plan.Append(guest, used.GetValue(guest), expert, cut, rows));
        retained.SetValue(expert, cut);
        loads.SetValue(owner, loads.GetValue(owner) - (rows - cut));
        loads.SetValue(guest, loads.GetValue(guest) + (rows - cut));
        return true;
    }

    HMC_MOE_INLINE bool Build(Tensor totals, Tensor access, int32_t target) {
        plan.Clear();
        for (int32_t p = 0; p < plan.peers; ++p) {
            int32_t rows = 0;
            for (int32_t e = p * plan.home; e < (p + 1) * plan.home; ++e) {
                const int32_t n = totals.GetValue(e);
                retained.SetValue(e, n);
                rows += n;
            }
            loads.SetValue(p, rows);
            used.SetValue(p, rows > target ? plan.slots : 0);
        }
        for (int32_t edge = 0; edge <= plan.peers * plan.slots; ++edge) {
            int32_t owner = 0;
            for (int32_t p = 1; p < plan.peers; ++p) {
                if (loads.GetValue(p) > loads.GetValue(owner)) owner = p;
            }
            if (loads.GetValue(owner) <= target) return true;
            const int32_t guest = Coldest(owner, access, target);
            if (guest < 0 || !Move(owner, guest, target)) return false;
        }
        return false;
    }
};
}  // namespace hyper_multicore::moe_route
