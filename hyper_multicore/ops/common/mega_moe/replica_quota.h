// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "contracts/moe_inline.h"

namespace hyper_multicore::moe_route {
// A source can change destinations once, at an internal K64 boundary.
// Shared groups keep their original members, including the final short group.
struct SourceGroups {
    int32_t begin, end;

    HMC_MOE_INLINE int32_t Left() const { return (begin + 63) & ~63; }
    HMC_MOE_INLINE int32_t Right() const { return end & ~63; }
    HMC_MOE_INLINE bool CanSplit() const { return begin < end && Left() <= Right(); }
    HMC_MOE_INLINE int32_t Movable() const { return CanSplit() ? (Right() - Left()) / 64 : 0; }
    HMC_MOE_INLINE int32_t Fixed(bool reverse) const {
        if (!CanSplit()) return reverse ? end - begin : 0;
        return reverse ? end - Right() : Left() - begin;
    }
};

// The cut is still being chosen on another core. Walk the inclusive
// prefixes backwards and replace them in UB with cut-independent quotas.
// EP32 x 8192: the suffix and total each need 13 bits (0..4096 groups).
// Each source contributes <64 fixed rows, so the fixed group count fits in 5 bits.
template <class Tensor>
HMC_MOE_INLINE void PackReplicaQuotas(Tensor data, int32_t width) {
    for (int32_t j = 0; j < width; ++j) {
        int32_t col[32];
        int32_t end = data.GetValue(31 * width + j), fixed = 0, space = 0;
        bool reverse = false;
        for (int32_t s = 31; s >= 0; --s) {
            const int32_t begin = s ? data.GetValue((s - 1) * width + j) : 0;
            const SourceGroups groups{begin, end};
            col[s] = static_cast<int32_t>((uint32_t{reverse} << 31) | space);
            fixed += groups.Fixed(reverse);
            space += groups.Movable();
            reverse ^= groups.CanSplit();
            end = begin;
        }
        const int32_t common = ((fixed / 64) << 26) | (space << 13);
        for (int32_t s = 0; s < 32; ++s) data.SetValue(s * width + j, col[s] | common);
    }
}

// Cumulative rounding telescopes to the original cut. If it cannot accommodate
// the fixed pieces, all sources of the expert retain the original interval.
HMC_MOE_INLINE bool SingleGuestRows(uint32_t word, SourceGroups groups, int32_t cut, int32_t &rows) {
    const int32_t fixed = (word >> 26) & 31;
    const int32_t space = (word >> 13) & 8191;
    const int32_t need = cut / 64 - fixed;
    if (need < 0 || need > space) return false;
    const int32_t stop = space - static_cast<int32_t>(word & 8191);
    const int32_t first = stop - groups.Movable();
    const int32_t divisor = space ? space : 1;
    const int32_t before = (first * need + space / 2) / divisor;
    const int32_t after = (stop * need + space / 2) / divisor;
    const bool reverse = word >> 31;
    rows = groups.Fixed(reverse) + 64 * (after - before);
    return reverse && groups.CanSplit() && rows < groups.end - groups.begin;
}
}  // namespace hyper_multicore::moe_route
