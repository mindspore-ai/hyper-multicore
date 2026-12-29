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

// Each source contributes fewer than 64 fixed rows. Reserve the orientation
// bit and enough bits for the fixed group count (at most sources - 1), then equal
// fields for total and suffix groups. An impossible suffix encodes fallback.
HMC_MOE_INLINE uint32_t QuotaBits(int32_t sources) {
    uint32_t fixed = 0;
    for (int32_t n = sources - 1; n > 0; n >>= 1) ++fixed;
    return (31U - fixed) / 2U;
}

// Traverse inclusive prefixes backwards so the previous prefix is still available.
template <class Tensor>
HMC_MOE_INLINE void PackReplicaQuotas(Tensor data, int32_t width, int32_t sources) {
    if (sources < 1) return;
    const uint32_t bits = QuotaBits(sources);
    const uint32_t mask = (1U << bits) - 1;
    for (int32_t j = 0; j < width; ++j) {
        int32_t end = data.GetValue((sources - 1) * width + j);
        bool valid = end >= 0 && end <= INT32_MAX - 63 && static_cast<uint32_t>(end / 64) <= mask;
        bool reverse = false;
        int32_t fixed = 0, space = 0;
        for (int32_t i = sources - 1; valid && i >= 0; --i) {
            const int32_t begin = i ? data.GetValue((i - 1) * width + j) : 0;
            if (begin < 0 || begin > end) {
                valid = false;
                break;
            }
            const SourceGroups group{begin, end};
            data.SetValue(i * width + j, static_cast<int32_t>((uint32_t{reverse} << 31) | space));
            fixed += group.Fixed(reverse);
            space += group.Movable();
            reverse ^= group.CanSplit();
            end = begin;
        }
        const uint32_t common = (static_cast<uint32_t>(fixed / 64) << (2 * bits)) |
                                (static_cast<uint32_t>(space) << bits);
        // An impossible suffix of one with zero movable groups selects the original cut.
        for (int32_t i = 0; i < sources; ++i) {
            const int32_t k = i * width + j;
            data.SetValue(k, valid && fixed % 64 == 0 ? static_cast<int32_t>(data.GetValue(k) | common) : 1);
        }
    }
}

// Cumulative rounding preserves the global cut. On fallback leave the caller's
// original local cut untouched on every source.
HMC_MOE_INLINE bool SingleGuestRows(uint32_t word, SourceGroups groups, int32_t cut,
                                    int32_t &rows, int32_t sources) {
    const uint32_t bits = QuotaBits(sources), mask = (1U << bits) - 1;
    const int32_t fixed = (word & 0x7fffffffU) >> (2 * bits);
    const int32_t space = (word >> bits) & mask;
    const int32_t need = cut / 64 - fixed;
    const int32_t stop = space - static_cast<int32_t>(word & mask);
    if (stop < 0 || need < 0 || need > space || groups.end > INT32_MAX - 63) return false;
    const int32_t start = stop - groups.Movable();
    if (start < 0) return false;
    const int32_t divisor = space ? space : 1;
    const int64_t before = (int64_t{start} * need + space / 2) / divisor;
    const int64_t after = (int64_t{stop} * need + space / 2) / divisor;
    const bool reverse = word >> 31;
    rows = groups.Fixed(reverse) + 64 * static_cast<int32_t>(after - before);
    return reverse && groups.CanSplit() && rows < groups.end - groups.begin;
}
}  // namespace hyper_multicore::moe_route
