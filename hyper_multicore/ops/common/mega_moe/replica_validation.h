// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "kernel_operator.h"

namespace hyper_multicore::moe_route {
// Both the planner and the final physical wire enforce the live group mean.
// The unpadded reservation is an independent upper bound. The host limits
// the group row count and the percentage to INT32, so their product fits.
__aicore__ inline int32_t ReplicaReceiveLimit(int64_t rows, int32_t peers, int32_t percent, int32_t reserved) {
    if (percent == 0) return reserved;
    const int64_t divisor = 100LL * peers;
    const auto limit = (rows * percent + divisor - 1) / divisor;
    return limit < reserved ? static_cast<int32_t>(limit) : reserved;
}

// The owner blocks validate the gathered header and all rows before expert
// execution on the same stream. No host size estimate can authorize an overflow.
struct ReplicaRouteValidation {
    static constexpr int32_t prefix = 1 << 12;
    static constexpr int32_t frozen_bank = 1 << 21;
    int32_t max_source_tokens;
    int32_t max_receive_rows;
    int32_t top_k;
    int32_t receive_percent;

    __aicore__ inline int32_t Source(AscendC::LocalTensor<int32_t> wire, int64_t base, bool banded) const {
        // Framework callbacks are part of the group agreement on both logical and physical routes.
        constexpr int32_t callbacks = 3 << 17;
        // mx_adapter keeps the shared roots separate from the home prefix on bit 12.
        constexpr int32_t shared_gradients = 3 << 19;
        constexpr int32_t participation_mask = 0x1f | (1 << 8) | prefix | callbacks | shared_gradients | frozen_bank;
        const int32_t flags = wire.GetValue(base + 2);
        const bool has_prefix = (flags & prefix) != 0;
        const int32_t tokens = wire.GetValue(base + 1);
        if (wire.GetValue(base) != 0 || tokens < 0 || tokens > max_source_tokens ||
            (flags & ~participation_mask) || flags != wire.GetValue(2) || has_prefix != banded) {
            AscendC::Trap();
        }
        return tokens;
    }
    __aicore__ inline void Count(int32_t rows, int32_t tokens) const {
        if (rows < 0 || rows > tokens) AscendC::Trap();
    }
    __aicore__ inline void SourceTotal(int64_t rows, int32_t tokens) const {
        if (rows != static_cast<int64_t>(tokens) * top_k) AscendC::Trap();
    }
    __aicore__ inline int32_t ReceiveLimit(AscendC::LocalTensor<int32_t> tokens, int32_t peers,
                                           int32_t stride) const {
        if (receive_percent == 0) return max_receive_rows;
        int64_t total = 0;
        for (int32_t i = 0; i < peers; ++i) {
            const int32_t n = tokens.GetValue(i * stride);
            if (n < 0 || n > max_source_tokens) AscendC::Trap();
            total += n;
        }
        return ReplicaReceiveLimit(total * top_k, peers, receive_percent, max_receive_rows);
    }
};
}  // namespace hyper_multicore::moe_route
