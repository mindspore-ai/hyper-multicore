// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "kernel_operator.h"

namespace hyper_multicore::moe_route {
using AscendC::LocalTensor;

// The exact-count path validates the returned summary on Host. Its device
// metadata traversal carries no receive bound or per-count checks.
struct ExactRouteValidation {
    __aicore__ inline void Source(LocalTensor<int32_t>, int64_t) const {}
    __aicore__ inline void Count(int32_t) const {}
    __aicore__ inline void SourceTotal(int64_t) const {}
    __aicore__ inline void DestinationTotal(int64_t) const {}
};

// Only the explicitly enabled bounded routing entry constructs this policy. Every
// source and destination is checked by its existing metadata owner block;
// dependent expert work waits for the complete metadata kernel.
struct BoundedRouteValidation {
    int64_t capacity;
    int32_t tokens;
    int32_t topk;
    int32_t source_token_bound = 0;
    int32_t source_tokens = 0;

    __aicore__ inline void Source(LocalTensor<int32_t> counts, int64_t base) {
        // Bits 0–4 describe routed participation and 12–13 shared weight gradients.
  // Bits 14 and 15 describe indexed source rows and MXFP8 source data.
        // Bits 17–18 carry the optional gradient-buffer and activation-offload contracts.
        constexpr int32_t routeMask = 0x1f | (3 << 12) | (3 << 14) | (3 << 17);
        const int32_t mask = counts.GetValue(2);
        source_tokens = counts.GetValue(base + 1);
        const bool valid_tokens = source_token_bound == 0 ? source_tokens == tokens :
            static_cast<uint32_t>(source_tokens) <= static_cast<uint32_t>(source_token_bound);
        if ((mask & ~routeMask) != 0 || counts.GetValue(base) != 0 ||
            !valid_tokens || counts.GetValue(base + 2) != mask) AscendC::Trap();
    }
    __aicore__ inline void Count(int32_t n) const {
        if (static_cast<uint32_t>(n) > static_cast<uint32_t>(source_tokens)) AscendC::Trap();
    }
    __aicore__ inline void SourceTotal(int64_t total) const {
        if (total != static_cast<int64_t>(source_tokens) * topk) AscendC::Trap();
    }
    __aicore__ inline void DestinationTotal(int64_t total) const {
        if (total > capacity) AscendC::Trap();
    }
};
}  // namespace hyper_multicore::moe_route
