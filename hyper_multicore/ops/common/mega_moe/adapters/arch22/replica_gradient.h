// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/mega_moe/replica_gradient_bands.h"

namespace MulticoreRuntime::Arch22 {
// The owner assigns disjoint blocks to lanes. A guest remains readable until
// its last projection has been consumed. The caller owns ready and ACK events.
struct ReplicaGradient {
  template <bool FinalBf16 = false>
  __aicore__ static inline void Reduce(GM_ADDR home, GM_ADDR guest, int64_t elements, int32_t peer,
                                       int32_t lane, int32_t lanes, GM_ADDR final = nullptr) {
    if (elements == 0) return;
    if (elements < 0 || lane < 0 || lane >= lanes || peer < 0 || !home || !guest || (FinalBf16 && !final)) {
      AscendC::Trap();
    }
    AddReplicaGradient<FinalBf16>(home, guest, elements, peer, lane, lanes, final);
  }
};
}  // namespace MulticoreRuntime::Arch22
