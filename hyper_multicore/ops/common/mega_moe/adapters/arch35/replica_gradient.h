// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/mega_moe/replica_gradient_udma.h"

namespace MulticoreRuntime::Arch35 {
struct ReplicaGradient {
  __aicore__ static inline void Reduce(GM_ADDR home, GM_ADDR guest, int64_t elements, uint32_t peer,
      uint32_t lane, uint32_t lanes, GM_ADDR scratch, uint32_t chunk, uint32_t queue) {
    AddReplicaGradientUdma(home, guest, elements, peer, lane, lanes, scratch, chunk, queue);
  }
};
}  // namespace MulticoreRuntime::Arch35
