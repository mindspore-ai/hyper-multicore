// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../route_metadata.h"

namespace MulticoreRuntime::Arch22 {
// MTE3 adds do not return the old word. A consumer compares the accumulated
// count itself against the full payload, so a unique last writer is unnecessary.
__aicore__ inline void AddWaveCredit(__gm__ uint32_t *target, uint32_t amount) {
  AscendC::LocalTensor<int32_t> value(AscendC::TPosition::VECOUT, 0, 8);
  value.SetValue(0, static_cast<int32_t>(amount));
  AscendC::SetAtomicAdd<int32_t>();
  hyper_multicore::moe_route::Store(reinterpret_cast<GM_ADDR>(target), value, 1);
  AscendC::SetAtomicNone();
}
}  // namespace MulticoreRuntime::Arch22
