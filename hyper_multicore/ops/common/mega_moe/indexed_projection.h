// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "contracts/mx_replica_edges.h"
#include "contracts/mx_gmm_descriptor.h"
#include "contracts/mx_launch_descriptor.h"
#include "contracts/mx_token_wave.h"
#include "gmm_logical_workers.h"
#include "indexed_matrix.h"
#include "adapters/arch_traits.h"

namespace MulticoreMx {
struct MxGmmBuffers {
  GM_ADDR x;
  GM_ADDR w;
  GM_ADDR x_scale;
  GM_ADDR w_scale;
  GM_ADDR y;
};

__aicore__ inline void ZeroMxWeightGradient(const MxGmmDescriptor& r, GM_ADDR y) {
  const uint64_t words = static_cast<uint64_t>(r.m) * r.n *
      (r.output_dtype == static_cast<uint32_t>(MxOutput::BF16) ? 2 : 4) / sizeof(uint32_t);
  ZeroMxMatrix(y, words, r.cube_index, r.cube_count);
}

}  // namespace MulticoreMx
