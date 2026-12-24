// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../contracts/mx_bmm_descriptor.h"

namespace MulticoreMx {
struct MxBmmDescriptor {
  uint64_t key;
  uint32_t x_scale_position, w_scale_position, output_bytes, reserved;
  struct {
    uint32_t m, n, k, unused[13];
  } tiling;
};
static_assert(sizeof(MxBmmDescriptor) == MX_BMM_SLOT_BYTES);
}  // namespace MulticoreMx

#include "../../indexed_bmm.h"
