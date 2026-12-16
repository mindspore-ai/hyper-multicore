/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef HYPER_MEGA_ENGRAM_TILING_H
#define HYPER_MEGA_ENGRAM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(HyperMegaEngramTilingData)
TILING_DATA_FIELD_DEF(uint64_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, hcMult);
TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
TILING_DATA_FIELD_DEF(uint32_t, usedCores);
TILING_DATA_FIELD_DEF(float, eps);
TILING_DATA_FIELD_DEF(float, clampValue);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(HyperMegaEngram, HyperMegaEngramTilingData)
REGISTER_TILING_DATA_CLASS(HyperMegaEngramGrad, HyperMegaEngramTilingData)
}  // namespace optiling

#endif  // HYPER_MEGA_ENGRAM_TILING_H
