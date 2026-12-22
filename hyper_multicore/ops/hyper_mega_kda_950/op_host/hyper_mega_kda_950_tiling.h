// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_950_TILING_H_
#define HYPER_MEGA_KDA_950_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(HyperMegaKda950TilingData)
TILING_DATA_FIELD_DEF(uint32_t, bufferCount);
TILING_DATA_FIELD_DEF(uint32_t, cubeCount);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(HyperMegaKda950, HyperMegaKda950TilingData)
}  // namespace optiling

#endif  // HYPER_MEGA_KDA_950_TILING_H_
