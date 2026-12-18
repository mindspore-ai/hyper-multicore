/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef HYPER_MULTICORE_HYPER_MEGA_KDA_GRAD_TILING_H_
#define HYPER_MULTICORE_HYPER_MEGA_KDA_GRAD_TILING_H_

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(HyperMegaKdaGradTilingData)
TILING_DATA_FIELD_DEF(uint64_t, scheduleBytes);
TILING_DATA_FIELD_DEF(uint64_t, eventCounterBytes);
TILING_DATA_FIELD_DEF(uint32_t, numCubeCores);
TILING_DATA_FIELD_DEF(uint32_t, numHeads);
TILING_DATA_FIELD_DEF(uint32_t, seqLen);
TILING_DATA_FIELD_DEF(uint32_t, totalChunks);
TILING_DATA_FIELD_DEF(uint32_t, saveMode);
TILING_DATA_FIELD_DEF(uint32_t, seqNum);
TILING_DATA_FIELD_DEF(uint32_t, cpSize);
TILING_DATA_FIELD_DEF(uint32_t, cpRank);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(HyperMegaKdaGrad, HyperMegaKdaGradTilingData)

}  // namespace optiling

#endif  // HYPER_MULTICORE_HYPER_MEGA_KDA_GRAD_TILING_H_
