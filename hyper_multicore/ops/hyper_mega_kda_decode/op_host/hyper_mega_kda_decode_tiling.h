/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef HYPER_MEGA_KDA_DECODE_TILING_H
#define HYPER_MEGA_KDA_DECODE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(HyperMegaKdaDecodeTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, totalTokens);
TILING_DATA_FIELD_DEF(uint32_t, numHeads);
TILING_DATA_FIELD_DEF(uint32_t, headDim);
TILING_DATA_FIELD_DEF(uint32_t, chunkSize);
TILING_DATA_FIELD_DEF(uint32_t, numCubeCores);
TILING_DATA_FIELD_DEF(uint32_t, hasLowerBound);
TILING_DATA_FIELD_DEF(uint32_t, lowerBoundBits);
TILING_DATA_FIELD_DEF(uint32_t, normEpsBits);
TILING_DATA_FIELD_DEF(uint32_t, scaleBits);
TILING_DATA_FIELD_DEF(uint64_t, coreScratchBytes);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(HyperMegaKdaDecode, HyperMegaKdaDecodeTilingData)

}  // namespace optiling

#endif  // HYPER_MEGA_KDA_DECODE_TILING_H
