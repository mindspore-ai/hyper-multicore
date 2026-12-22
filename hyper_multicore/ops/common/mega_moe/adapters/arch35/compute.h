// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef __DAV_CUBE__
#include "gmm/mxfp8_worker.h"
#include "bmm/mxfp8_worker.h"
namespace MulticoreRuntime {
template <bool Backward>
using IndexedWaveBatch = Arch35::WaveBatch<Backward>;
}  // namespace MulticoreRuntime
#else
#include "quantization/dual_axis_mxfp8_worker.h"
#include "backward_epilogue.h"
#ifdef HMC_MX_INDEXED_FORWARD
#include "token_unpermute.h"
#endif
#include "quantization/mxfp8_quant_x_row.h"
#endif
#include "bmm/streamk_worker.h"
