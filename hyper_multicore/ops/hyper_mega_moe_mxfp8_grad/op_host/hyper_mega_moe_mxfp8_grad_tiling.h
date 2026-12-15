// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#ifndef HYPER_MEGA_MOE_MXFP8_GRAD_TILING_H_
#define HYPER_MEGA_MOE_MXFP8_GRAD_TILING_H_
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(HyperMegaMoeMxfp8GradTilingData)
TILING_DATA_FIELD_DEF(uint32_t, bufferCount);
TILING_DATA_FIELD_DEF(uint32_t, cubeCount);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(HyperMegaMoeMxfp8Grad, HyperMegaMoeMxfp8GradTilingData)
}
#endif
