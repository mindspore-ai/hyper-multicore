// Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#define HMC_MX_INDEXED_BACKWARD
#include "common/mega_moe/mxfp8_worker.h"
#include "hyper_mega_moe_mxfp8_grad_tiling_key.h"
template <int8_t MX_MIX>
__global__ __aicore__ void hyper_mega_moe_mxfp8_grad(
    GM_ADDR buffers, GM_ADDR runtime, GM_ADDR events, GM_ADDR diagnostic,
    GM_ADDR launch_metadata, GM_ADDR buffers_ref, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  RunMegaMoeMxfp8<true, MX_MIX == 2>(buffers, runtime, events, diagnostic, launch_metadata);
}
