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
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"
// Both ordinary and replica workers use one AIC with two AIVs.
ASCENDC_TPL_ARGS_DECL(HyperMegaMoeMxfp8Grad,
                      ASCENDC_TPL_UINT_DECL(MX_MIX, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 1, 2));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                  ASCENDC_TPL_UINT_SEL(MX_MIX, ASCENDC_TPL_UI_LIST, 1, 2)));
