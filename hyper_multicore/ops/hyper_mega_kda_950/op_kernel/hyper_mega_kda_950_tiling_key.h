// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(HyperMegaKda950, ASCENDC_TPL_UINT_DECL(KDA_MIX, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 1));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(KDA_MIX, ASCENDC_TPL_UI_LIST, 1)));
