/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Fused HyperMegaKda Backward Fast Path for ascend910b and ascend910_93.
#ifndef HYPER_MEGA_KDA_BWD_FAST_H
#define HYPER_MEGA_KDA_BWD_FAST_H

#include "bwd_common.h"
#include "bwd_norm.h"
#include "bwd_recompute.h"
#include "bwd_state.h"
#include "bwd_state_split.h"
#include "bwd_state_merge.h"
#include "bwd_wy_aic.h"
#include "bwd_wy_aiv.h"
#include "bwd_intra_aiv.h"
#include "bwd_gate_aiv.h"
#include "bwd_conv.h"
#include "bwd_reduce.h"
#include "bwd_cp.h"

#endif  // HYPER_MEGA_KDA_BWD_FAST_H
