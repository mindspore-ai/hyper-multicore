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
#include "aclnn_hyper_mega_moe_mxfp8_grad.h"
#define HYPER_MX_OP HyperMegaMoeMxfp8Grad
#define HYPER_MX_API aclnnHyperMegaMoeMxfp8Grad
#define HYPER_MX_WORKSPACE_API aclnnHyperMegaMoeMxfp8GradGetWorkspaceSize
#include "common/mega_moe/op_host/mxfp8_op_api.inc"
