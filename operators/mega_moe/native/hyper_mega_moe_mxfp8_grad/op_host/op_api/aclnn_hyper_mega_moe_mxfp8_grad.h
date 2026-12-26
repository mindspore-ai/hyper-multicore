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
#ifndef ACLNN_HYPER_MEGA_MOE_MXFP8_GRAD_H_
#define ACLNN_HYPER_MEGA_MOE_MXFP8_GRAD_H_
#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"
extern "C" {
ACLNN_API aclnnStatus aclnnHyperMegaMoeMxfp8GradGetWorkspaceSize(
    const aclTensorList* buffers, const aclTensor* runtime_config, const aclTensor* events,
    const aclTensor* diagnostic, const aclTensor* launch_metadata, const aclTensorList* buffers_ref,
    int64_t buffer_count, uint64_t* workspaceSize, aclOpExecutor** executor);
ACLNN_API aclnnStatus aclnnHyperMegaMoeMxfp8Grad(void* workspace, uint64_t workspaceSize,
                                            aclOpExecutor* executor, aclrtStream stream);
}
#endif
