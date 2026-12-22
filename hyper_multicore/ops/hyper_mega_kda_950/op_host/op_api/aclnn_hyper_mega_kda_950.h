// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef ACLNN_HYPER_MEGA_KDA_950_H_
#define ACLNN_HYPER_MEGA_KDA_950_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

extern "C" {
ACLNN_API aclnnStatus aclnnHyperMegaKda950GetWorkspaceSize(
    const aclTensorList* buffers, const aclTensor* runtime_config, const aclTensor* events,
    const aclTensor* diagnostic, const aclTensor* launch_metadata, const aclTensorList* buffers_ref,
    int64_t buffer_count, uint64_t* workspaceSize, aclOpExecutor** executor);
ACLNN_API aclnnStatus aclnnHyperMegaKda950(void* workspace, uint64_t workspaceSize,
                                           aclOpExecutor* executor, aclrtStream stream);
}

#endif  // ACLNN_HYPER_MEGA_KDA_950_H_
