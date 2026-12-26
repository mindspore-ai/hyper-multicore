// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef ACLNN_SDK_PEER_LINEAR_H_
#define ACLNN_SDK_PEER_LINEAR_H_
#include "aclnn/aclnn_base.h"
#include <aclnn_util.h>

extern "C" {
ACLNN_API aclnnStatus aclnnSdkPeerLinearGetWorkspaceSize(const aclTensor *x, const aclTensor *queue, aclTensor *y,
                                                         uint64_t *size, aclOpExecutor **executor);
ACLNN_API aclnnStatus aclnnSdkPeerLinear(void *workspace, uint64_t size, aclOpExecutor *executor, aclrtStream stream);
}
#endif
