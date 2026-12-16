/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef PTA_NPU_OP_API_INC_ACLNN_HYPER_MEGA_ENGRAM_GRAD_H_
#define PTA_NPU_OP_API_INC_ACLNN_HYPER_MEGA_ENGRAM_GRAD_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"
#include "opdev/op_executor.h"

#ifdef __cplusplus
extern "C" {
#endif
ACLNN_API aclnnStatus aclnnHyperMegaEngramGradGetWorkspaceSize(
  const aclTensor *hidden, const aclTensor *kv, const aclTensor *weight, const aclTensor *upstream,
  const aclTensor *rawDot, const aclTensor *dot, const aclTensor *gate, const aclTensor *rstdX,
  const aclTensor *rstdK, aclTensor *gradHidden, aclTensor *gradKv, aclTensor *gradWeight,
  double eps, double clampValue, uint64_t *workspaceSize, aclOpExecutor **executor);
ACLNN_API aclnnStatus aclnnHyperMegaEngramGrad(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                     aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif
