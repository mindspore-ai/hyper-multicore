/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include <algorithm>
#include "aclnn_hyper_mega_engram_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "hyper_mega_engram_grad.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"

#ifdef __cplusplus
extern "C" {
#endif
aclnnStatus aclnnHyperMegaEngramGradGetWorkspaceSize(
  const aclTensor *hidden, const aclTensor *kv, const aclTensor *weight, const aclTensor *upstream,
  const aclTensor *rawDot, const aclTensor *dot, const aclTensor *gate, const aclTensor *rstdX,
  const aclTensor *rstdK, aclTensor *gradHidden, aclTensor *gradKv, aclTensor *gradWeight,
  double eps, double clampValue, uint64_t *workspaceSize, aclOpExecutor **executor) {
  OP_CHECK_COMM_INPUT(workspaceSize, executor);
  L2_DFX_PHASE_1(aclnnHyperMegaEngramGrad,
                 DFX_IN(hidden, kv, weight, upstream, rawDot, dot, gate, rstdX, rstdK, eps, clampValue),
                 DFX_OUT(gradHidden, gradKv, gradWeight));
  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
  const aclTensor *hiddenContiguous = l0op::Contiguous(hidden, uniqueExecutor.get());
  const aclTensor *kvContiguous = l0op::Contiguous(kv, uniqueExecutor.get());
  const aclTensor *weightContiguous = l0op::Contiguous(weight, uniqueExecutor.get());
  const aclTensor *upstreamContiguous = l0op::Contiguous(upstream, uniqueExecutor.get());
  CHECK_RET(hiddenContiguous != nullptr && kvContiguous != nullptr && weightContiguous != nullptr &&
              upstreamContiguous != nullptr,
            ACLNN_ERR_INNER_NULLPTR);
  const auto outputs = l0op::HyperMegaEngramGrad(hiddenContiguous, kvContiguous, weightContiguous,
      upstreamContiguous, rawDot, dot, gate, rstdX, rstdK, gradHidden, gradKv, gradWeight, eps, clampValue,
      uniqueExecutor.get());
  CHECK_RET(std::all_of(outputs.begin(), outputs.end(), [](const aclTensor *value) { return value != nullptr; }),
            ACLNN_ERR_INNER_NULLPTR);
  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnHyperMegaEngramGrad(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                     aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnHyperMegaEngramGrad);
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
#ifdef __cplusplus
}
#endif
