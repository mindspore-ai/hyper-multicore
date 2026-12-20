// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "aclnn_hyper_mega_kda_950.h"
#include "common/mega_kda/kda950_launch_descriptor.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"

namespace l0op {
OP_TYPE_REGISTER(HyperMegaKda950);
const aclTensorList* HyperMegaKda950(
    const aclTensorList* buffers, const aclTensor* runtime, const aclTensor* events,
    const aclTensor* diagnostic, const aclTensor* launch, const aclTensorList* outputs,
    int64_t count, aclOpExecutor* executor) {
  auto status = ADD_TO_LAUNCHER_LIST_AICORE(HyperMegaKda950,
      OP_INPUT(buffers, runtime, events, diagnostic, launch), OP_OUTPUT(outputs), OP_ATTR(count));
  return status == ACLNN_SUCCESS ? outputs : nullptr;
}
}  // namespace l0op

extern "C" {
aclnnStatus aclnnHyperMegaKda950GetWorkspaceSize(
    const aclTensorList* buffers, const aclTensor* runtime, const aclTensor* events,
    const aclTensor* diagnostic, const aclTensor* launch, const aclTensorList* outputs,
    int64_t count, uint64_t* workspaceSize, aclOpExecutor** executor) {
  OP_CHECK_COMM_INPUT(workspaceSize, executor);
  CHECK_RET(buffers != nullptr && outputs != nullptr && runtime != nullptr && events != nullptr &&
                diagnostic != nullptr && launch != nullptr && count > 0 &&
                count <= static_cast<int64_t>(MulticoreKda950::KDA950_BUFFER_LIMIT) &&
                buffers->Size() == static_cast<uint64_t>(count) && outputs->Size() == buffers->Size(),
            ACLNN_ERR_PARAM_INVALID);
  for (uint64_t i = 0; i < buffers->Size(); ++i) {
    CHECK_RET((*buffers)[i] != nullptr && (*outputs)[i] != nullptr, ACLNN_ERR_PARAM_INVALID);
  }
  CHECK_RET(launch->GetViewShape().GetDimNum() == 1 &&
                launch->GetViewShape().GetDim(0) == sizeof(MulticoreKda950::Kda950LaunchDescriptor),
            ACLNN_ERR_PARAM_INVALID);
  L2_DFX_PHASE_1(aclnnHyperMegaKda950, DFX_IN(buffers, runtime, events, diagnostic, launch, count),
                 DFX_OUT(outputs));
  auto unique_executor = CREATE_EXECUTOR();
  CHECK_RET(unique_executor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
  auto result = l0op::HyperMegaKda950(buffers, runtime, events, diagnostic, launch,
                                      outputs, count, unique_executor.get());
  CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
  *workspaceSize = unique_executor->GetWorkspaceSize();
  unique_executor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnHyperMegaKda950(void* workspace, uint64_t bytes,
                                 aclOpExecutor* executor, aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnHyperMegaKda950);
  return CommonOpExecutorRun(workspace, bytes, executor, stream);
}
}
