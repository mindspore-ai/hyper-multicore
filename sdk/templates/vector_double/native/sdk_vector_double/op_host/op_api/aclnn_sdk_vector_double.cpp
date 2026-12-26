// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "sdk_vector_double/op_host/op_api/aclnn_sdk_vector_double.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"

namespace l0op {
OP_TYPE_REGISTER(SdkVectorDouble);
static aclnnStatus SdkVectorDouble(const aclTensor *x, aclTensor *y, aclOpExecutor *executor) {
  L0_DFX(SdkVectorDouble, x, y);
  return ADD_TO_LAUNCHER_LIST_AICORE(SdkVectorDouble, OP_INPUT(x), OP_OUTPUT(y));
}
}  // namespace l0op

extern "C" {
aclnnStatus aclnnSdkVectorDoubleGetWorkspaceSize(const aclTensor *x, aclTensor *y, uint64_t *size,
                                               aclOpExecutor **executor) {
  OP_CHECK_COMM_INPUT(size, executor);
  CHECK_RET(x && y && x->GetViewShape().GetDimNum() == 1 && x->GetViewShape().GetDim(0) == 32 &&
              x->GetViewShape() == y->GetViewShape() && x->GetDataType() == op::DataType::DT_FLOAT &&
              y->GetDataType() == op::DataType::DT_FLOAT && op::IsContiguous(x) && op::IsContiguous(y),
            ACLNN_ERR_PARAM_INVALID);
  auto owned = CREATE_EXECUTOR();
  CHECK_RET(owned.get() != nullptr, ACLNN_ERR_INNER_NULLPTR);
  auto result = l0op::SdkVectorDouble(x, y, owned.get());
  CHECK_RET(result == ACLNN_SUCCESS, result);
  *size = owned->GetWorkspaceSize();
  owned.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}
aclnnStatus aclnnSdkVectorDouble(void *workspace, uint64_t size, aclOpExecutor *executor, aclrtStream stream) {
  return CommonOpExecutorRun(workspace, size, executor, stream);
}
}
