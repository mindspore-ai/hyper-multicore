// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "sdk_peer_linear/op_host/op_api/aclnn_sdk_peer_linear.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"

namespace {
bool ValidQueue(const aclTensor *queue, int64_t tiles) {
  return queue && queue->GetViewShape().GetDimNum() == 2 && queue->GetViewShape().GetDim(0) == tiles &&
         queue->GetViewShape().GetDim(1) == 3 && queue->GetDataType() == op::DataType::DT_INT32 &&
         op::IsContiguous(queue);
}
}  // namespace

namespace l0op {
OP_TYPE_REGISTER(SdkPeerLinear);
static aclnnStatus SdkPeerLinear(const aclTensor *x, const aclTensor *queue, aclTensor *y, aclOpExecutor *executor) {
  L0_DFX(SdkPeerLinear, x, queue, y);
  return ADD_TO_LAUNCHER_LIST_AICORE(SdkPeerLinear, OP_INPUT(x, queue), OP_OUTPUT(y));
}
}  // namespace l0op

extern "C" {
aclnnStatus aclnnSdkPeerLinearGetWorkspaceSize(const aclTensor *x, const aclTensor *queue, aclTensor *y, uint64_t *size,
                                               aclOpExecutor **executor) {
  OP_CHECK_COMM_INPUT(size, executor);
  CHECK_RET(x && y && x->GetViewShape().GetDimNum() == 2 &&
              x->GetViewShape().GetDim(0) > 0 && x->GetViewShape().GetDim(0) <= 5 &&
              x->GetViewShape().GetDim(1) == 512 && ValidQueue(queue, x->GetViewShape().GetDim(0)) &&
              x->GetViewShape() == y->GetViewShape() && x->GetDataType() == op::DataType::DT_FLOAT16 &&
              y->GetDataType() == op::DataType::DT_FLOAT && op::IsContiguous(x) && op::IsContiguous(y),
            ACLNN_ERR_PARAM_INVALID);
  auto owned = CREATE_EXECUTOR();
  CHECK_RET(owned.get() != nullptr, ACLNN_ERR_INNER_NULLPTR);
  auto result = l0op::SdkPeerLinear(x, queue, y, owned.get());
  CHECK_RET(result == ACLNN_SUCCESS, result);
  *size = owned->GetWorkspaceSize();
  owned.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}
aclnnStatus aclnnSdkPeerLinear(void *workspace, uint64_t size, aclOpExecutor *executor, aclrtStream stream) {
  return CommonOpExecutorRun(workspace, size, executor, stream);
}
}
