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

#include "aclnn_hyper_mega_kda_grad.h"

#include <algorithm>
#include <initializer_list>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"

namespace l0op {
OP_TYPE_REGISTER(HyperMegaKdaGrad);

bool HyperMegaKdaGrad(
    const aclTensor *dONormed, const aclTensor *qIn, const aclTensor *kIn, const aclTensor *vIn,
    const aclTensor *gIn, const aclTensor *betaIn, const aclTensor *gOut,
    const aclTensor *wConvQ, const aclTensor *wConvK, const aclTensor *wConvV,
    const aclTensor *a_log, const aclTensor *dtBias, const aclTensor *oNormWeight,
    const aclTensor *bwdCache, const aclTensor *commSendBuf, const aclTensor *commRecvBuf,
    const aclTensor *allEventCounters, const aclTensor *varlenMeta,
    const aclTensor *runtimeConfig,
    int64_t numHeads, int64_t headDim, int64_t chunkSize, int64_t cpSize, int64_t cpRank, int64_t cpMode,
    bool hasLowerBound, float lowerBound, float normEps, float scale, bool hasVarlen,
    const aclTensor *dQInOut, const aclTensor *dKInOut, const aclTensor *dVInOut,
    const aclTensor *dGInOut, const aclTensor *dBetaInOut, const aclTensor *dGOutOut,
    const aclTensor *dWConvOut, const aclTensor *dALogOut, const aclTensor *dDtBiasOut,
    const aclTensor *dONormWeightOut, aclOpExecutor *executor) {
  auto *dq = const_cast<aclTensor *>(dQInOut);
  auto *dk = const_cast<aclTensor *>(dKInOut);
  auto *dv = const_cast<aclTensor *>(dVInOut);
  auto *dg = const_cast<aclTensor *>(dGInOut);
  auto *db = const_cast<aclTensor *>(dBetaInOut);
  auto *dgo = const_cast<aclTensor *>(dGOutOut);
  auto *dwc = const_cast<aclTensor *>(dWConvOut);
  auto *dal = const_cast<aclTensor *>(dALogOut);
  auto *ddt = const_cast<aclTensor *>(dDtBiasOut);
  auto *don = const_cast<aclTensor *>(dONormWeightOut);
  const auto status = ADD_TO_LAUNCHER_LIST_AICORE(
      HyperMegaKdaGrad,
      OP_INPUT(dONormed, qIn, kIn, vIn, gIn, betaIn, gOut, wConvQ, wConvK, wConvV, a_log, dtBias,
               oNormWeight, bwdCache, commSendBuf, commRecvBuf, allEventCounters, varlenMeta, runtimeConfig),
      OP_OUTPUT(dq, dk, dv, dg, db, dgo, dwc, dal, ddt, don),
      OP_ATTR(numHeads, headDim, chunkSize, cpSize, cpRank, cpMode, hasLowerBound, lowerBound,
              normEps, scale, hasVarlen));
  return status == ACLNN_SUCCESS;
}
}  // namespace l0op

namespace {
bool AllNonNull(std::initializer_list<const aclTensor *> tensors) {
  return std::all_of(tensors.begin(), tensors.end(), [](const aclTensor *t) { return t != nullptr; });
}

bool CheckOutTensor(const aclTensor *t, op::DataType dtype, int64_t minElems) {
  return t != nullptr && t->GetDataType() == dtype && t->GetViewShape().GetShapeSize() >= minElems;
}

const aclTensor *SyncViewShape(const aclTensor *tensor, aclOpExecutor *executor) {
  if (tensor == nullptr || executor == nullptr) {
    return nullptr;
  }
  const auto &viewShape = tensor->GetViewShape();
  const auto &storageShape = tensor->GetStorageShape();
  if (storageShape == viewShape && tensor->GetOriginalShape() == viewShape) {
    return tensor;
  }
  if (storageShape.GetShapeSize() < viewShape.GetShapeSize()) {
    return nullptr;
  }
  auto *view = executor->CreateView(tensor, viewShape, tensor->GetViewOffset());
  if (view == nullptr) {
    return nullptr;
  }
  view->SetStorageShape(viewShape);
  view->SetOriginalShape(viewShape);
  return view;
}


bool CheckGradOutputs(const aclTensor *dONormed, int64_t numHeads, int64_t headDim,
                      const aclTensor *dQ, const aclTensor *dK, const aclTensor *dV,
                      const aclTensor *dG, const aclTensor *dBeta, const aclTensor *dGOut,
                      const aclTensor *dWConv, const aclTensor *dALog,
                      const aclTensor *dDtBias, const aclTensor *dONorm) {
  if (numHeads <= 0 || headDim <= 0) {
    return false;
  }
  const int64_t projDim = numHeads * headDim;
  const int64_t seqProj = dONormed->GetViewShape().GetShapeSize();
  if (seqProj <= 0 || (seqProj % projDim) != 0) {
    return false;
  }
  const int64_t seqHeads = (seqProj / projDim) * numHeads;
  const std::initializer_list<const aclTensor *> bf16Outs = {dQ, dK, dV, dG, dGOut};
  if (!std::all_of(bf16Outs.begin(), bf16Outs.end(),
                   [&](const aclTensor *t) { return CheckOutTensor(t, op::DataType::DT_BF16, seqProj); })) {
    return false;
  }
  return CheckOutTensor(dBeta, op::DataType::DT_BF16, seqHeads) &&
         CheckOutTensor(dWConv, op::DataType::DT_FLOAT, 3 * projDim * 4) &&
         CheckOutTensor(dALog, op::DataType::DT_FLOAT, numHeads) &&
         CheckOutTensor(dDtBias, op::DataType::DT_FLOAT, projDim) &&
         CheckOutTensor(dONorm, op::DataType::DT_FLOAT, headDim);
}
}  // namespace

extern "C" {

aclnnStatus aclnnHyperMegaKdaGradGetWorkspaceSize(
    const aclTensor *dONormed, const aclTensor *qIn, const aclTensor *kIn, const aclTensor *vIn,
    const aclTensor *gIn, const aclTensor *betaIn, const aclTensor *gOut,
    const aclTensor *wConvQ, const aclTensor *wConvK, const aclTensor *wConvV,
    const aclTensor *a_log, const aclTensor *dtBias, const aclTensor *oNormWeight,
    const aclTensor *bwdCache, const aclTensor *commSendBuf, const aclTensor *commRecvBuf,
    const aclTensor *allEventCounters, const aclTensor *varlenMeta,
    const aclTensor *runtimeConfig,
    int64_t numHeads, int64_t headDim, int64_t chunkSize, int64_t cpSize, int64_t cpRank, int64_t cpMode,
    bool hasLowerBound, double lowerBound, double normEps, double scale, bool hasVarlen,
    const aclTensor *dQInOut, const aclTensor *dKInOut, const aclTensor *dVInOut,
    const aclTensor *dGInOut, const aclTensor *dBetaInOut, const aclTensor *dGOutOut,
    const aclTensor *dWConvOut, const aclTensor *dALogOut, const aclTensor *dDtBiasOut,
    const aclTensor *dONormWeightOut, uint64_t *workspaceSize, aclOpExecutor **executor) {
  OP_CHECK_COMM_INPUT(workspaceSize, executor);
  L2_DFX_PHASE_1(aclnnHyperMegaKdaGrad,
                 DFX_IN(dONormed, qIn, kIn, vIn, gIn, betaIn, gOut, wConvQ, wConvK, wConvV, a_log,
                        dtBias, oNormWeight, bwdCache, commSendBuf, commRecvBuf, allEventCounters,
                        varlenMeta, runtimeConfig, numHeads, headDim, chunkSize, cpSize, cpRank, cpMode, hasVarlen),
                 DFX_OUT(dQInOut, dKInOut, dVInOut, dGInOut, dBetaInOut, dGOutOut, dWConvOut,
                         dALogOut, dDtBiasOut, dONormWeightOut));
  CHECK_RET(AllNonNull({dONormed, qIn, kIn, vIn, gIn, betaIn, gOut, wConvQ, wConvK, wConvV, a_log,
                        dtBias, oNormWeight, bwdCache, commSendBuf, commRecvBuf, allEventCounters,
                        varlenMeta, runtimeConfig, dQInOut, dKInOut, dVInOut, dGInOut, dBetaInOut, dGOutOut,
                        dWConvOut, dALogOut, dDtBiasOut, dONormWeightOut}),
            ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckGradOutputs(dONormed, numHeads, headDim, dQInOut, dKInOut, dVInOut, dGInOut,
                             dBetaInOut, dGOutOut, dWConvOut, dALogOut, dDtBiasOut, dONormWeightOut),
            ACLNN_ERR_PARAM_INVALID);
  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
  const auto *doView = SyncViewShape(dONormed, uniqueExecutor.get());
  CHECK_RET(doView != nullptr, ACLNN_ERR_PARAM_INVALID);
  const bool ok = l0op::HyperMegaKdaGrad(
      doView, qIn, kIn, vIn, gIn, betaIn, gOut, wConvQ, wConvK, wConvV, a_log, dtBias,
      oNormWeight, bwdCache, commSendBuf, commRecvBuf, allEventCounters, varlenMeta, runtimeConfig, numHeads,
      headDim, chunkSize, cpSize, cpRank, cpMode, hasLowerBound, static_cast<float>(lowerBound),
      static_cast<float>(normEps), static_cast<float>(scale), hasVarlen, dQInOut, dKInOut, dVInOut,
      dGInOut, dBetaInOut, dGOutOut, dWConvOut, dALogOut, dDtBiasOut, dONormWeightOut,
      uniqueExecutor.get());
  CHECK_RET(ok, ACLNN_ERR_INNER_NULLPTR);
  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnHyperMegaKdaGrad(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                  aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnHyperMegaKdaGrad);
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

}  // extern "C"
