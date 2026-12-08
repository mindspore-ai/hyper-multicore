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

#include "aclnn_hyper_mega_kda.h"

#include <algorithm>
#include <initializer_list>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"

namespace l0op {
OP_TYPE_REGISTER(HyperMegaKda);

const aclTensor *HyperMegaKda(
    const aclTensor *hiddenStates, const aclTensor *wQ, const aclTensor *wK, const aclTensor *wV,
    const aclTensor *wFa, const aclTensor *wFb, const aclTensor *wB, const aclTensor *wGa, const aclTensor *wGb,
    const aclTensor *wConvQ, const aclTensor *wConvK, const aclTensor *wConvV,
    const aclTensor *a_log, const aclTensor *dtBias, const aclTensor *oNormWeight, const aclTensor *wO,
    const aclTensor *commSendBuf, const aclTensor *commRecvBuf, const aclTensor *runtimeConfig,
    const aclTensor *allEventCounters, const aclTensor *diagnosticBuffer, const aclTensor *bwdCache,
    const aclTensor *varlenMeta, int64_t numHeads, int64_t headDim, int64_t chunkSize, int64_t cpSize,
    int64_t cpRank, int64_t headGroups, int64_t numSegs, int64_t projMTile, int64_t oProjMTile,
    bool useFullRankGate, bool hasLowerBound, float lowerBound, float normEps, float scale,
    int64_t cpMode, bool saveForBwd, bool hasVarlen, const aclTensor *out, aclOpExecutor *executor) {
  auto *outPtr = const_cast<aclTensor *>(out);
  const auto status = ADD_TO_LAUNCHER_LIST_AICORE(
      HyperMegaKda,
      OP_INPUT(hiddenStates, wQ, wK, wV, wFa, wFb, wB, wGa, wGb, wConvQ, wConvK, wConvV, a_log, dtBias,
               oNormWeight, wO, commSendBuf, commRecvBuf, runtimeConfig, allEventCounters, diagnosticBuffer,
               bwdCache, varlenMeta),
      OP_OUTPUT(outPtr),
      OP_ATTR(numHeads, headDim, chunkSize, cpSize, cpRank, headGroups, numSegs, projMTile, oProjMTile,
              useFullRankGate, hasLowerBound, lowerBound, normEps, scale, cpMode, saveForBwd, hasVarlen));
  return status == ACLNN_SUCCESS ? outPtr : nullptr;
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

}  // namespace

extern "C" {

aclnnStatus aclnnHyperMegaKdaGetWorkspaceSize(
    const aclTensor *hiddenStates, const aclTensor *wQ, const aclTensor *wK, const aclTensor *wV,
    const aclTensor *wFa, const aclTensor *wFb, const aclTensor *wB, const aclTensor *wGa, const aclTensor *wGb,
    const aclTensor *wConvQ, const aclTensor *wConvK, const aclTensor *wConvV,
    const aclTensor *a_log, const aclTensor *dtBias, const aclTensor *oNormWeight, const aclTensor *wO,
    const aclTensor *commSendBuf, const aclTensor *commRecvBuf, const aclTensor *runtimeConfig,
    const aclTensor *allEventCounters, const aclTensor *diagnosticBuffer, const aclTensor *bwdCache,
    const aclTensor *varlenMeta, int64_t numHeads, int64_t headDim, int64_t chunkSize, int64_t cpSize,
    int64_t cpRank, int64_t headGroups, int64_t numSegs, int64_t projMTile, int64_t oProjMTile,
    bool useFullRankGate, bool hasLowerBound, double lowerBound, double normEps, double scale,
    int64_t cpMode, bool saveForBwd, bool hasVarlen, const aclTensor *out,
    uint64_t *workspaceSize, aclOpExecutor **executor) {
  OP_CHECK_COMM_INPUT(workspaceSize, executor);
  L2_DFX_PHASE_1(aclnnHyperMegaKda,
                 DFX_IN(hiddenStates, wQ, wK, wV, wFa, wFb, wB, wGa, wGb, wConvQ, wConvK, wConvV,
                        a_log, dtBias, oNormWeight, wO, commSendBuf, commRecvBuf, runtimeConfig,
                        allEventCounters, diagnosticBuffer, bwdCache, varlenMeta, numHeads, headDim,
                        chunkSize, cpSize, cpRank, cpMode, saveForBwd, hasVarlen),
                 DFX_OUT(out));
  CHECK_RET(AllNonNull({hiddenStates, wQ, wK, wV, wFa, wFb, wB, wGa, wGb, wConvQ, wConvK, wConvV,
                        a_log, dtBias, oNormWeight, wO, commSendBuf, commRecvBuf, runtimeConfig,
                        allEventCounters, diagnosticBuffer, bwdCache, varlenMeta, out}),
            ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckOutTensor(out, op::DataType::DT_BF16, wQ->GetViewShape().GetShapeSize()),
            ACLNN_ERR_PARAM_INVALID);
  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
  const auto *hsView = SyncViewShape(hiddenStates, uniqueExecutor.get());
  const auto *wqView = SyncViewShape(wQ, uniqueExecutor.get());
  CHECK_RET(hsView != nullptr && wqView != nullptr, ACLNN_ERR_PARAM_INVALID);
  const auto *res = l0op::HyperMegaKda(
      hsView, wqView, wK, wV, wFa, wFb, wB, wGa, wGb, wConvQ, wConvK, wConvV, a_log, dtBias,
      oNormWeight, wO, commSendBuf, commRecvBuf, runtimeConfig, allEventCounters, diagnosticBuffer,
      bwdCache, varlenMeta, numHeads, headDim, chunkSize, cpSize, cpRank, headGroups, numSegs,
      projMTile, oProjMTile, useFullRankGate, hasLowerBound, static_cast<float>(lowerBound),
      static_cast<float>(normEps), static_cast<float>(scale), cpMode, saveForBwd, hasVarlen, out,
      uniqueExecutor.get());
  CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnHyperMegaKda(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                              aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnHyperMegaKda);
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

}  // extern "C"
