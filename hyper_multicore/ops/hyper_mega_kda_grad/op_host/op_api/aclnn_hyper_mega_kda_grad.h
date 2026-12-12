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

#ifndef ACLNN_HYPER_MEGA_KDA_GRAD_H_
#define ACLNN_HYPER_MEGA_KDA_GRAD_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnHyperMegaKdaGradGetWorkspaceSize(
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
    const aclTensor *dONormWeightOut, uint64_t *workspaceSize, aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnHyperMegaKdaGrad(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                            aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ACLNN_HYPER_MEGA_KDA_GRAD_H_
