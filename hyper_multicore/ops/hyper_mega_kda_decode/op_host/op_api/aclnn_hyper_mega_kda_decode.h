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

#ifndef ACLNN_HYPER_MEGA_KDA_DECODE_H_
#define ACLNN_HYPER_MEGA_KDA_DECODE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnHyperMegaKdaDecodeGetWorkspaceSize(
    const aclTensor *qNew, const aclTensor *kNew, const aclTensor *vNew, const aclTensor *fbNew,
    const aclTensor *betaNew, const aclTensor *gNew, const aclTensor *wConvQ, const aclTensor *wConvK,
    const aclTensor *wConvV, const aclTensor *a_log, const aclTensor *dtBias, const aclTensor *oNormWeight,
    const aclTensor *hPool, const aclTensor *tailQkv, const aclTensor *chunkCache,
    const aclTensor *slotIndices, const aclTensor *chunkPos, const aclTensor *tokenOffsets,
    const aclTensor *runtimeConfig,
    int64_t numHeads, int64_t headDim, bool hasLowerBound, double lowerBound, double normEps, double scale,
    const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnHyperMegaKdaDecode(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                              aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ACLNN_HYPER_MEGA_KDA_DECODE_H_
