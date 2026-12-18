/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "hyper_mega_engram_grad.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"

namespace l0op {
OP_TYPE_REGISTER(HyperMegaEngramGrad);

const std::array<const aclTensor *, 3> HyperMegaEngramGrad(
  const aclTensor *hidden, const aclTensor *kv, const aclTensor *weight, const aclTensor *upstream,
  const aclTensor *rawDot, const aclTensor *dot, const aclTensor *gate, const aclTensor *rstdX,
  const aclTensor *rstdK, const aclTensor *gradHidden, const aclTensor *gradKv, const aclTensor *gradWeight,
  double eps, double clampValue, aclOpExecutor *executor) {
  L0_DFX(HyperMegaEngramGrad, hidden, kv, weight, upstream, rawDot, dot, gate, rstdX, rstdK,
         gradHidden, gradKv, gradWeight, eps, clampValue);
  auto *gradHiddenOut = const_cast<aclTensor *>(gradHidden);
  auto *gradKvOut = const_cast<aclTensor *>(gradKv);
  auto *gradWeightOut = const_cast<aclTensor *>(gradWeight);
  ADD_TO_LAUNCHER_LIST_AICORE(
    HyperMegaEngramGrad,
    OP_INPUT(hidden, kv, weight, upstream, rawDot, dot, gate, rstdX, rstdK),
    OP_OUTPUT(gradHiddenOut, gradKvOut, gradWeightOut),
    OP_ATTR(eps, clampValue));
  return {gradHiddenOut, gradKvOut, gradWeightOut};
}
}  // namespace l0op
