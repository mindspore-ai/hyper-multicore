/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "hyper_mega_engram.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"

namespace l0op {
OP_TYPE_REGISTER(HyperMegaEngram);

const std::array<const aclTensor *, 6> HyperMegaEngram(
  const aclTensor *hidden, const aclTensor *kv, const aclTensor *weight, const aclTensor *output,
  const aclTensor *rawDot, const aclTensor *dot, const aclTensor *gate, const aclTensor *rstdX,
  const aclTensor *rstdK, double eps, double clampValue, aclOpExecutor *executor) {
  L0_DFX(HyperMegaEngram, hidden, kv, weight, output, rawDot, dot, gate, rstdX, rstdK, eps, clampValue);
  auto *outputOut = const_cast<aclTensor *>(output);
  auto *rawDotOut = const_cast<aclTensor *>(rawDot);
  auto *dotOut = const_cast<aclTensor *>(dot);
  auto *gateOut = const_cast<aclTensor *>(gate);
  auto *rstdXOut = const_cast<aclTensor *>(rstdX);
  auto *rstdKOut = const_cast<aclTensor *>(rstdK);
  ADD_TO_LAUNCHER_LIST_AICORE(
    HyperMegaEngram,
    OP_INPUT(hidden, kv, weight),
    OP_OUTPUT(outputOut, rawDotOut, dotOut, gateOut, rstdXOut, rstdKOut),
    OP_ATTR(eps, clampValue));
  return {outputOut, rawDotOut, dotOut, gateOut, rstdXOut, rstdKOut};
}
}  // namespace l0op
