/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef PTA_NPU_OP_API_INC_LEVEL0_OP_HYPER_MEGA_ENGRAM_GRAD_H_
#define PTA_NPU_OP_API_INC_LEVEL0_OP_HYPER_MEGA_ENGRAM_GRAD_H_

#include <array>
#include "opdev/op_executor.h"

namespace l0op {
const std::array<const aclTensor *, 3> HyperMegaEngramGrad(
  const aclTensor *hidden, const aclTensor *kv, const aclTensor *weight, const aclTensor *upstream,
  const aclTensor *rawDot, const aclTensor *dot, const aclTensor *gate, const aclTensor *rstdX,
  const aclTensor *rstdK, const aclTensor *gradHidden, const aclTensor *gradKv, const aclTensor *gradWeight,
  double eps, double clampValue, aclOpExecutor *executor);
}  // namespace l0op
#endif
