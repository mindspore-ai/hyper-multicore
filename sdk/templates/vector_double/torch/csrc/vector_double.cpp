// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>
#include "hmc_sdk/torch/cached_op_api.h"

namespace {
at::Tensor VectorDouble(const at::Tensor &x) {
  TORCH_CHECK(x.scalar_type() == at::kFloat && x.dim() == 1 && x.size(0) == 32 && x.is_contiguous(),
              "Expected a contiguous float32 vector with 32 elements");
  TORCH_CHECK(!x.requires_grad(), "The SDK example only supports inference");
  auto y = at::empty_like(x);
  HYPER_EXEC_NPU_CMD_EXT(aclnnSdkVectorDouble, x, y);
  return y;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("sdk_vector_double(Tensor x) -> Tensor");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("sdk_vector_double", VectorDouble);
}
