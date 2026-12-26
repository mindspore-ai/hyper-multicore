// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>
#include "hmc_sdk/torch/cached_op_api.h"

namespace {
at::Tensor PeerLinear(const at::Tensor &x, const at::Tensor &queue) {
  TORCH_CHECK(x.scalar_type() == at::kHalf && x.dim() == 2 && x.size(1) == 512 && x.size(0) >= 1 &&
              x.size(0) <= 5 && x.is_contiguous(), "Expected 1 to 5 pairs of contiguous half tiles");
  TORCH_CHECK(queue.device() == x.device() && queue.scalar_type() == at::kInt && queue.dim() == 2 &&
              queue.size(0) == x.size(0) && queue.size(1) == 3 && queue.is_contiguous(), "Invalid task queue");
  auto y = at::empty(x.sizes(), x.options().dtype(at::kFloat));
  HYPER_EXEC_NPU_CMD_EXT(aclnnSdkPeerLinear, x, queue, y);
  return y;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("sdk_peer_linear(Tensor x, Tensor queue) -> Tensor");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("sdk_peer_linear", PeerLinear);
}
