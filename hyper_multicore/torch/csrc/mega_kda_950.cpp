// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include "csrc/mxfp8_byte_tensor_list.h"
#include "common/mega_kda/kda950_launch_descriptor.h"

namespace {
void ValidateKda950Buffers(at::TensorList buffers, const at::Tensor& runtime, const at::Tensor& events,
                           const at::Tensor& diagnostic, const at::Tensor& launch) {
  TORCH_CHECK(!buffers.empty() && buffers.size() <= MulticoreKda950::KDA950_BUFFER_LIMIT,
              "MegaKda950 requires 1..", MulticoreKda950::KDA950_BUFFER_LIMIT, " buffers");
  for (const auto& buffer : buffers) {
    TORCH_CHECK(buffer.is_contiguous(),
                "MegaKda950 task buffers must be contiguous; implicit copies are forbidden");
    TORCH_CHECK(buffer.device() == runtime.device(), "MegaKda950 buffers must use the runtime NPU device");
  }
  for (const auto& resource : {runtime, events, diagnostic, launch}) {
    TORCH_CHECK(resource.scalar_type() == at::kByte && resource.is_contiguous() && resource.dim() == 1,
                "MegaKda950 runtime resources must be contiguous UINT8 vectors");
    TORCH_CHECK(resource.device() == runtime.device(), "MegaKda950 resources must use one NPU device");
  }
  TORCH_CHECK(launch.numel() == sizeof(MulticoreKda950::Kda950LaunchDescriptor),
              "MegaKda950 launch descriptor has the wrong byte length");
}

void MegaKda950(at::TensorList buffers, const at::Tensor& runtime, const at::Tensor& events,
                const at::Tensor& diagnostic, const at::Tensor& launch) {
  ValidateKda950Buffers(buffers, runtime, events, diagnostic, launch);
  const hyper_multicore::mxfp8_binding::ByteTensorList byte_buffers{buffers, {}};
  RECORD_FUNCTION("hmc_prepare/kda950/native_submit", c10::ArrayRef<c10::IValue>{});
  int64_t count = buffers.size();
  HYPER_EXEC_NPU_CMD_EXT(aclnnHyperMegaKda950, byte_buffers, runtime, events, diagnostic,
                         launch, byte_buffers, count);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("mega_kda_950(Tensor(a!)[] buffers, Tensor(b!) runtime_config, Tensor(c!) events, "
        "Tensor(d!) diagnostic, Tensor launch_metadata) -> ()");
  m.def("mega_kda_950_abi_version() -> int", []() -> int64_t { return 1; });
}

TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("mega_kda_950", &MegaKda950);
}
