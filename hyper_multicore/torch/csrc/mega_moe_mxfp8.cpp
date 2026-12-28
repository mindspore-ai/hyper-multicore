// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "csrc/mxfp8_byte_tensor_list.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"

namespace {
using ByteBuffers = hyper_multicore::mxfp8_binding::ByteTensorList;
static_assert(std::is_same_v<std::tuple_element_t<0, decltype(CopyTypesV2(std::declval<ByteBuffers&>()))>,
                             std::vector<TensorStructPtr>>);
static_assert(std::is_same_v<std::tuple_element_t<0, decltype(ConvertTypes(std::declval<ByteBuffers&>()))>,
                             aclTensorList*>);
void ValidateMoeBuffers(at::TensorList buffers, const at::Tensor& runtime, const at::Tensor& events,
                       const at::Tensor& diagnostic, const at::Tensor& launch) {
  TORCH_CHECK(!buffers.empty() && buffers.size() <= MulticoreMx::MX_BUFFER_LIMIT,
              "MXFP8 MegaMoE requires 1..", MulticoreMx::MX_BUFFER_LIMIT, " buffers");
  const auto runtime_device = runtime.device();
  for (const auto& buffer : buffers) {
    TORCH_CHECK(buffer.is_contiguous(),
                "MXFP8 task buffers must be contiguous; implicit copies are forbidden");
    TORCH_CHECK(buffer.device() == runtime_device, "MXFP8 MoE buffers must use the runtime NPU device");
  }
  const at::Tensor* resources[4] = {&runtime, &events, &diagnostic, &launch};
  for (const at::Tensor* resource : resources) {
    TORCH_CHECK(resource->scalar_type() == at::kByte && resource->is_contiguous() && resource->dim() == 1,
                "MXFP8 MoE runtime resources must be contiguous UINT8 vectors");
    TORCH_CHECK(resource->device() == runtime_device, "MXFP8 MoE resources must use one NPU device");
  }
  TORCH_CHECK(launch.numel() == sizeof(MulticoreMx::MxLaunchDescriptor) ||
                  launch.numel() == sizeof(MulticoreMx::MxReplicaLaunchDescriptor),
              "MXFP8 MoE launch descriptor has the wrong byte length");
}
void MegaMoeMxfp8(at::TensorList buffers, const at::Tensor& runtime, const at::Tensor& events,
                   const at::Tensor& diagnostic, const at::Tensor& launch) {
  ValidateMoeBuffers(buffers, runtime, events, diagnostic, launch);
  const hyper_multicore::mxfp8_binding::ByteTensorList byte_buffers{buffers, {}};
  RECORD_FUNCTION("hmc_prepare/mxfp8/native_submit", c10::ArrayRef<c10::IValue>{});
  int64_t count = buffers.size();
  HYPER_EXEC_NPU_CMD_EXT(aclnnHyperMegaMoeMxfp8, byte_buffers, runtime, events, diagnostic,
                         launch, byte_buffers, count);
}
void MegaMoeMxfp8Grad(at::TensorList buffers, const at::Tensor& runtime, const at::Tensor& events,
                       const at::Tensor& diagnostic, const at::Tensor& launch) {
  ValidateMoeBuffers(buffers, runtime, events, diagnostic, launch);
  const hyper_multicore::mxfp8_binding::ByteTensorList byte_buffers{buffers, {}};
  RECORD_FUNCTION("hmc_prepare/mxfp8/native_submit", c10::ArrayRef<c10::IValue>{});
  int64_t count = buffers.size();
  HYPER_EXEC_NPU_CMD_EXT(aclnnHyperMegaMoeMxfp8Grad, byte_buffers, runtime, events, diagnostic,
                         launch, byte_buffers, count);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("mega_moe_mxfp8(Tensor(a!)[] buffers, Tensor(b!) runtime_config, Tensor(c!) events, "
        "Tensor(d!) diagnostic, Tensor launch_metadata) -> ()");
  m.def("mega_moe_mxfp8_grad(Tensor(a!)[] buffers, Tensor(b!) runtime_config, Tensor(c!) events, "
        "Tensor(d!) diagnostic, Tensor launch_metadata) -> ()");
  m.def("mega_moe_mxfp8_device_edges() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_indexed_split_push() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_replica_shared_qp() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_row_quant_input() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_replica_column_replay() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_source_packet() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_packet_row_offsets() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_packet_empty_credits() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_indexed_replica_dual_qp() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_indexed_moonep() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_indexed_replica_bf16() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_indexed_replica() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_replica_shared() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_before_fc2() -> bool", []() { return true; });
  m.def("mega_moe_mxfp8_abi_version() -> int", []() -> int64_t { return 36; });
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("mega_moe_mxfp8", &MegaMoeMxfp8);
  m.impl("mega_moe_mxfp8_grad", &MegaMoeMxfp8Grad);
}
