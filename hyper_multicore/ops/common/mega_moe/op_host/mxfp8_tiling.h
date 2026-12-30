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
#pragma once
#include "../contracts/mx_launch_descriptor.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling::mega_moe_mxfp8_detail {
template <class TilingData, bool Forward = false>
inline ge::graphStatus Tiling(gert::TilingContext* context) {
  auto count = context->GetAttrs()->GetAttrPointer<int64_t>(0);
  if (count == nullptr || *count <= 0 || *count > MulticoreMx::MX_BUFFER_LIMIT) return ge::GRAPH_FAILED;
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  uint32_t cores = platform.GetCoreNumAic();
  if (cores == 0) return ge::GRAPH_FAILED;
  TilingData tiling;
  tiling.set_bufferCount(*count);
  tiling.set_cubeCount(cores);
  auto raw = context->GetRawTilingData();
  tiling.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(tiling.GetDataSize());
  if constexpr (Forward) context->SetLocalMemorySize(MulticoreMx::MX_ROUTE_UB_BYTES);
  context->SetBlockDim(cores);
  auto bytes = context->GetAttrs()->GetAttrPointer<int64_t>(1);
  if (bytes == nullptr) return ge::GRAPH_FAILED;
  if (*bytes == sizeof(MulticoreMx::MxLaunchDescriptor)) {
    context->SetTilingKey(GET_TPL_TILING_KEY(1));
  } else if (*bytes == sizeof(MulticoreMx::MxReplicaLaunchDescriptor)) {
    context->SetTilingKey(GET_TPL_TILING_KEY(2));
  } else {
    return ge::GRAPH_FAILED;
  }
  const auto soc = platform.GetSocVersion();
  const bool needs_workspace = soc == platform_ascendc::SocVersion::ASCEND910B ||
                               soc == platform_ascendc::SocVersion::ASCEND910_93;
  context->GetWorkspaceSizes(1)[0] = needs_workspace ? platform.GetLibApiWorkSpaceSize() : 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling::mega_moe_mxfp8_detail
