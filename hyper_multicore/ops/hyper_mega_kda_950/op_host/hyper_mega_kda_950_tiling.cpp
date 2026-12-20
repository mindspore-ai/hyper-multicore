// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "hyper_mega_kda_950_tiling.h"
#include "../op_kernel/hyper_mega_kda_950_tiling_key.h"
#include "common/mega_kda/kda950_launch_descriptor.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
ge::graphStatus HyperMegaKda950Tiling(gert::TilingContext* context) {
  auto count = context->GetAttrs()->GetAttrPointer<int64_t>(0);
  if (count == nullptr || *count <= 0 || *count > static_cast<int64_t>(MulticoreKda950::KDA950_BUFFER_LIMIT)) {
    return ge::GRAPH_FAILED;
  }
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  uint32_t cores = platform.GetCoreNumAic();
  if (cores == 0) {
    return ge::GRAPH_FAILED;
  }
  HyperMegaKda950TilingData tiling;
  tiling.set_bufferCount(static_cast<uint32_t>(*count));
  tiling.set_cubeCount(cores);
  auto raw = context->GetRawTilingData();
  tiling.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(tiling.GetDataSize());
  context->SetBlockDim(cores);
  context->SetTilingKey(GET_TPL_TILING_KEY(1));
  if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  context->GetWorkspaceSizes(1)[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(HyperMegaKda950).Tiling(HyperMegaKda950Tiling);
}  // namespace optiling
