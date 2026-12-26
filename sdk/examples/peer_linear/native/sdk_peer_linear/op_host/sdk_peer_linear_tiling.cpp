// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SdkPeerLinearTilingData)
TILING_DATA_FIELD_DEF(uint32_t, count);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SdkPeerLinear, SdkPeerLinearTilingData)

static ge::graphStatus Tile(gert::TilingContext *context) {
  // Storage descriptors can collapse singleton dimensions. ACLNN checked the logical shapes.
  const auto elements = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
  const auto entries = context->GetInputShape(1)->GetStorageShape().GetShapeSize();
  const auto tiles = elements / 512;
  if (tiles < 1 || tiles > 5 || elements % 512 != 0 || entries != tiles * 3) {
    return ge::GRAPH_FAILED;
  }
  SdkPeerLinearTilingData data;
  data.set_count(tiles);
  auto *raw = context->GetRawTilingData();
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  context->SetBlockDim(tiles);
  context->SetTilingKey(0);
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(SdkPeerLinear).Tiling(Tile);
}  // namespace optiling
