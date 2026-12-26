// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SdkVectorDoubleTilingData)
TILING_DATA_FIELD_DEF(uint32_t, count);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SdkVectorDouble, SdkVectorDoubleTilingData)

static ge::graphStatus Tile(gert::TilingContext *context) {
  if (context->GetInputShape(0)->GetStorageShape().GetShapeSize() != 32) {
    return ge::GRAPH_FAILED;
  }
  SdkVectorDoubleTilingData data;
  data.set_count(32);
  auto *raw = context->GetRawTilingData();
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  context->SetBlockDim(1);
  context->SetTilingKey(0);
  context->GetWorkspaceSizes(1)[0] = 0;
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(SdkVectorDouble).Tiling(Tile);
}  // namespace optiling
