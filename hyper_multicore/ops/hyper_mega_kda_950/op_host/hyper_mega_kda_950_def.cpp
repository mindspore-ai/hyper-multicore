// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "common/mega_kda/kda950_launch_descriptor.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops {

class HyperMegaKda950 : public OpDef {
 public:
  explicit HyperMegaKda950(const char* name) : OpDef(name) {
    Input("buffers").ParamType(DYNAMIC).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
    for (const auto* resource : {"runtime_config", "events", "diagnostic", "launch_metadata"}) {
      Input(resource).ParamType(REQUIRED).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
    }
    Output("buffers_ref").ParamType(DYNAMIC).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
    Attr("buffer_count").AttrType(REQUIRED).Int();
    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .PrecisionReduceFlag(false)
        .ExtendCfgInfo("prebuildPattern.value", "Opaque")
        .ExtendCfgInfo("coreType.value", "AiCore")
        .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
    AICore().AddConfig("ascend950", config);
  }
};

namespace hyper_mega_kda_950_detail {
inline ge::graphStatus InferShape(gert::InferShapeContext* context) {
  if (context == nullptr || context->GetAttrs() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto count = context->GetAttrs()->GetAttrPointer<int64_t>(0);
  if (count == nullptr || *count <= 0 || *count > static_cast<int64_t>(MulticoreKda950::KDA950_BUFFER_LIMIT)) {
    return ge::GRAPH_FAILED;
  }
  for (int64_t i = 0; i < *count; ++i) {
    auto input = context->GetDynamicInputShape(0, i);
    auto output = context->GetOutputShape(i);
    if (input == nullptr || output == nullptr) {
      return ge::GRAPH_FAILED;
    }
    *output = *input;
  }
  return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus InferType(gert::InferDataTypeContext* context) {
  if (context == nullptr || context->GetAttrs() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto count = context->GetAttrs()->GetAttrPointer<int64_t>(0);
  if (count == nullptr || *count <= 0 || *count > static_cast<int64_t>(MulticoreKda950::KDA950_BUFFER_LIMIT)) {
    return ge::GRAPH_FAILED;
  }
  for (int64_t i = 0; i < *count; ++i) {
    if (context->SetOutputDataType(i, ge::DT_UINT8) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
  }
  return ge::GRAPH_SUCCESS;
}
}  // namespace hyper_mega_kda_950_detail

OP_ADD(HyperMegaKda950);
IMPL_OP_INFERSHAPE(HyperMegaKda950)
    .InferShape(hyper_mega_kda_950_detail::InferShape)
    .InferDataType(hyper_mega_kda_950_detail::InferType);

}  // namespace ops
