/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops {

class HyperMegaKdaFsCore : public OpDef {
 public:
  explicit HyperMegaKdaFsCore(const char *name) : OpDef(name) {
    AddInput("q", {ge::DT_BF16});
    AddInput("k", {ge::DT_BF16});
    AddInput("v", {ge::DT_BF16});
    AddInput("g", {ge::DT_BF16});
    AddInput("beta", {ge::DT_BF16});
    AddInput("a_log", {ge::DT_FLOAT});
    AddInput("dt_bias", {ge::DT_FLOAT});
    AddInput("cu_seqlens", {ge::DT_INT64});
    AddInput("chunk_indices", {ge::DT_INT64});
    AddInput("h", {ge::DT_BF16});
    AddInput("v_new", {ge::DT_BF16});
    AddInput("gk", {ge::DT_FLOAT});
    AddInput("aqk", {ge::DT_BF16});
    AddInput("akk", {ge::DT_BF16});
    AddInput("w", {ge::DT_BF16});
    AddInput("u", {ge::DT_BF16});
    AddInput("qg", {ge::DT_BF16});
    AddInput("kg", {ge::DT_BF16});
    AddInput("qg_scaled", {ge::DT_BF16});
    AddInput("aiv_in", {ge::DT_FLOAT});
    AddInput("aiv_out", {ge::DT_FLOAT});
    AddInput("kda_tiling_table", {ge::DT_UINT8});
    AddInput("runtime_config", {ge::DT_UINT8});
    AddInput("all_event_counters", {ge::DT_INT32});
    AddInput("diagnostic_buffer", {ge::DT_INT32});

    this->Output("attn_out")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});

    this->Attr("num_cube_cores").AttrType(OPTIONAL).Int(24);
    this->Attr("workspace_bytes").AttrType(OPTIONAL).Int(33554432);

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(true)
        .DynamicRankSupportFlag(false)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .PrecisionReduceFlag(false)
        .ExtendCfgInfo("prebuildPattern.value", "Opaque")
        .ExtendCfgInfo("coreType.value", "AiCore")
        .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
    this->AICore().AddConfig("ascend910b", config);
    this->AICore().AddConfig("ascend910_93", config);
  }

 private:
  void AddInput(const char *name, std::initializer_list<ge::DataType> types) {
    this->Input(name).ParamType(REQUIRED).DataType(types).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
  }
};

OP_ADD(HyperMegaKdaFsCore);

static ge::graphStatus HyperMegaKdaFsCoreInferShape(gert::InferShapeContext *context) {
  if (context == nullptr) return ge::GRAPH_FAILED;
  const auto *qShape = context->GetInputShape(0);
  auto *outShape = context->GetOutputShape(0);
  if (qShape == nullptr || outShape == nullptr) return ge::GRAPH_FAILED;
  *outShape = *qShape;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HyperMegaKdaFsCoreInferDataType(gert::InferDataTypeContext *context) {
  if (context == nullptr) return ge::GRAPH_FAILED;
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HyperMegaKdaFsCore)
    .InferShape(HyperMegaKdaFsCoreInferShape)
    .InferDataType(HyperMegaKdaFsCoreInferDataType);

}  // namespace ops
