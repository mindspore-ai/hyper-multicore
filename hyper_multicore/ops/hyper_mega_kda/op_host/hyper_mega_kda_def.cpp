/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops {

class HyperMegaKda : public OpDef {
 public:
  explicit HyperMegaKda(const char *name) : OpDef(name) {
    AddReq("q_in", {ge::DT_BF16});              // 0
    AddReq("k_in", {ge::DT_BF16});              // 1
    AddReq("v_in", {ge::DT_BF16});              // 2
    AddReq("g_in", {ge::DT_BF16});              // 3
    AddReq("beta_in", {ge::DT_BF16});           // 4
    AddReq("g_out", {ge::DT_BF16});             // 5
    AddReq("w_conv_q", {ge::DT_BF16});          // 6
    AddReq("w_conv_k", {ge::DT_BF16});          // 7
    AddReq("w_conv_v", {ge::DT_BF16});          // 8
    AddReq("a_log", {ge::DT_FLOAT});            // 9
    AddReq("dt_bias", {ge::DT_FLOAT});          // 10
    AddReq("o_norm_weight", {ge::DT_BF16});     // 11
    AddReq("cu_seqlens", {ge::DT_INT64});       // 12
    AddReq("chunk_indices", {ge::DT_INT64});    // 13
    AddReq("kda_tiling_table", {ge::DT_UINT8}); // 14
    AddReq("runtime_config", {ge::DT_UINT8});   // 15
    AddReq("all_event_counters", {ge::DT_INT32}); // 16
    AddReq("diagnostic_buffer", {ge::DT_INT32});  // 17
    AddReq("bwd_cache", {ge::DT_UINT8});        // 18
    AddReq("initial_state", {ge::DT_FLOAT});    // 19
    AddReq("conv_state", {ge::DT_BF16});        // 20
    AddReq("final_state_out", {ge::DT_FLOAT});  // 21
    AddReq("final_conv_out", {ge::DT_BF16});    // 22
    AddReq("comm_send_buf", {ge::DT_UINT8});    // 23
    AddReq("comm_recv_buf", {ge::DT_UINT8});    // 24
    AddReq("hidden_states", {ge::DT_BF16});     // 25
    AddReq("w_g_proj", {ge::DT_BF16});          // 26

    this->Output("out")                         // 27
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});

    this->Attr("num_cube_cores").AttrType(REQUIRED).Int();
    this->Attr("num_heads").AttrType(REQUIRED).Int();
    this->Attr("seq_len").AttrType(REQUIRED).Int();
    this->Attr("total_chunks").AttrType(REQUIRED).Int();
    this->Attr("save_mode").AttrType(REQUIRED).Int();
    this->Attr("seq_num").AttrType(REQUIRED).Int();
    this->Attr("cp_size").AttrType(REQUIRED).Int();
    this->Attr("cp_rank").AttrType(REQUIRED).Int();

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
  void AddReq(const char *name, std::initializer_list<ge::DataType> types) {
    this->Input(name)
        .ParamType(REQUIRED)
        .DataType(types)
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
  }
};

OP_ADD(HyperMegaKda);

static ge::graphStatus InferShapeHyperMegaKda(gert::InferShapeContext *context) {
  if (context == nullptr) return ge::GRAPH_FAILED;
  const auto *qShape = context->GetInputShape(0);
  auto *outShape = context->GetOutputShape(0);
  if (qShape == nullptr || outShape == nullptr) return ge::GRAPH_FAILED;
  *outShape = *qShape;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeHyperMegaKda(gert::InferDataTypeContext *context) {
  if (context == nullptr) return ge::GRAPH_FAILED;
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HyperMegaKda)
    .InferShape(InferShapeHyperMegaKda)
    .InferDataType(InferDataTypeHyperMegaKda);

}  // namespace ops
