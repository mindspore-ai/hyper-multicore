/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops {

class HyperMegaKdaGrad : public OpDef {
 public:
  explicit HyperMegaKdaGrad(const char *name) : OpDef(name) {
    AddReq("d_out", {ge::DT_BF16});               // 0
    AddReq("q_in", {ge::DT_BF16});                // 1
    AddReq("k_in", {ge::DT_BF16});                // 2
    AddReq("v_in", {ge::DT_BF16});                // 3
    AddReq("g_in", {ge::DT_BF16});                // 4
    AddReq("beta_in", {ge::DT_BF16});             // 5
    AddReq("g_out", {ge::DT_BF16});               // 6
    AddReq("w_conv_q", {ge::DT_BF16});            // 7
    AddReq("w_conv_k", {ge::DT_BF16});            // 8
    AddReq("w_conv_v", {ge::DT_BF16});            // 9
    AddReq("a_log", {ge::DT_FLOAT});              // 10
    AddReq("dt_bias", {ge::DT_FLOAT});            // 11
    AddReq("o_norm_weight", {ge::DT_BF16});       // 12
    AddReq("cu_seqlens", {ge::DT_INT64});         // 13
    AddReq("chunk_indices", {ge::DT_INT64});      // 14
    AddReq("kda_tiling_table", {ge::DT_UINT8});   // 15
    AddReq("runtime_config", {ge::DT_UINT8});     // 16
    AddReq("all_event_counters", {ge::DT_INT32}); // 17
    AddReq("diagnostic_buffer", {ge::DT_INT32});  // 18
    AddReq("bwd_cache", {ge::DT_UINT8});          // 19
    AddReq("dht", {ge::DT_BF16});                 // 20 (matches P5 DT=bfloat16_t)
    AddReq("dh0_out", {ge::DT_BF16});             // 21
    AddReq("comm_send_buf", {ge::DT_UINT8});      // 22
    AddReq("comm_recv_buf", {ge::DT_UINT8});      // 23
    AddReq("hidden_states", {ge::DT_BF16});       // 24
    AddReq("w_g_proj", {ge::DT_BF16});            // 25
    AddReq("d_y_o", {ge::DT_BF16});               // 26
    AddReq("o_core_in", {ge::DT_BF16});           // 27

    AddOut("d_q_in", {ge::DT_BF16});              // 26 (out 0)
    AddOut("d_k_in", {ge::DT_BF16});              // 25 (out 1)
    AddOut("d_v_in", {ge::DT_BF16});              // 26 (out 2)
    AddOut("d_g_in", {ge::DT_BF16});              // 27 (out 3)
    AddOut("d_beta_in", {ge::DT_BF16});           // 28 (out 4)
    AddOut("d_g_out", {ge::DT_BF16});             // 29 (out 5)
    AddOut("d_w_conv_q", {ge::DT_FLOAT});         // 30 (out 6)
    AddOut("d_w_conv_k", {ge::DT_FLOAT});         // 31 (out 7)
    AddOut("d_w_conv_v", {ge::DT_FLOAT});         // 32 (out 8)
    AddOut("d_a_log", {ge::DT_FLOAT});            // 33 (out 9)
    AddOut("d_dt_bias", {ge::DT_FLOAT});          // 34 (out 10)
    AddOut("d_o_norm_weight", {ge::DT_FLOAT});    // 37 (out 11)
    AddOut("d_x_g", {ge::DT_BF16});               // 40 (out 12)
    AddOut("d_w_g", {ge::DT_BF16});               // 41 (out 13)
    AddOut("d_w_o", {ge::DT_BF16});               // 42 (out 14)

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
  void AddOut(const char *name, std::initializer_list<ge::DataType> types) {
    this->Output(name)
        .ParamType(REQUIRED)
        .DataType(types)
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
  }
};

OP_ADD(HyperMegaKdaGrad);

static ge::graphStatus InferShapeHyperMegaKdaGrad(gert::InferShapeContext *context) {
  if (context == nullptr) return ge::GRAPH_FAILED;
  const int inIdx[14] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 24, 25};
  for (int i = 0; i < 14; ++i) {
    const auto *src = context->GetInputShape(inIdx[i]);
    auto *dst = context->GetOutputShape(i);
    if (src == nullptr || dst == nullptr) return ge::GRAPH_FAILED;
    *dst = *src;
  }
  const auto *dyO = context->GetInputShape(26);
  const auto *oCore = context->GetInputShape(27);
  auto *dwo = context->GetOutputShape(14);
  if (dyO == nullptr || oCore == nullptr || dwo == nullptr) return ge::GRAPH_FAILED;
  if (dyO->GetDimNum() == 2 && oCore->GetDimNum() == 2) {
    dwo->SetDimNum(2);
    dwo->SetDim(0, dyO->GetDim(1));
    dwo->SetDim(1, oCore->GetDim(1));
  } else {
    *dwo = *dyO;
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeHyperMegaKdaGrad(gert::InferDataTypeContext *context) {
  if (context == nullptr) return ge::GRAPH_FAILED;
  for (int i = 0; i < 6; ++i) context->SetOutputDataType(i, ge::DT_BF16);
  for (int i = 6; i < 12; ++i) context->SetOutputDataType(i, ge::DT_FLOAT);
  context->SetOutputDataType(12, ge::DT_BF16);
  context->SetOutputDataType(13, ge::DT_BF16);
  context->SetOutputDataType(14, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HyperMegaKdaGrad)
    .InferShape(InferShapeHyperMegaKdaGrad)
    .InferDataType(InferDataTypeHyperMegaKdaGrad);

}  // namespace ops
