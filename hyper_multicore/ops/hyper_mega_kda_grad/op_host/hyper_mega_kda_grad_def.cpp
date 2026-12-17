/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops {

class HyperMegaKdaGrad : public OpDef {
 public:
  explicit HyperMegaKdaGrad(const char *name) : OpDef(name) {
    AddInput("d_o_normed", {ge::DT_BF16});
    AddInput("q_in", {ge::DT_BF16});
    AddInput("k_in", {ge::DT_BF16});
    AddInput("v_in", {ge::DT_BF16});
    AddInput("g_in", {ge::DT_BF16});
    AddInput("beta_in", {ge::DT_BF16});
    AddInput("g_out", {ge::DT_BF16});
    AddInput("w_conv_q", {ge::DT_BF16});
    AddInput("w_conv_k", {ge::DT_BF16});
    AddInput("w_conv_v", {ge::DT_BF16});
    AddInput("a_log", {ge::DT_FLOAT});
    AddInput("dt_bias", {ge::DT_FLOAT});
    AddInput("o_norm_weight", {ge::DT_BF16});
    AddInput("bwd_cache", {ge::DT_UINT8});
    AddInput("comm_send_buf", {ge::DT_UINT8});
    AddInput("comm_recv_buf", {ge::DT_UINT8});
    AddInput("all_event_counters", {ge::DT_INT32});
    AddInput("varlen_meta", {ge::DT_INT32});
    AddInput("runtime_config", {ge::DT_UINT8});
    AddInput("diagnostic_buffer", {ge::DT_INT32});
    AddInput("local_events", {ge::DT_INT32});

    AddOutput("d_q_in", {ge::DT_BF16});
    AddOutput("d_k_in", {ge::DT_BF16});
    AddOutput("d_v_in", {ge::DT_BF16});
    AddOutput("d_g_in", {ge::DT_BF16});
    AddOutput("d_beta_in", {ge::DT_BF16});
    AddOutput("d_g_out", {ge::DT_BF16});
    AddOutput("d_w_conv", {ge::DT_FLOAT});
    AddOutput("d_a_log", {ge::DT_FLOAT});
    AddOutput("d_dt_bias", {ge::DT_FLOAT});
    AddOutput("d_o_norm_weight", {ge::DT_FLOAT});

    this->Attr("num_heads").AttrType(OPTIONAL).Int(16);
    this->Attr("head_dim").AttrType(OPTIONAL).Int(128);
    this->Attr("chunk_size").AttrType(OPTIONAL).Int(64);
    this->Attr("cp_size").AttrType(OPTIONAL).Int(1);
    this->Attr("cp_rank").AttrType(OPTIONAL).Int(0);
    this->Attr("cp_mode").AttrType(OPTIONAL).Int(0);
    this->Attr("has_lower_bound").AttrType(OPTIONAL).Bool(true);
    this->Attr("lower_bound").AttrType(OPTIONAL).Float(-5.0f);
    this->Attr("norm_eps").AttrType(OPTIONAL).Float(1e-6f);
    this->Attr("scale").AttrType(OPTIONAL).Float(0.0883883476f);
    this->Attr("has_varlen").AttrType(OPTIONAL).Bool(false);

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
  void AddOutput(const char *name, std::initializer_list<ge::DataType> types) {
    this->Output(name).ParamType(REQUIRED).DataType(types).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
  }
};

OP_ADD(HyperMegaKdaGrad);


static ge::graphStatus HyperMegaKdaGradInferShape(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  constexpr size_t kCopyPairs[9][2] = {
      {0, 1},   // d_q_in <- q_in
      {1, 2},   // d_k_in <- k_in
      {2, 3},   // d_v_in <- v_in
      {3, 4},   // d_g_in <- g_in
      {4, 5},   // d_beta_in <- beta_in
      {5, 6},   // d_g_out <- g_out
      {7, 10},  // d_a_log <- a_log
      {8, 11},  // d_dt_bias <- dt_bias
      {9, 12},  // d_o_norm_weight <- o_norm_weight
  };
  for (const auto &pair : kCopyPairs) {
    const auto *inShape = context->GetInputShape(pair[1]);
    auto *outShape = context->GetOutputShape(pair[0]);
    if (inShape == nullptr || outShape == nullptr) {
      return ge::GRAPH_FAILED;
    }
    // The six activation gradients are token matrices, including for [1, S, D] inputs.
    if (pair[0] < 6U) {
      const auto rank = inShape->GetDimNum();
      if (rank != 2U && !(rank == 3U && inShape->GetDim(0) == 1)) {
        return ge::GRAPH_FAILED;
      }
      outShape->SetDimNum(2U);
      outShape->SetDim(0, inShape->GetDim(rank - 2U));
      outShape->SetDim(1, inShape->GetDim(rank - 1U));
    } else {
      *outShape = *inShape;
    }
  }
  const auto *wConvQ = context->GetInputShape(7);
  auto *dWConv = context->GetOutputShape(6);
  if (wConvQ == nullptr || dWConv == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (wConvQ->GetDimNum() == 2U) {
    dWConv->SetDimNum(3U);
    dWConv->SetDim(0, 3);
    dWConv->SetDim(1, wConvQ->GetDim(0));
    dWConv->SetDim(2, wConvQ->GetDim(1));
  } else if (wConvQ->GetDimNum() == 1U && wConvQ->GetDim(0) > 0 && (wConvQ->GetDim(0) % 4) == 0) {
    dWConv->SetDimNum(3U);
    dWConv->SetDim(0, 3);
    dWConv->SetDim(1, wConvQ->GetDim(0) / 4);
    dWConv->SetDim(2, 4);
  } else {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HyperMegaKdaGradInferDataType(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  for (size_t idx = 0U; idx < 6U; ++idx) {
    context->SetOutputDataType(idx, ge::DT_BF16);
  }
  for (size_t idx = 6U; idx < 10U; ++idx) {
    context->SetOutputDataType(idx, ge::DT_FLOAT);
  }
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(HyperMegaKdaGrad)
    .InferShape(HyperMegaKdaGradInferShape)
    .InferDataType(HyperMegaKdaGradInferDataType);

}  // namespace ops
