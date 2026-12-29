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

class HyperMegaKdaDecode : public OpDef {
 public:
  explicit HyperMegaKdaDecode(const char *name) : OpDef(name) {
    AddInput("q_new", {ge::DT_BF16});
    AddInput("k_new", {ge::DT_BF16});
    AddInput("v_new", {ge::DT_BF16});
    AddInput("fb_new", {ge::DT_BF16});
    AddInput("beta_new", {ge::DT_BF16});
    AddInput("g_new", {ge::DT_BF16});
    AddInput("w_conv_q", {ge::DT_BF16});
    AddInput("w_conv_k", {ge::DT_BF16});
    AddInput("w_conv_v", {ge::DT_BF16});
    AddInput("a_log", {ge::DT_FLOAT});
    AddInput("dt_bias", {ge::DT_FLOAT});
    AddInput("o_norm_weight", {ge::DT_BF16});
    AddInput("h_pool", {ge::DT_FLOAT});
    AddInput("tail_qkv", {ge::DT_BF16});
    AddInput("chunk_cache", {ge::DT_FLOAT});
    AddInput("slot_indices", {ge::DT_INT32});
    AddInput("chunk_pos", {ge::DT_INT32});
    AddInput("token_offsets", {ge::DT_INT32});
    AddInput("runtime_config", {ge::DT_UINT8});
    AddInput("diagnostic_buffer", {ge::DT_INT32});
    AddInput("local_events", {ge::DT_INT32});

    this->Output("o_normed_out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});

    this->Attr("num_heads").AttrType(OPTIONAL).Int(32);
    this->Attr("head_dim").AttrType(OPTIONAL).Int(128);
    this->Attr("has_lower_bound").AttrType(OPTIONAL).Bool(true);
    this->Attr("lower_bound").AttrType(OPTIONAL).Float(-5.0f);
    this->Attr("norm_eps").AttrType(OPTIONAL).Float(1e-6f);
    this->Attr("scale").AttrType(OPTIONAL).Float(0.0883883476f);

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

OP_ADD(HyperMegaKdaDecode);


static ge::graphStatus HyperMegaKdaDecodeInferShape(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto *qShape = context->GetInputShape(0);
  auto *outShape = context->GetOutputShape(0);
  if (qShape == nullptr || outShape == nullptr || qShape->GetDimNum() < 2U) {
    return ge::GRAPH_FAILED;
  }
  *outShape = *qShape;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HyperMegaKdaDecodeInferDataType(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(HyperMegaKdaDecode)
    .InferShape(HyperMegaKdaDecodeInferShape)
    .InferDataType(HyperMegaKdaDecodeInferDataType);

}  // namespace ops
