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

class HyperMegaKda : public OpDef {
 public:
  explicit HyperMegaKda(const char *name) : OpDef(name) {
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
    AddInput("comm_send_buf", {ge::DT_UINT8});
    AddInput("comm_recv_buf", {ge::DT_UINT8});
    AddInput("runtime_config", {ge::DT_UINT8});
    AddInput("all_event_counters", {ge::DT_INT32});
    AddInput("diagnostic_buffer", {ge::DT_INT32});
    AddInput("bwd_cache", {ge::DT_UINT8});
    AddInput("varlen_meta", {ge::DT_INT32});
    AddInput("local_events", {ge::DT_INT32});

    for (const char *input : {"hidden", "wfa", "wfb", "wbeta", "wg", "fa_tmp"}) {
      this->Input(input).ParamType(OPTIONAL).DataType({ge::DT_BF16})
          .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    }

    this->Output("out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});

    this->Attr("num_heads").AttrType(OPTIONAL).Int(16);
    this->Attr("head_dim").AttrType(OPTIONAL).Int(128);
    this->Attr("chunk_size").AttrType(OPTIONAL).Int(64);
    this->Attr("cp_size").AttrType(OPTIONAL).Int(1);
    this->Attr("cp_rank").AttrType(OPTIONAL).Int(0);
    this->Attr("head_groups").AttrType(OPTIONAL).Int(2);
    this->Attr("num_segs").AttrType(OPTIONAL).Int(1);
    this->Attr("has_lower_bound").AttrType(OPTIONAL).Bool(true);
    this->Attr("lower_bound").AttrType(OPTIONAL).Float(-5.0f);
    this->Attr("norm_eps").AttrType(OPTIONAL).Float(1e-6f);
    this->Attr("scale").AttrType(OPTIONAL).Float(0.0883883476f);
    this->Attr("cp_mode").AttrType(OPTIONAL).Int(0);
    this->Attr("save_for_bwd").AttrType(OPTIONAL).Bool(false);
    this->Attr("has_varlen").AttrType(OPTIONAL).Bool(false);

    this->Attr("prefix_replay").AttrType(OPTIONAL).Bool(false);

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

OP_ADD(HyperMegaKda);

static ge::graphStatus HyperMegaKdaInferShape(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto *qShape = context->GetInputShape(0);
  auto *outShape = context->GetOutputShape(0);
  if (qShape == nullptr || outShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const size_t rank = qShape->GetDimNum();
  if (rank != 2U && !(rank == 3U && qShape->GetDim(0) == 1)) {
    return ge::GRAPH_FAILED;
  }
  *outShape = *qShape;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HyperMegaKdaInferDataType(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(HyperMegaKda)
    .InferShape(HyperMegaKdaInferShape)
    .InferDataType(HyperMegaKdaInferDataType);

}  // namespace ops
