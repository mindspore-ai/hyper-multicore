/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 */
#include "register/op_def_registry.h"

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
    this->AICore().AddConfig("ascend950", config);
  }

 private:
  void AddInput(const char *name, std::initializer_list<ge::DataType> types) {
    this->Input(name).ParamType(REQUIRED).DataType(types).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
  }
};

OP_ADD(HyperMegaKdaDecode);

}  // namespace ops
