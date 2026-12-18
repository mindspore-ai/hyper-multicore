/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "register/op_def_registry.h"

namespace ops {
class HyperMegaEngramGrad : public OpDef {
 public:
  explicit HyperMegaEngramGrad(const char *name) : OpDef(name) {
    AddInput("hidden", {ge::DT_BF16, ge::DT_FLOAT16});
    AddInput("kv", {ge::DT_BF16, ge::DT_FLOAT16});
    AddInput("weight", {ge::DT_FLOAT});
    AddInput("upstream", {ge::DT_BF16, ge::DT_FLOAT16});
    AddInput("raw_dot", {ge::DT_FLOAT});
    AddInput("dot", {ge::DT_FLOAT});
    AddInput("gate", {ge::DT_FLOAT});
    AddInput("rstd_x", {ge::DT_FLOAT});
    AddInput("rstd_k", {ge::DT_FLOAT});
    AddOutput("grad_hidden", {ge::DT_BF16, ge::DT_FLOAT16});
    AddOutput("grad_kv", {ge::DT_FLOAT});
    AddOutput("grad_weight", {ge::DT_FLOAT});
    this->Attr("eps").AttrType(OPTIONAL).Float(1e-6);
    this->Attr("clamp_value").AttrType(OPTIONAL).Float(1e-6);
    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false)
      .PrecisionReduceFlag(false)
      .ExtendCfgInfo("coreType.value", "AiCore")
      .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
    this->AICore().AddConfig("ascend910b", config);
    this->AICore().AddConfig("ascend910_93", config);
  }

 private:
  void AddInput(const char *name, std::initializer_list<ge::DataType> types) {
    this->Input(name).ParamType(REQUIRED).DataTypeList(types).FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
  }

  void AddOutput(const char *name, std::initializer_list<ge::DataType> types) {
    this->Output(name).ParamType(REQUIRED).DataTypeList(types).FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
  }
};
OP_ADD(HyperMegaEngramGrad);
}  // namespace ops
