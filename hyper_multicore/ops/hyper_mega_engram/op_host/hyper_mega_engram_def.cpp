/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "register/op_def_registry.h"

namespace ops {
class HyperMegaEngram : public OpDef {
 public:
  explicit HyperMegaEngram(const char *name) : OpDef(name) {
    AddInput("hidden", {ge::DT_BF16, ge::DT_FLOAT16});
    AddInput("kv", {ge::DT_BF16, ge::DT_FLOAT16});
    AddInput("weight", {ge::DT_FLOAT});
    AddOutput("output", {ge::DT_BF16, ge::DT_FLOAT16});
    AddOutput("raw_dot", {ge::DT_FLOAT});
    AddOutput("dot", {ge::DT_FLOAT});
    AddOutput("gate", {ge::DT_FLOAT});
    AddOutput("rstd_x", {ge::DT_FLOAT});
    AddOutput("rstd_k", {ge::DT_FLOAT});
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
OP_ADD(HyperMegaEngram);
}  // namespace ops
