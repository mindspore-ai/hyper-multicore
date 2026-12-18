/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "register/op_impl_registry.h"
#include "../../hyper_mega_engram/op_host/hyper_mega_engram_tiling_common.h"

namespace optiling {
namespace {
ge::graphStatus TilingFunc(gert::TilingContext *context) {
  return ConfigureEngramTiling(context);
}

struct HyperMegaEngramGradCompileInfo {};
ge::graphStatus Parse(gert::TilingParseContext *context) {
  return context == nullptr ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(HyperMegaEngramGrad).Tiling(TilingFunc).TilingParse<HyperMegaEngramGradCompileInfo>(Parse);
}  // namespace optiling
