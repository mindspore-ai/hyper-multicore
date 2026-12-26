// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "../../common/mega_moe/op_host/mxfp8_schema.h"
namespace ops {
class HyperMegaMoeMxfp8Grad : public MegaMoeMxfp8Schema { public: using MegaMoeMxfp8Schema::MegaMoeMxfp8Schema; };
OP_ADD(HyperMegaMoeMxfp8Grad);
IMPL_OP_INFERSHAPE(HyperMegaMoeMxfp8Grad).InferShape(mega_moe_mxfp8_detail::InferShape)
    .InferDataType(mega_moe_mxfp8_detail::InferType);
}  // namespace ops
