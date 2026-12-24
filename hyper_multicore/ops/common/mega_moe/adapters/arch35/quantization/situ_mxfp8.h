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
#ifndef HYPER_MULTICORE_SITU_MXFP8_H_
#define HYPER_MULTICORE_SITU_MXFP8_H_

// GroupQuant owns the tile, route weighting, dP reduction and BF16 rounding.
// Only the register computation comes from the locked ops-nn group kernels.
#define HMC_MX_SITU_REGISTERS
#include "situ_glu_group/arch35/situ_glu_group_kernel.h"
#include "situ_glu_group_grad/arch35/situ_glu_group_grad_kernel.h"
#undef HMC_MX_SITU_REGISTERS

namespace MulticoreMx::Situ {
using Vec = AscendC::Reg::RegTensor<float>;
using Mask = AscendC::Reg::MaskReg;

__simd_callee__ inline void Forward(Vec& out, Vec& gate, Vec& up, Mask& mask,
                                   float beta, float inverse, float linear, float linearInverse) {
  if (linear > 0.0f) {
    NsSituGluGroup::VFSituComputeVf<true>(out, gate, up, mask, beta, inverse, linear, linearInverse);
  } else {
    NsSituGluGroup::VFSituComputeVf<false>(out, gate, up, mask, beta, inverse, linear, linearInverse);
  }
}

__simd_callee__ inline void Backward(Vec& dg, Vec& du, Vec& gate, Vec& up, Vec& grad, Mask& mask,
                                    float beta, float inverse, float linear, float linearInverse) {
  if (linear > 0.0f) {
    SituGluGroupGradOp::VFSituGradRowVf<true>(dg, du, gate, up, grad, mask, beta, inverse, linear, linearInverse);
  } else {
    SituGluGroupGradOp::VFSituGradRowVf<false>(dg, du, gate, up, grad, mask, beta, inverse, linear, linearInverse);
  }
}
}  // namespace MulticoreMx::Situ
#endif
