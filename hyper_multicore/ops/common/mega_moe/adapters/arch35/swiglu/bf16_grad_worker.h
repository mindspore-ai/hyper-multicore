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
#pragma once
#include "bf16_grad_tiling.h"
#include "swi_glu_grad/arch35/swi_glu_grad_regbase_tiling.h"
#include "swi_glu_grad/arch35/swi_glu_grad_move_align.h"
namespace MulticoreBf16 {
__aicore__ inline void ExecuteSwiGluGrad(GM_ADDR grad, GM_ADDR x, GM_ADDR out,
                                        int64_t rows, int64_t columns) {
  const auto tiling = MakeSwiGluGradTiling<GluBaseTilingData>(rows, columns);
  AscendC::TPipe pipe;
  SwiGluGrad::SwiGluGradMoveAlignKernel<bfloat16_t> kernel(pipe);
  kernel.Init(grad, x, out, tiling, 0);
  kernel.Process();
  AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace MulticoreBf16
