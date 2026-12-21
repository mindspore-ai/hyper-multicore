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
// Task binding only; numerical blocks and their tile loop are upstream Blaze.
#pragma once
#include "blaze/gemm/kernel/kernel_grouped_matmul.h"
#include "common/mega_moe/gmm_logical_workers.h"
#include "bf16_problem.h"

namespace MulticoreBf16 {
template <class LayoutA, class LayoutB, class Output = bfloat16_t>
__aicore__ inline void RunStandardGmm(const Problem& p, GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                     uint32_t lane, uint32_t cores, uint32_t expert) {
  using Blaze::Gemm::KernelGroupedMmadNoQuant;
  using Blaze::Gemm::MatmulMultiBlockBasic;
  using Blaze::Gemm::MatmulOutputMode;
  namespace Block = Blaze::Gemm::Block;
  using Row = asc::te::nd_ext_layout_ptn;
  using Policy = MatmulMultiBlockBasic<0, 0, KernelGroupedMmadNoQuant, 0, MatmulOutputMode::OVERWRITE>;
  using Mmad = Block::BlockMmad<Policy, bfloat16_t, LayoutA, bfloat16_t, LayoutB,
                               Output, Row, float, Row>;
  using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
  using Kernel = Blaze::Gemm::Kernel::GemmUniversal<Shape, Mmad, Blaze::Epilogue::Block::BlockEpilogueEmpty,
                                       Block::BlockSchedulerGmmNoQuant>;
  // Basic arch35 tiling: BM/BN/BK=256/256/64, stepKa/stepKb=4.
  typename Mmad::Params mm{a, b, c, nullptr, nullptr, nullptr,
      256, 256, 256, 256, 256, 64, 2, 1, nullptr, 0};
  const auto tail = SplitTail(p.m, p.n, 256, 256, cores);
  typename Block::BlockSchedulerGmmNoQuant::Params schedule{
      256, 256, tail.m, tail.n, 1, 1, -1, 1, static_cast<int64_t>(p.m),
      true, true, true, Mmad::TRANS_B, false, sizeof(bfloat16_t)};
  typename Kernel::Params params{{p.m, p.n, p.k, 1}, mm, {}, schedule,
                                 {1, -1, 0, 1, 1, 1, 0, 0}};
  struct Mapping {
    uint32_t expert;
    __aicore__ inline uint32_t operator()(uint32_t lane, uint32_t cores, uint64_t blocks) const {
      return Mmad::TRANS_A ? MulticoreGmm::RotateLogicalCube(lane, expert, blocks, cores) : lane;
    }
  };
  AscendC::TPipe pipe;
  Kernel kernel;
  kernel.RunSingleProblem(params, lane, cores, Mapping{expert});
  AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace MulticoreBf16
