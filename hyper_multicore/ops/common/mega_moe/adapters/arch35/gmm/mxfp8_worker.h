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
#ifndef HYPER_MULTICORE_MX_GMM_WORKER_H_
#define HYPER_MULTICORE_MX_GMM_WORKER_H_

#include "kernel_operator.h"
#include "common/mega_moe/indexed_projection.h"
#include "common/mega_moe/contracts/mx_replica_edges.h"
#include "common/mega_moe/contracts/mx_gmm_descriptor.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_token_wave.h"
#include "mxfp8_resource_policy.h"
#include "bf16_matrix.h"
#include "common/mega_moe/gmm_logical_workers.h"
#include "common/mega_moe/indexed_matrix.h"
#include "blaze/gemm/block/block_mmad_qgmm_mx.h"
#include "blaze/gemm/kernel/kernel_qgmm_mx.h"

namespace MulticoreMx {

// Routed and shared experts use the same full-K BF16 matrix provider.
__aicore__ static __attribute__((noinline)) void RunBf16Matrix(
    const MulticoreBf16::Problem &problem, MxLayout layout, MxGmmBuffers buffers,
    uint32_t lane, uint32_t cores, uint32_t expert) {
  using ND = asc::te::nd_ext_layout_ptn;
  using DN = asc::te::dn_ext_layout_ptn;
  AscendC::AscendCUtils::SetOverflow(1);
  if (layout == MxLayout::TN) {
    MulticoreBf16::RunStandardGmm<DN, ND, float>(
        problem, buffers.x, buffers.w, buffers.y, lane, cores, expert);
  } else if (layout == MxLayout::NT) {
    MulticoreBf16::RunStandardGmm<ND, DN>(problem, buffers.x, buffers.w, buffers.y, lane, cores, expert);
  } else {
    MulticoreBf16::RunStandardGmm<ND, ND>(problem, buffers.x, buffers.w, buffers.y, lane, cores, expert);
  }
}

template <class LayoutA, class LayoutB, class Output>
struct MxGmmMath {
  using RowMajor = asc::te::nd_ext_layout_ptn;
  using Policy = Blaze::Gemm::GroupedMatmulWithScaleMx<0, false, Blaze::Gemm::KernelGroupedMmadWithScaleMx>;
  using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, fp8_e4m3fn_t, LayoutA, fp8_e4m3fn_t, LayoutB,
                                Output, RowMajor, float, RowMajor>;
  using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
  using MxKernel = Blaze::Gemm::Kernel::GemmUniversal<Shape, Mmad, Blaze::Epilogue::Block::BlockEpilogueEmpty,
                                        Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit>;

  __aicore__ static inline typename MxKernel::Params Params(const MxGmmDescriptor &r, MxGmmBuffers buffers) {
    const auto resource = SelectMxGmmResources(r);
    if (resource.l1_bytes > 524288) AscendC::Trap();
    typename MxKernel::GMMTiling t{1, r.m, r.n, r.k, r.base_m, r.base_n, r.base_k,
        r.k_al1, r.k_bl1, resource.scale_k, resource.scale_k, 0, static_cast<uint8_t>(r.db_l0c),
        resource.stages, static_cast<int8_t>(r.layout == static_cast<uint32_t>(MxLayout::TN) ? 2 : 0), 0, 1};
    return {{r.m, r.n, r.k, 1}, {buffers.x, buffers.w, buffers.y, nullptr, buffers.x_scale, buffers.w_scale},
            {}, nullptr, t};
  }

  struct Mapping {
    uint32_t expert;
    __aicore__ inline uint32_t operator()(uint32_t lane, uint32_t cores, uint64_t blocks) const {
      return Mmad::TRANS_A ? MulticoreGmm::RotateLogicalCube(lane, expert, blocks, cores) : lane;
    }
  };
};

// Compile each unbatched matrix specialization once for all task queues.
template <class LayoutA, class LayoutB, class Output>
__aicore__ static __attribute__((noinline)) void ExecuteMxGmmMatrix(
    const MxGmmDescriptor& r, GM_ADDR x, GM_ADDR w, GM_ADDR xs, GM_ADDR ws, GM_ADDR y) {
  using Math = MxGmmMath<LayoutA, LayoutB, Output>;
  AscendC::TPipe pipe;
  typename Math::MxKernel kernel;
  const uint32_t expert = r.group_list_offset / sizeof(int64_t);
  kernel.RunSingleProblem(Math::Params(r, {x, w, xs, ws, y}), r.cube_index, r.cube_count,
                          typename Math::Mapping{expert});
}

template <class LayoutB>
class MxGmmWaveBatch {
  using Math = MxGmmMath<asc::te::nd_ext_layout_ptn, LayoutB, bfloat16_t>;

 public:
  __aicore__ MxGmmWaveBatch() = default;
  MxGmmWaveBatch(const MxGmmWaveBatch &) = delete;
  MxGmmWaveBatch &operator=(const MxGmmWaveBatch &) = delete;
  __aicore__ inline ~MxGmmWaveBatch() { Finish(); }

  // Full M waves of the same stage have the same Blaze tiling.
  __aicore__ inline void BeginWave(uint32_t stage) {
    if (pipeline_ == nullptr) {
      pipeline_ = new (storage_) Pipeline;
    } else if (stage != stage_) {
      // A different K can move the L1 scale windows and change buffer ownership.
      // Drain the old layout before reinitializing tiling on the same Blaze kernel.
      AscendC::PipeBarrier<PIPE_ALL>();
      pipeline_->started = false;
    }
    stage_ = stage;
  }

  __aicore__ inline void Run(const MxGmmDescriptor &r, MxGmmBuffers buffers) {
    const auto params = Math::Params(r, buffers);
    if (pipeline_->started) {
      pipeline_->kernel.RunNextSingleProblem(params, r.cube_index, r.cube_count, typename Math::Mapping{0}, true);
    } else {
      pipeline_->kernel.RunSingleProblem(params, r.cube_index, r.cube_count, typename Math::Mapping{0}, true);
      pipeline_->started = true;
    }
  }

  // Give back the Cube resources before another GMM creates its own pipeline.
  __aicore__ inline void Finish() {
    if (pipeline_ != nullptr) {
      pipeline_->~Pipeline();
      pipeline_ = nullptr;
    }
  }

 private:
  struct Pipeline {
    __aicore__ static inline void *operator new(size_t, void *storage) { return storage; }

    AscendC::TPipe pipe;
    typename Math::MxKernel kernel;
    bool started = false;
  };

  alignas(Pipeline) uint8_t storage_[sizeof(Pipeline)];
  Pipeline *pipeline_ = nullptr;
  uint32_t stage_ = 0;
};

template <class Output>
__aicore__ inline void ExecuteMxGmmLayout(const MxGmmDescriptor& r, GM_ADDR x, GM_ADDR w,
                                        GM_ADDR xs, GM_ADDR ws, GM_ADDR y) {
  if (r.layout == static_cast<uint32_t>(MxLayout::NN)) {
    ExecuteMxGmmMatrix<asc::te::nd_ext_layout_ptn, asc::te::nd_ext_layout_ptn, Output>(r, x, w, xs, ws, y);
  } else if (r.layout == static_cast<uint32_t>(MxLayout::NT)) {
    ExecuteMxGmmMatrix<asc::te::nd_ext_layout_ptn, asc::te::dn_ext_layout_ptn, Output>(r, x, w, xs, ws, y);
  } else {
    ExecuteMxGmmMatrix<asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn, Output>(r, x, w, xs, ws, y);
  }
}

__aicore__ inline void RunBf16Projection(const MxGmmDescriptor &r, MxGmmBuffers buffers) {
  const auto layout = static_cast<MxLayout>(r.layout);
  if ((layout == MxLayout::TN) != (r.output_dtype == static_cast<uint32_t>(MxOutput::FP32))) AscendC::Trap();
  if (r.m && r.k) {
    RunBf16Matrix({r.m, r.n, r.k, 0, 0, 0}, layout, buffers,
                  r.cube_index, r.cube_count, r.group_list_offset / sizeof(int64_t));
  } else if (layout == MxLayout::TN && !(r.flags & MX_GMM_PREZEROED_OUTPUT)) {
    ZeroMxWeightGradient(r, buffers.y);
  }
}

__aicore__ inline void ExecuteMxGmm(const MxGmmDescriptor& r, GM_ADDR x, GM_ADDR w,
                                   GM_ADDR xs, GM_ADDR ws, GM_ADDR y) {
  if (r.m == 0 || r.k == 0) {
    if (r.layout == static_cast<uint32_t>(MxLayout::TN) && !(r.flags & MX_GMM_PREZEROED_OUTPUT)) {
      ZeroMxWeightGradient(r, y);
    }
    return;
  }
  if (r.output_dtype == static_cast<uint32_t>(MxOutput::BF16)) {
    ExecuteMxGmmLayout<bfloat16_t>(r, x, w, xs, ws, y);
  } else {
    ExecuteMxGmmLayout<float>(r, x, w, xs, ws, y);
  }
}

}  // namespace MulticoreMx

namespace MulticoreRuntime::Arch35 {
struct DenseProjection {
  __aicore__ static inline void Run(const MulticoreMx::MxGmmDescriptor &r, MulticoreMx::MxGmmBuffers buffers) {
    MulticoreMx::RunBf16Projection(r, buffers);
  }
};
struct ScaledProjection {
  __aicore__ static inline void Run(const MulticoreMx::MxGmmDescriptor &r, MulticoreMx::MxGmmBuffers b) {
    MulticoreMx::ExecuteMxGmm(r, b.x, b.w, b.x_scale, b.w_scale, b.y);
  }
};
template <bool Backward>
using WaveBatch = MulticoreMx::MxGmmWaveBatch<AscendC::Std::conditional_t<
    Backward, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>>;
}  // namespace MulticoreRuntime::Arch35

#include "common/mega_moe/indexed_gmm.h"
#endif
