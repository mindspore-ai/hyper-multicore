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
#include "common/mega_moe/contracts/mx_replica_edges.h"
#include "common/mega_moe/contracts/mx_gmm_descriptor.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_token_wave.h"
#include "mxfp8_resource_policy.h"
#include "bf16_matrix.h"
#include "common/mega_moe/gmm_logical_workers.h"
#include "common/mega_moe/adapters/arch35/mx_matrix.h"
#include "blaze/gemm/block/block_mmad_qgmm_mx.h"
#include "blaze/gemm/kernel/kernel_qgmm_mx.h"

namespace MulticoreMx {

struct MxGmmBuffers {
  GM_ADDR x;
  GM_ADDR w;
  GM_ADDR x_scale;
  GM_ADDR w_scale;
  GM_ADDR y;
};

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

__aicore__ inline void ZeroMxWeightGradient(const MxGmmDescriptor& r, GM_ADDR y) {
  const uint64_t words = static_cast<uint64_t>(r.m) * r.n *
      (r.output_dtype == static_cast<uint32_t>(MxOutput::BF16) ? 2 : 4) / sizeof(uint32_t);
  ZeroMxMatrix(y, words, r.cube_index, r.cube_count);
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

// The task caller supplies current physical storage; descriptors never retain pointers.
__aicore__ inline MxGmmDescriptor LoadMxGmmDescriptor(const __gm__ MxGmmDescriptor* source) {
  MxGmmDescriptor r;
  r.magic = source->magic;
  r.version = source->version;
  r.size = source->size;
  r.layout = source->layout;
  r.flags = source->flags;
  r.x_scale_position = source->x_scale_position;
  r.w_scale_position = source->w_scale_position;
  r.cube_index = source->cube_index;
  r.cube_count = source->cube_count;
  r.m = source->m;
  r.n = source->n;
  r.k = source->k;
  r.base_m = source->base_m;
  r.base_n = source->base_n;
  r.base_k = source->base_k;
  r.k_al1 = source->k_al1;
  r.k_bl1 = source->k_bl1;
  r.scale_k = source->scale_k;
  r.db_l0c = source->db_l0c;
  r.output_dtype = source->output_dtype;
  r.x_offset = source->x_offset;
  r.w_offset = source->w_offset;
  r.y_offset = source->y_offset;
  r.x_scale_offset = source->x_scale_offset;
  r.w_scale_offset = source->w_scale_offset;
  r.group_list_offset = source->group_list_offset;
  return r;
}

template <class Task>
__aicore__ inline MxGmmBuffers GetMxGmmBuffers(const Task& task, const MxGmmDescriptor& r, GM_ADDR* inputs) {
  return {inputs[task.inputs[0].input_position] + r.x_offset,
          inputs[task.inputs[1].input_position] + r.w_offset,
          inputs[r.x_scale_position] + r.x_scale_offset,
          inputs[r.w_scale_position] + r.w_scale_offset,
          inputs[task.outputs[0].input_position] + r.y_offset};
}

template <class Task>
__aicore__ inline MxGmmDescriptor LoadMxGmmTask(const Task& task, GM_ADDR* inputs,
                                               const __gm__ MxLaunchDescriptor* launch) {
  CheckMxRange(static_cast<uint64_t>(task.extra_value_0) * sizeof(MxGmmDescriptor),
               sizeof(MxGmmDescriptor), launch->buffer_bytes[task.inputs[3].input_position]);
  auto table = reinterpret_cast<__gm__ MxGmmDescriptor*>(inputs[task.inputs[3].input_position]);
  MxGmmDescriptor r = LoadMxGmmDescriptor(table + task.extra_value_0);
  if (!IsMxGmmDescriptorValid(r, launch->version == MX_REPLICA_VERSION || launch->replica_operands) ||
      r.x_scale_position >= launch->buffer_count || r.w_scale_position >= launch->buffer_count) {
    AscendC::Trap();
  }
  return r;
}

template <class Task>
__aicore__ inline void CheckMxGmmBuffers(const Task& task, const MxGmmDescriptor& r,
                                         const __gm__ MxLaunchDescriptor* launch) {
  const uint64_t m = r.m, n = r.n, k = r.k;
  const uint64_t output_bytes = r.output_dtype == static_cast<uint32_t>(MxOutput::BF16) ? 2 : 4;
  if (launch->magic == INDEXED_BF16_MAGIC) {
    CheckMxRange(r.x_offset, 2 * m * k, launch->buffer_bytes[task.inputs[0].input_position]);
    CheckMxRange(r.w_offset, 2 * n * k, launch->buffer_bytes[task.inputs[1].input_position]);
    CheckMxRange(r.y_offset, m * n * output_bytes, launch->buffer_bytes[task.outputs[0].input_position]);
    return;
  }
  CheckMxRange(r.x_offset, m * k, launch->buffer_bytes[task.inputs[0].input_position]);
  CheckMxRange(r.w_offset, n * k, launch->buffer_bytes[task.inputs[1].input_position]);
  CheckMxRange(r.y_offset, m * n * output_bytes, launch->buffer_bytes[task.outputs[0].input_position]);
  CheckMxRange(r.x_scale_offset, m * ((k + 63) / 64) * 2, launch->buffer_bytes[r.x_scale_position]);
  CheckMxRange(r.w_scale_offset, n * ((k + 63) / 64) * 2, launch->buffer_bytes[r.w_scale_position]);
}

template <class Task>
__aicore__ inline MxGmmDescriptor ResolveMxGmmTask(const Task& task, GM_ADDR* inputs,
                                                 const __gm__ MxLaunchDescriptor* launch) {
  auto r = LoadMxGmmTask(task, inputs, launch);
  if (r.flags & MX_GMM_DYNAMIC_GROUP) {
    CheckMxRange(r.group_list_offset, sizeof(int64_t),
                 launch->buffer_bytes[task.inputs[2].input_position]);
    auto groups = reinterpret_cast<__gm__ int64_t*>(inputs[task.inputs[2].input_position]);
    const uint64_t expert = r.group_list_offset / sizeof(int64_t);
    const uint64_t end = groups[expert];
    const uint64_t start = expert == 0 ? 0 : groups[expert - 1];
    const uint64_t maximum = r.layout == static_cast<uint32_t>(MxLayout::TN) ? r.k : r.m;
    if (end < start || end - start > maximum) AscendC::Trap();
    ResolveMxGmmGroup(r, start, end);
  }
  if (launch->magic == INDEXED_BF16_MAGIC) {
    // Offsets in the descriptor count input elements. Output offsets are bytes.
    r.x_offset *= sizeof(bfloat16_t);
    r.w_offset *= sizeof(bfloat16_t);
    r.x_scale_offset = r.w_scale_offset = 0;
  }
  CheckMxGmmBuffers(task, r, launch);
  return r;
}

__aicore__ inline void WaitMxWeightParts(uint64_t base, uint64_t slot, uint64_t epoch);

struct MxGmmRowBinding {
  MxGmmDescriptor geometry;
  MxGmmBuffers roots;
  uint64_t expert_weight_bytes;
  uint32_t columns;
  uint32_t home;
  GM_ADDR guest;
  GM_ADDR guest_scale;
  uint64_t ready, epoch;
  bool bf16;

  __aicore__ inline MxGmmBuffers Slice(uint32_t expert, uint32_t row) const {
    const uint64_t x = static_cast<uint64_t>(row) * geometry.k;
    const uint64_t y = static_cast<uint64_t>(row) * geometry.n * sizeof(bfloat16_t);
    const bool borrowed = expert >= home;
    const uint32_t slot = borrowed ? expert - home : expert;
    if (borrowed) WaitMxWeightParts(ready, slot, epoch);
    const uint64_t w = slot * expert_weight_bytes;
    if (bf16) return {roots.x + 2 * x, (borrowed ? guest : roots.w) + w, nullptr, nullptr, roots.y + y};
    return {roots.x + x, (borrowed ? guest : roots.w) + w, roots.x_scale + x / 32,
            (borrowed ? guest_scale : roots.w_scale) + w / 32, roots.y + y};
  }
};

__aicore__ inline void CheckMxGmmRowGeometry(const MxGmmDescriptor& r, uint32_t base_m,
                                          MxLayout layout, uint32_t cube_count) {
  if (r.flags != MX_GMM_DYNAMIC_GROUP || r.layout != static_cast<uint32_t>(layout) ||
      r.group_list_offset != 0 || r.base_m != base_m || r.k == 0 || r.k % 64 != 0 ||
      r.cube_count != cube_count ||
      r.x_offset || r.w_offset || r.y_offset || r.x_scale_offset || r.w_scale_offset ||
      r.output_dtype != static_cast<uint32_t>(MxOutput::BF16)) AscendC::Trap();
}

template <class Task>
__aicore__ inline void BindGuestWeights(const Task &task, GM_ADDR *inputs,
    const __gm__ MxLaunchDescriptor *launch, uint32_t experts, MxLayout layout, MxGmmRowBinding &result) {
  const auto home = result.home;
  const auto weights = result.expert_weight_bytes;
  const bool forward = layout == MxLayout::NN;
  const uint32_t port = forward ? kIndexedForwardWeightPort : kIndexedBackwardWeightPort;
  const uint32_t projection = task.inputs[1].input_position == (forward ? 5U : 11U) ? 0 : 1;
  const uint32_t bank = port - 4 + 2 * projection;
  const auto info = reinterpret_cast<const __gm__ MxWeightReady *>(inputs[port]);
  if (info->home != home || info->slots != experts - home || !info->ready[projection] ||
      experts - home > launch->buffer_bytes[bank] / weights ||
      (!result.bf16 && experts - home > launch->buffer_bytes[bank + 1] / (weights / 32))) AscendC::Trap();
  result.guest = inputs[bank];
  result.guest_scale = inputs[bank + 1];
  result.ready = info->ready[projection];
  result.epoch = info->epoch;
}

template <class Task>
__aicore__ inline MxGmmRowBinding BindMxGmmRows(const Task& task, GM_ADDR* inputs,
                                              const __gm__ MxLaunchDescriptor* launch,
                                              uint32_t group_slot, uint32_t base_m, uint32_t rows,
                                              uint32_t experts, MxLayout layout) {
  if (task.inputs[2].input_position != group_slot) AscendC::Trap();
  auto r = LoadMxGmmTask(task, inputs, launch);
  const uint32_t columns = PartitionCount(r.n, r.base_n);
  CheckMxGmmRowGeometry(r, base_m, layout, launch->cube_count);
  // Expert zero binds packed storage. Validate the full spans before deriving addresses.
  const bool bf16 = launch->magic == INDEXED_BF16_MAGIC;
  const uint64_t row_bytes = static_cast<uint64_t>(r.k) * (bf16 ? 2 : 1);
  const uint64_t weights = static_cast<uint64_t>(r.n) * row_bytes;
  const uint64_t output_row = static_cast<uint64_t>(r.n) * sizeof(bfloat16_t);
  const uint32_t home = launch->replica_operands ? launch->replica_operands : experts;
  if (rows > launch->buffer_bytes[task.inputs[0].input_position] / row_bytes ||
      (!bf16 && rows > launch->buffer_bytes[r.x_scale_position] / (r.k / 32)) ||
      rows > launch->buffer_bytes[task.outputs[0].input_position] / output_row ||
      home > launch->buffer_bytes[task.inputs[1].input_position] / weights ||
      (!bf16 && home > launch->buffer_bytes[r.w_scale_position] / (weights / 32))) AscendC::Trap();
  // AICs can run several logical workers. Each Blaze call still covers one column.
  if (columns > r.cube_count) r.cube_count = columns;
  MxGmmRowBinding result{r, GetMxGmmBuffers(task, r, inputs), weights, columns, home, nullptr, nullptr, 0, 0, bf16};
  if (home < experts) {
    BindGuestWeights(task, inputs, launch, experts, layout, result);
  }
  return result;
}

__aicore__ inline void WaitMxWeightParts(uint64_t base, uint64_t slot, uint64_t epoch) {
  const uint32_t parts = kMxReplicaHelpers;
  for (uint32_t part = 0; part < parts; ++part) {
    const uint64_t address = base + (slot * parts + part) * 64;
    auto value = reinterpret_cast<__gm__ volatile int32_t*>(address);
    AscendC::GlobalTensor<int32_t> flag;
    flag.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(address), 1);
    do {
      AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                        AscendC::DcciDst::CACHELINE_OUT>(flag);
    } while (*value < static_cast<int32_t>(epoch));
  }
}

__aicore__ inline void CheckMxProjectionPort(uint32_t port, const MxGmmDescriptor& r,
                                             const __gm__ MxLaunchDescriptor* launch) {
  const auto port_shift = launch->version == MX_REPLICA_VERSION ? 0U : 2U;
  if ((port != kMxForwardWeightPort + port_shift && port != kMxBackwardWeightPort + port_shift) ||
      port >= launch->buffer_count ||
      r.layout == static_cast<uint32_t>(MxLayout::TN)) {
    AscendC::Trap();
  }
  const uint64_t bytes = launch->buffer_bytes[port];
  if (!IsMxDeviceWeight(bytes, port)) AscendC::Trap();
}

template <class Task>
__aicore__ inline void WaitMxProjectionWeight(const Task& task, const MxGmmDescriptor& r, GM_ADDR* inputs,
                                              const __gm__ MxLaunchDescriptor* launch) {
  if (task.extra_value_1 == 0 || r.m == 0 || r.k == 0) return;
  const uint32_t port = task.extra_value_1 - 1;
  CheckMxProjectionPort(port, r, launch);
  const auto info = reinterpret_cast<const __gm__ MxWeightReady *>(inputs[port]);
  const uint64_t epoch = info->epoch, home = info->home, slots = info->slots;
  const uint64_t expert = r.group_list_offset / sizeof(int64_t);
  const uint32_t first = port - 4, weight = task.inputs[1].input_position;
  if (home == 0 || home + slots != launch->experts / launch->ep || expert < home ||
      expert - home >= slots || (weight != first && weight != first + 2) || epoch == 0 || epoch > INT32_MAX) {
    AscendC::Trap();
  }
  const uint64_t base = info->ready[(weight - first) / 2];
  if (base == 0 || base % 64) AscendC::Trap();
  WaitMxWeightParts(base, expert - home, epoch);
}

template <class Task>
__aicore__ inline void ExecuteMxGmmTask(const Task& task, GM_ADDR* inputs,
                                       const __gm__ MxLaunchDescriptor* launch) {
  const auto r = ResolveMxGmmTask(task, inputs, launch);
  if (launch->version == MX_REPLICA_VERSION || launch->replica_operands)
    WaitMxProjectionWeight(task, r, inputs, launch);
  const auto buffers = GetMxGmmBuffers(task, r, inputs);
  if (launch->magic == INDEXED_BF16_MAGIC) return RunBf16Projection(r, buffers);
  ExecuteMxGmm(r, buffers.x, buffers.w, buffers.x_scale, buffers.w_scale, buffers.y);
}
}  // namespace MulticoreMx
#endif
