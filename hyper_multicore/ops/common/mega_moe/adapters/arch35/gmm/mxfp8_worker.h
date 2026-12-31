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
#include "common/mega_moe/contracts/mx_gmm_schedule.h"
#ifdef HMC_MX_INDEXED_FORWARD
#include "common/mega_moe/contracts/mx_ready_rows.h"
#endif
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_token_wave.h"
#include "mxfp8_resource_policy.h"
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

template <class LayoutA, class LayoutB, class Output,
          class Scheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit>
struct MxGmmMath {
  using RowMajor = asc::te::nd_ext_layout_ptn;
  using Policy = Blaze::Gemm::GroupedMatmulWithScaleMx<0, false, Blaze::Gemm::KernelGroupedMmadWithScaleMx>;
  using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, fp8_e4m3fn_t, LayoutA, fp8_e4m3fn_t, LayoutB,
                                Output, RowMajor, float, RowMajor>;
  using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
  using MxKernel = Blaze::Gemm::Kernel::GemmUniversal<Shape, Mmad, Blaze::Epilogue::Block::BlockEpilogueEmpty,
                                                       Scheduler>;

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
    __aicore__ inline void AfterFix(uint32_t, uint32_t) const {}
    __aicore__ inline void DrainFix() const {}
    __aicore__ inline uint32_t operator()(uint32_t lane, uint32_t cores, uint64_t blocks) const {
      return Mmad::TRANS_A ? MulticoreGmm::RotateLogicalCube(lane, expert, blocks, cores) : lane;
    }
  };
};

#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
using MxBlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;

struct MxBlockMapping {
  struct Work {
    __gm__ int32_t* counter;
    uint32_t lane, blocks, columns;
  };
  __gm__ int32_t* counter;
  uint32_t columns;

  __aicore__ inline Work operator()(uint32_t lane, uint32_t cores, uint64_t blocks) const {
    if (blocks > static_cast<uint64_t>(INT32_MAX) - cores) AscendC::Trap();
    return {counter, lane, static_cast<uint32_t>(blocks), columns};
  }
  __aicore__ inline void AfterFix(uint32_t, uint32_t) const {}
  __aicore__ inline void DrainFix() const {}
};

// Change only the owner and order of complete output tiles. Blaze still
// computes the balanced M pitch, edge shapes, full K loop and final cast.
template <MxLayout Layout>
class MxProjectionScheduler : public MxBlockScheduler {
 public:
  __aicore__ inline MxProjectionScheduler(int32_t m, int32_t n, int32_t k) : MxBlockScheduler(m, n, k) {}

  __aicore__ inline void SetLogicalWorkers(MxBlockMapping::Work work, uint32_t cores) {
    MxBlockScheduler::SetLogicalWorkers(work.lane, cores);
    work_ = work;
    cores_ = cores;
    if constexpr (Layout == MxLayout::TN) pairs_ = MxPairedClaims(work.blocks, cores);
  }

  __aicore__ inline bool GetNextBlockCoord(BlockCoord& coord) {
    if constexpr (Layout == MxLayout::NT) {
      if (work_.lane >= work_.blocks) return false;
      const uint32_t row = work_.lane / work_.columns;
      const uint32_t column = work_.lane % work_.columns;
      AscendC::Std::get<0>(coord) = row;
      AscendC::Std::get<1>(coord) = (row & 1U) ? work_.columns - 1 - column : column;
      work_.lane += cores_;
    } else {
      uint32_t index = second_;
      second_ = 0;
      if (!index) {
        const uint32_t ticket = AscendC::AtomicAdd<int32_t>(work_.counter, 1);
        index = MxClaimBlock(ticket, pairs_, cores_, second_);
        if (index >= work_.blocks) return false;
      }
      MxBlockScheduler::GetBlockCoordByIndex(index, coord);
    }
    return true;
  }

 private:
  MxBlockMapping::Work work_{};
  uint32_t cores_ = 0;
  uint32_t pairs_ = 0;
  uint32_t second_ = 0;
};

template <MxLayout Layout>
__aicore__ static __attribute__((noinline)) void RunMxProjection(
    const MxGmmDescriptor& r, MxGmmBuffers buffers, uint32_t lane, __gm__ int32_t* counter) {
  using Row = asc::te::nd_ext_layout_ptn;
  using Column = asc::te::dn_ext_layout_ptn;
  using A = AscendC::Std::conditional_t<Layout == MxLayout::TN, Column, Row>;
  using B = AscendC::Std::conditional_t<Layout == MxLayout::NT, Column, Row>;
  using Out = AscendC::Std::conditional_t<Layout == MxLayout::TN, float, bfloat16_t>;
  using Math = MxGmmMath<A, B, Out, MxProjectionScheduler<Layout>>;
  AscendC::TPipe pipe;
  typename Math::MxKernel kernel;
  kernel.RunSingleProblem(Math::Params(r, buffers), lane, r.cube_count,
                          MxBlockMapping{counter, MxTileCount(r.n, r.base_n)});
}

__aicore__ inline __gm__ int32_t* MxProjectionCounters(GM_ADDR* inputs, const __gm__ MxLaunchDescriptor* launch,
                                                       uint32_t first, uint32_t count) {
  const uint32_t words = MulticoreRuntime::getRuntimeEventCapacity(inputs[MX_BUFFER_LIMIT]);
  if (words > launch->event_bytes / sizeof(int32_t) || first >= words || count > words - first) {
    AscendC::Trap();
    return nullptr;
  }
  return reinterpret_cast<__gm__ int32_t*>(inputs[MX_BUFFER_LIMIT + 1]) + first;
}
#endif

#ifdef HMC_MX_INDEXED_FORWARD
// Retire each FIX before crediting its row. Delay one notification so that
// the next FIX can issue first. Empty workers never signal a row.
struct MxDownRows {
  __gm__ int32_t* base = nullptr;
  uint32_t height = 0;
  uint32_t pending = UINT32_MAX;
  uint32_t phase = 0;

  __aicore__ inline uint32_t operator()(uint32_t lane, uint32_t, uint64_t) const { return lane; }

  __aicore__ inline void DrainFix() {
    if (pending == UINT32_MAX) return;
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(phase ? EVENT_ID7 : EVENT_ID6);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    AscendC::AtomicAdd<int32_t>(base + pending, 1);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    pending = UINT32_MAX;
  }

  __aicore__ inline void AfterFix(uint32_t group, uint32_t balanced) {
    if (balanced != height) AscendC::Trap();
    DrainFix();
    phase ^= 1U;
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(phase ? EVENT_ID7 : EVENT_ID6);
    pending = group;
  }
};

__aicore__ static __attribute__((noinline)) void RunMxDownRows(
    const MxGmmDescriptor& r, MxGmmBuffers buffers, GM_ADDR* inputs, const __gm__ MxLaunchDescriptor* launch) {
  using Row = asc::te::nd_ext_layout_ptn;
  using Math = MxGmmMath<Row, Row, bfloat16_t>;
  const uint32_t base = MxGmmScheduleArgument(r.flags);
  const uint32_t slot = r.group_list_offset / sizeof(int64_t);
  const uint64_t stride = r.n * sizeof(bfloat16_t);
  const uint64_t begin = r.y_offset / stride;
  if (base != ReadyRows::First(launch->route_event) || !launch->route_event ||
      r.n != launch->hidden || r.y_offset % stride || begin + r.m > launch->route_receive_bound) {
    AscendC::Trap();
    return;
  }
  const uint32_t first = ReadyRows::Bucket(base, static_cast<uint32_t>(begin), slot, DecodeMxGmmWaveIndex(r.flags),
                                            DecodeMxGmmWaveCount(r.flags), r.base_m);
  auto counters = MxProjectionCounters(inputs, launch, first, MxTileCount(r.m, r.base_m));
  AscendC::TPipe pipe;
  typename Math::MxKernel kernel;
  kernel.RunSingleProblem(Math::Params(r, buffers), r.cube_index, r.cube_count,
                          MxDownRows{counters, ReadyRows::Height(r.m, r.base_m)});
}
#endif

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
__aicore__ inline void CheckMxProjectionTask(const Task& task, const MxGmmDescriptor& r,
                                             const __gm__ MxLaunchDescriptor* launch) {
  if (DecodeMxGmmSchedule(r.flags) == MxGmmSchedule::DEFAULT) return;
#ifdef HMC_MX_INDEXED_FORWARD
  const bool supported = launch->version == MX_INDEXED_MXFP8_PUSH_VERSION &&
                         r.layout == static_cast<uint32_t>(MxLayout::NN);
#elif defined(HMC_MX_INDEXED_BACKWARD)
  const bool supported = launch->version == MX_INDEXED_MXFP8_BACKWARD_PUSH_VERSION &&
                         r.layout != static_cast<uint32_t>(MxLayout::NN);
#else
  constexpr bool supported = false;
#endif
  const uint64_t slot = r.group_list_offset / sizeof(int64_t);
  if (!supported || !launch->ep || launch->wave_buffer || !launch->replica_operands ||
      r.cube_count != launch->cube_count || r.group_list_offset % sizeof(int64_t) ||
      slot >= launch->experts / launch->ep || task.task_index != slot * r.cube_count + r.cube_index) {
    AscendC::Trap();
  }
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
  CheckMxProjectionTask(task, r, launch);
  return r;
}

template <class Task>
__aicore__ inline void CheckMxGmmBuffers(const Task& task, const MxGmmDescriptor& r,
                                         const __gm__ MxLaunchDescriptor* launch) {
  const uint64_t m = r.m, n = r.n, k = r.k;
  const uint64_t output_bytes = r.output_dtype == static_cast<uint32_t>(MxOutput::BF16) ? 2 : 4;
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
    const auto partition = launch->version == MX_REPLICA_VERSION
        ? MxGmmPartition::REPLICA_BANDS : MxGmmPartition::INDEXED_WAVES;
    if (!ResolveMxGmmGroup(r, start, end, launch->cube_count, partition)) AscendC::Trap();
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

  __aicore__ inline MxGmmBuffers Slice(uint32_t expert, uint32_t row) const {
    const uint64_t x = static_cast<uint64_t>(row) * geometry.k;
    const uint64_t y = static_cast<uint64_t>(row) * geometry.n * sizeof(bfloat16_t);
    const bool borrowed = expert >= home;
    const uint32_t slot = borrowed ? expert - home : expert;
    if (borrowed) WaitMxWeightParts(ready, slot, epoch);
    const uint64_t w = slot * expert_weight_bytes;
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
      experts - home > launch->buffer_bytes[bank + 1] / (weights / 32)) AscendC::Trap();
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
  const uint64_t weights = static_cast<uint64_t>(r.n) * r.k;
  const uint64_t output_row = static_cast<uint64_t>(r.n) * sizeof(bfloat16_t);
  const uint32_t home = launch->replica_operands ? launch->replica_operands : experts;
  if (rows > launch->buffer_bytes[task.inputs[0].input_position] / r.k ||
      rows > launch->buffer_bytes[r.x_scale_position] / (r.k / 32) ||
      rows > launch->buffer_bytes[task.outputs[0].input_position] / output_row ||
      home > launch->buffer_bytes[task.inputs[1].input_position] / weights ||
      home > launch->buffer_bytes[r.w_scale_position] / (weights / 32)) AscendC::Trap();
  // AICs can run several logical workers. Each Blaze call still covers one column.
  if (columns > r.cube_count) r.cube_count = columns;
  MxGmmRowBinding result{r, GetMxGmmBuffers(task, r, inputs), weights, columns, home, nullptr, nullptr, 0, 0};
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

__aicore__ inline bool IsMxWeightPartsReady(uint64_t base, uint64_t slot, uint64_t epoch) {
  const uint32_t parts = kMxReplicaHelpers;
  for (uint32_t part = 0; part < parts; ++part) {
    const uint64_t address = base + (slot * parts + part) * 64;
    auto value = reinterpret_cast<__gm__ volatile int32_t*>(address);
    AscendC::GlobalTensor<int32_t> flag;
    flag.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(address), 1);
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(flag);
    if (*value < static_cast<int32_t>(epoch)) return false;
  }
  return true;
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
  // Empty slots must retain the ordinary zero/pre-zero contract and task fence.
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
  const auto schedule = DecodeMxGmmSchedule(r.flags);
  if (r.m && r.k && schedule != MxGmmSchedule::DEFAULT) {
    const uint32_t word = MxGmmScheduleArgument(r.flags);
#ifdef HMC_MX_INDEXED_FORWARD
    if (schedule == MxGmmSchedule::DOWN_PUBLISH) {
      RunMxDownRows(r, buffers, inputs, launch);
    } else {
      RunMxProjection<MxLayout::NN>(r, buffers, r.cube_index, MxProjectionCounters(inputs, launch, word, 1));
    }
#else
    if (schedule == MxGmmSchedule::TN_CLAIM) {
      RunMxProjection<MxLayout::TN>(r, buffers, r.cube_index, MxProjectionCounters(inputs, launch, word, 1));
    } else {
      auto groups = reinterpret_cast<const __gm__ int64_t*>(inputs[task.inputs[2].input_position]);
      RunMxProjection<MxLayout::NT>(r, buffers, MxNtLane(r, groups), nullptr);
    }
#endif
    return;
  }
#endif
  ExecuteMxGmm(r, buffers.x, buffers.w, buffers.x_scale, buffers.w_scale, buffers.y);
}
}  // namespace MulticoreMx
#endif
