// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "indexed_projection.h"

namespace MulticoreMx {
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
  const bool replica = launch->version == MX_REPLICA_VERSION || launch->replica_operands;
  if (!IsMxGmmDescriptorValid(r, replica, launch->magic == INDEXED_BF16_MAGIC) ||
      r.x_scale_position >= launch->buffer_count || r.w_scale_position >= launch->buffer_count) {
    AscendC::Trap();
  }
  return r;
}

template <class Format, class Task>
__aicore__ inline void CheckMxGmmBuffers(const Task& task, const MxGmmDescriptor& r,
                                         const __gm__ MxLaunchDescriptor* launch) {
  const uint64_t m = r.m, n = r.n, k = r.k;
  const uint64_t output_bytes = r.output_dtype == static_cast<uint32_t>(MxOutput::BF16) ? 2 : 4;
  CheckMxRange(r.x_offset, Format::kBytes * m * k, launch->buffer_bytes[task.inputs[0].input_position]);
  CheckMxRange(r.w_offset, Format::kBytes * n * k, launch->buffer_bytes[task.inputs[1].input_position]);
  CheckMxRange(r.y_offset, m * n * output_bytes, launch->buffer_bytes[task.outputs[0].input_position]);
  if constexpr (Format::kScales) {
    CheckMxRange(r.x_scale_offset, m * ((k + 63) / 64) * 2, launch->buffer_bytes[r.x_scale_position]);
    CheckMxRange(r.w_scale_offset, n * ((k + 63) / 64) * 2, launch->buffer_bytes[r.w_scale_position]);
  }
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
    if (launch->joint_stride) {
      const uint32_t home = launch->replica_operands;
      const uint32_t expert = r.group_list_offset / sizeof(int64_t);
      if (expert >= home / 2 && expert < home) {
        // A frozen TN has no destination. Its only work is the queue event.
        if (r.layout == static_cast<uint32_t>(MxLayout::TN)) return r;
        const uint64_t bytes = static_cast<uint64_t>(r.k) * r.n * sizeof(bfloat16_t);
        if (r.w_offset != expert * bytes) AscendC::Trap();
        r.w_offset -= (home / 2) * bytes;
        CheckMxRange(r.w_offset, bytes, launch->buffer_bytes[r.w_scale_position]);
      }
    }
    CheckMxGmmBuffers<MulticoreRuntime::Bf16Traits>(task, r, launch);
  } else if constexpr (MulticoreRuntime::IndexedArch::kScaled) {
    CheckMxGmmBuffers<MulticoreRuntime::Mxfp8Traits>(task, r, launch);
  } else {
    AscendC::Trap();
  }
  return r;
}

__aicore__ inline void WaitMxWeightParts(uint64_t base, uint64_t slot, uint64_t epoch);

struct MxGmmRowBinding {
  MxGmmDescriptor geometry{};
  MxGmmBuffers roots{};
  uint64_t expert_weight_bytes = 0;
  uint32_t columns = 0;
  uint32_t home = 0;
  GM_ADDR guest = nullptr;
  GM_ADDR guest_scale = nullptr;
  uint64_t ready = 0, epoch = 0;
  bool bf16 = false;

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
  if ((r.flags & ~MX_GMM_EOI_WEIGHTS) != MX_GMM_DYNAMIC_GROUP || r.layout != static_cast<uint32_t>(layout) ||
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

template <class Arch = MulticoreRuntime::IndexedArch>
__aicore__ inline void ExecuteProjection(const MxGmmDescriptor &r, MxGmmBuffers buffers, bool dense) {
  using MulticoreRuntime::Bf16Traits;
  using MulticoreRuntime::Mxfp8Traits;
  if constexpr (Arch::kScaled) {
    if (!dense) return MulticoreRuntime::Compute<Arch, Mxfp8Traits>::Gmm::Run(r, buffers);
  }
  MulticoreRuntime::Compute<Arch, Bf16Traits>::Gmm::Run(r, buffers);
}

template <class Task>
__aicore__ inline void ExecuteMxGmmTask(const Task& task, GM_ADDR* inputs,
                                       const __gm__ MxLaunchDescriptor* launch) {
  const auto r = ResolveMxGmmTask(task, inputs, launch);
  if (launch->version == MX_REPLICA_VERSION || launch->replica_operands)
    WaitMxProjectionWeight(task, r, inputs, launch);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  if (launch->magic == INDEXED_BF16_MAGIC && (launch->joint_stride || (r.flags & MX_GMM_EOI_WEIGHTS))) {
    const uint32_t home = launch->replica_operands;
    const uint32_t expert = r.group_list_offset / sizeof(int64_t);
    const bool frozen = launch->joint_stride && expert >= home / 2 && expert < home;
    const bool gradient = r.layout == static_cast<uint32_t>(MxLayout::TN);
    if (gradient && frozen) return;
    auto buffers = GetMxGmmBuffers(task, r, inputs);
    auto eoi = r;
    if (gradient) {
      eoi.m = r.n;
      eoi.n = r.m;
      auto first = buffers.x;
      buffers.x = buffers.w;
      buffers.w = first;
    } else {
      if (frozen) buffers.w = inputs[r.w_scale_position] + r.w_offset;
      eoi.layout = r.layout == static_cast<uint32_t>(MxLayout::NN)
          ? static_cast<uint32_t>(MxLayout::NT) : static_cast<uint32_t>(MxLayout::NN);
    }
    return ExecuteProjection(eoi, buffers, true);
  }
#endif
  ExecuteProjection(r, GetMxGmmBuffers(task, r, inputs), launch->magic == INDEXED_BF16_MAGIC);
}
}  // namespace MulticoreMx
