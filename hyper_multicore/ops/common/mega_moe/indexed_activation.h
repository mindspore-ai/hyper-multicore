// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "contracts/mx_quant_descriptor.h"
#include "contracts/mx_launch_descriptor.h"
#include "probability_workspace.h"

namespace MulticoreMx {
template <class T>
__aicore__ inline T IndexedMin(T a, T b) { return a < b ? a : b; }

// Keep the vendor's activation arithmetic (including the BF16 rounding before
// router weighting). Only the GM row selection belongs to the indexed engine.
template <class Kernel, bool Backward>
class IndexedSwiGluTile : private Kernel {
 public:
  __aicore__ inline void Run(GM_ADDR source, GM_ADDR gradient, GM_ADDR output, GM_ADDR saved,
                              uint32_t rows, uint32_t width) {
    // The gradient needs five double-buffered BF16 queues and five FP32
    // temporaries. 4096 elements occupy 160 KiB in the largest configuration.
    constexpr uint32_t kTile = 4096;
    this->beta = -1.0f;
    this->InitUbBuffer(kTile);
    this->aGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(source));
    AscendC::GlobalTensor<bfloat16_t> original;
    if constexpr (Backward) {
      this->lGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gradient));
      this->mGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    } else {
      this->cGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
      if (saved) original.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(saved));
    }
    for (uint32_t first = 0; first < rows * width;) {
      const uint32_t col = first % width;
      const uint32_t count = width - col < kTile ? width - col : kTile;
      const uint32_t available = rows - first / width;
      const uint32_t tileRows = width > kTile ? 1 : kTile / width;
      const uint32_t height = tileRows < available ? tileRows : available;
      const uint32_t begin = 2 * first - col;
      const AscendC::DataCopyParams split{static_cast<uint16_t>(height), static_cast<uint16_t>(count / 16),
          static_cast<uint16_t>(height == 1 ? 0 : width / 16), 0};
      auto a = this->inQueueA.template AllocTensor<bfloat16_t>();
      auto b = this->inQueueB.template AllocTensor<bfloat16_t>();
      AscendC::DataCopy(a, this->aGm[begin], split);
      AscendC::DataCopy(b, this->aGm[begin + width], split);
      this->inQueueA.EnQue(a);
      this->inQueueB.EnQue(b);
      const uint32_t n = height * count;
      if constexpr (Backward) {
        auto g = this->inQueueL.template AllocTensor<bfloat16_t>();
        AscendC::DataCopy(g, this->lGm[first], n);
        this->inQueueL.EnQue(g);
      }
      this->Compute(n);
      if constexpr (Backward) {
        const AscendC::DataCopyParams scatter{split.blockCount, split.blockLen, 0, split.srcStride};
        auto m = this->outQueueM.template DeQue<bfloat16_t>();
        auto v = this->outQueueN.template DeQue<bfloat16_t>();
        AscendC::DataCopy(this->mGm[begin], m, scatter);
        AscendC::DataCopy(this->mGm[begin + width], v, scatter);
        this->outQueueM.FreeTensor(m);
        this->outQueueN.FreeTensor(v);
      } else {
        auto y = this->outQueueC.template DeQue<bfloat16_t>();
        AscendC::DataCopy(this->cGm[first], y, n);
        if (saved) AscendC::DataCopy(original[first], y, n);
        this->outQueueC.FreeTensor(y);
      }
      first += n;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }
};

struct IndexedActivation {
  GM_ADDR source;
  GM_ADDR gradient;
  GM_ADDR output;
  GM_ADDR probability;
  GM_ADDR origin;
  GM_ADDR grad_probability;
  uint32_t width = 0;
  bool piecewise_situ = false;

  template <bool Backward>
  __aicore__ inline void Validate() const {
    if (!width || width % 16 || !source || !output || (Backward && !gradient) ||
        (probability && (!origin || (Backward && !grad_probability)))) AscendC::Trap();
  }

  template <bool Backward>
  __aicore__ inline void Apply(uint64_t start, uint32_t rows) const {
    const uint64_t bytes = start * width * sizeof(bfloat16_t);
    auto x = source + 2 * bytes;
    auto result = output + (Backward ? 2 : 1) * bytes;
    auto saved = probability ? origin + bytes : nullptr;
    if constexpr (!Backward) {
      IndexedSwiGluTile<SwigluVectorBF16<bfloat16_t, float, bfloat16_t, 2>, false> activation;
      activation.Run(x, nullptr, result, saved, rows, width);
    }
    if (probability) {
      auto probs = probability + start * sizeof(float);
      MulticoreRuntime::RoutingProbabilityTile<bfloat16_t> weighting;
      if constexpr (Backward) {
        weighting.Backward(gradient + bytes, saved, probs, grad_probability + start * sizeof(float), rows, width);
      } else {
        weighting.Forward(result, probs, rows, width);
      }
    }
    if constexpr (Backward) {
#if HMC_INDEXED_ARCH == 22
      IndexedSwiGluTile<SwiGluGradBF16<bfloat16_t, float, bfloat16_t, 2>, true> backward;
      backward.Run(x, gradient + bytes, result, nullptr, rows, width);
#else
      MulticoreBf16::ExecuteSwiGluGrad(gradient + bytes, x, result, rows, width);
#endif
    }
  }
};

template <bool Backward>
__aicore__ inline void RunPiecewiseActivation(const IndexedActivation &op, int64_t base,
                                              int64_t first, int64_t last) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  if (!op.width || op.width % 64) AscendC::Trap();
  const int64_t row_start = base + first;
  const int64_t total_rows = last - first;
  const uint64_t first_bytes = static_cast<uint64_t>(row_start) * op.width * sizeof(bfloat16_t);
  const MulticoreRuntime::SituParameters params{-4.0f, 25.0f};
  if constexpr (!Backward) {
    MulticoreRuntime::RunSiTUGlu<false>(
        op.source + 2 * first_bytes, nullptr, op.output + first_bytes, total_rows, op.width, params);
    if (op.probability) {
      for (int64_t i = first; i < last; i += 64) {
        const int64_t row = base + i;
        const uint32_t chunk = static_cast<uint32_t>(last - i > 64 ? 64 : last - i);
        const uint64_t row_bytes = static_cast<uint64_t>(row) * op.width * sizeof(bfloat16_t);
        MulticoreRuntime::RoutingProbabilityTile<bfloat16_t> weighting;
        weighting.Forward(op.output + row_bytes, op.probability + row * sizeof(float),
                          chunk, op.width, op.origin + row_bytes);
      }
    }
  } else {
    if (op.probability) {
      for (int64_t i = first; i < last; i += 64) {
        const int64_t row = base + i;
        const uint32_t chunk = static_cast<uint32_t>(last - i > 64 ? 64 : last - i);
        const uint64_t row_bytes = static_cast<uint64_t>(row) * op.width * sizeof(bfloat16_t);
        MulticoreRuntime::RoutingProbabilityTile<bfloat16_t> weighting;
        weighting.Backward(op.gradient + row_bytes, op.origin + row_bytes,
                           op.probability + row * sizeof(float),
                           op.grad_probability + row * sizeof(float), chunk, op.width);
      }
      AscendC::PipeBarrier<PIPE_ALL>();
    }
    MulticoreRuntime::RunSiTUGlu<true>(
        op.source + 2 * first_bytes, op.gradient + first_bytes, op.output + 2 * first_bytes,
        total_rows, op.width, params);
  }
  return;
#else
  AscendC::Trap();
  return;
#endif
}

__aicore__ inline void ValidateActivationRange(const MxQuantDescriptor &r, int64_t start, int64_t end,
                                                 uint64_t capacity, int64_t begin, int64_t count) {
  if (r.clamp_limit != 0 || start < 0 || end < start || static_cast<uint64_t>(end) > capacity ||
      begin < 0 || count < 0 || begin > end - start || count > end - start - begin) AscendC::Trap();
}

template <bool Backward>
__aicore__ static __attribute__((noinline)) void ExecuteIndexedActivation(
    const IndexedActivation &op, const MxQuantDescriptor &r, GM_ADDR groups,
    int64_t begin, int64_t count, uint64_t capacity) {
  const auto offsets = reinterpret_cast<const __gm__ int64_t *>(groups);
  const int64_t start = r.expert_index ? offsets[r.expert_index - 1] : 0;
  const int64_t end = offsets[r.expert_index];
  if (count == -1 && begin == 0) count = end - start;
  ValidateActivationRange(r, start, end, capacity, begin, count);
  const int64_t first = count * r.worker_index / r.worker_count;
  const int64_t last = count * (r.worker_index + 1) / r.worker_count;
  if (first >= last) return;
  op.Validate<Backward>();
  if (op.piecewise_situ) return RunPiecewiseActivation<Backward>(op, start + begin, first, last);
  for (int64_t i = first; i < last; i += 16) {
    op.Apply<Backward>(start + begin + i, static_cast<uint32_t>(last - i > 16 ? 16 : last - i));
  }
}
// Whole-expert and Wave queues share the quantization provider.
__aicore__ inline bool BindMxQuantProbabilities(const MxQuantDescriptor& record, GM_ADDR* input_list,
    const __gm__ MxLaunchDescriptor* launch, bool backward, GM_ADDR& probability,
    GM_ADDR& origin, GM_ADDR& grad_probability) {
  if (record.probability_position) {
    const uint32_t p = record.probability_position, y = record.origin_position;
    const int64_t origin_width = backward ? record.columns / 2 : record.columns;
    if (p >= launch->buffer_count || y >= launch->buffer_count ||
        record.probability_stride > launch->buffer_bytes[p] / (4 * sizeof(float)) ||
        launch->buffer_bytes[y] / (origin_width * sizeof(bfloat16_t)) == 0) {
      AscendC::Trap();
      return false;
    }
    const auto stride = record.probability_stride;
    probability = MulticoreRuntime::ProbabilityPlane(input_list[p], stride, 1);
    grad_probability = MulticoreRuntime::ProbabilityPlane(input_list[p], stride, 2);
    origin = input_list[y];
  }
  return true;
}

__aicore__ inline bool ValidateMxQuantPorts(const MulticoreRuntime::TaskDesc& task, MxQuantAxes axes, bool backward) {
  if ((task.num_outputs != 4 && task.num_outputs != 2) ||
      (axes != MxQuantAxes::DUAL && task.num_outputs != 2) ||
      (backward && task.num_outputs != 4)) {
    AscendC::Trap();
    return false;
  }
  return true;
}

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
__aicore__ inline void CheckJointSlice(const MxQuantDescriptor &r, const __gm__ MxLaunchDescriptor *launch,
    int64_t start, int64_t end, uint64_t width, uint32_t x, uint32_t y, bool weight, bool backward) {
  if (r.columns != width * (backward ? 2 : 1) || (!weight && width % 64 != 0) || start < 0 || end < start ||
      end > launch->joint_stride || end * width * (weight ? 2 : 4) > launch->buffer_bytes[x] ||
      end * width * (backward ? 4 : 2) > launch->buffer_bytes[y]) AscendC::Trap();
}

__aicore__ inline void WeightIndexedDy(GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch,
    uint32_t x, int64_t first, int64_t last, uint64_t width) {
  const uint64_t stride = launch->joint_stride;
  if (launch->buffer_bytes[33] < 4 * stride * sizeof(float)) AscendC::Trap();
  for (int64_t row = first; row < last; row += 64) {
    MulticoreRuntime::RoutingProbabilityTile<bfloat16_t> scale;
    scale.Forward(inputs[x] + row * width * 2, inputs[33] + (stride + row) * sizeof(float),
                  last - row > 64 ? 64 : last - row, width);
  }
}

__aicore__ inline bool NeedsJointWeight(GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch,
                                        uint32_t x, uint32_t y) {
  if (inputs[x] != inputs[y]) AscendC::Trap();
  if (x != 0 || y != 20) return false;
  // Indexed Push has already applied the FP32 weight during the copy.
  return !UseJointSourceWeight(launch->version, launch->joint_stride, launch->hidden);
}

__aicore__ inline void CheckJointWindow(const MxQuantDescriptor &r, int64_t row_begin, int64_t row_count) {
  if (row_begin || row_count != -1 || r.clamp_limit != 0) AscendC::Trap();
}

__aicore__ static __attribute__((noinline)) void RunJointActivation(
    const MxQuantDescriptor &r, const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
    const __gm__ MxLaunchDescriptor *launch, uint32_t group_slot, bool backward,
    int64_t row_begin, int64_t row_count) {
  CheckJointWindow(r, row_begin, row_count);
  const auto x = task.inputs[0].input_position, y = task.outputs[0].input_position;
  const bool weight = r.task_type == MX_QUANT_TASK;
  if (weight && !NeedsJointWeight(inputs, launch, x, y)) return;
  const auto offsets = reinterpret_cast<const __gm__ int64_t *>(inputs[task.inputs[group_slot].input_position]);
  const int64_t start = r.expert_index ? offsets[r.expert_index - 1] : 0;
  const int64_t end = offsets[r.expert_index];
  const uint64_t width = weight ? launch->hidden : (backward ? r.columns / 2 : r.columns);
  CheckJointSlice(r, launch, start, end, width, x, y, weight, backward);
  const int64_t first = start + (end - start) * r.worker_index / r.worker_count;
  const int64_t last = start + (end - start) * (r.worker_index + 1) / r.worker_count;
  if (last == first) return;
  const uint64_t bytes = first * width * sizeof(bfloat16_t);
  const uint32_t dy = backward ? task.inputs[1].input_position : 0;
  if (backward && end * width * 2 > launch->buffer_bytes[dy]) AscendC::Trap();
  if (weight) {
    WeightIndexedDy(inputs, launch, x, first, last, width);
    AscendC::PipeBarrier<PIPE_ALL>();
  } else if (r.dense_swiglu_grad == MX_ACTIVATION_SITU_GLU) {
    MulticoreRuntime::SituParameters params;
    const uint64_t packed = r.probability_stride;
    const uint32_t lo = static_cast<uint32_t>(packed);
    const uint32_t hi = static_cast<uint32_t>(packed >> 32);
    __builtin_memcpy(&params.beta, &lo, sizeof(float));
    __builtin_memcpy(&params.linearBeta, &hi, sizeof(float));
    if (backward) {
      MulticoreRuntime::RunSiTUGlu<true>(
          inputs[x] + 2 * bytes, inputs[dy] + bytes, inputs[y] + 2 * bytes, last - first, width, params);
    } else {
      MulticoreRuntime::RunSiTUGlu<false>(
          inputs[x] + 2 * bytes, nullptr, inputs[y] + bytes, last - first, width, params);
    }
  } else if (backward) {
    IndexedSwiGluTile<SwiGluGradBF16<bfloat16_t, float, bfloat16_t, 2>, true> op;
    op.Run(inputs[x] + 2 * bytes, inputs[dy] + bytes, inputs[y] + 2 * bytes, nullptr, last - first, width);
    AscendC::PipeBarrier<PIPE_ALL>();
  } else {
    IndexedSwiGluTile<SwigluVectorBF16<bfloat16_t, float, bfloat16_t, 2>, false> op;
    op.Run(inputs[x] + 2 * bytes, nullptr, inputs[y] + bytes, nullptr, last - first, width);
    AscendC::PipeBarrier<PIPE_ALL>();
  }
}
#endif

__aicore__ inline void RunDenseActivation(const MxQuantDescriptor& record, const MulticoreRuntime::TaskDesc& task,
    GM_ADDR* input_list, const __gm__ MxLaunchDescriptor* launch, uint32_t group_slot, bool backward,
    int64_t row_begin, int64_t row_count,
    GM_ADDR probability, GM_ADDR origin, GM_ADDR grad_probability) {
  // Raw X/dY and replay already occupy their matrix operands. Their
  // scheduled events still join Dispatch before a Cube can read them.
  const uint32_t x = task.inputs[0].input_position, y = task.outputs[0].input_position;
  if (record.task_type == MX_QUANT_TASK) {
    if (input_list[x] != input_list[y]) AscendC::Trap();
    return;
  }
  const uint32_t width = backward ? record.columns / 2 : record.columns;
  const uint32_t dy = task.inputs[1].input_position;
  const IndexedActivation op{input_list[x], backward ? input_list[dy] : nullptr, input_list[y],
                             probability, origin, grad_probability, width,
                             record.dense_swiglu_grad == MX_ACTIVATION_SITU_GLU_PIECEWISE};
  uint64_t rows = launch->buffer_bytes[x] / (4 * width);
  rows = IndexedMin(rows, launch->buffer_bytes[y] / ((backward ? 4 : 2) * width));
  if (backward) rows = IndexedMin(rows, launch->buffer_bytes[dy] / (2 * width));
  if (probability) {
    rows = IndexedMin(rows, launch->buffer_bytes[record.origin_position] / (2 * width));
    rows = IndexedMin(rows, record.probability_stride);
  }
  auto groups = input_list[task.inputs[group_slot].input_position];
  if (backward) {
    ExecuteIndexedActivation<true>(op, record, groups, row_begin, row_count, rows);
  } else {
    ExecuteIndexedActivation<false>(op, record, groups, row_begin, row_count, rows);
  }
}

__aicore__ inline void RunBoundMxQuant(const MxQuantDescriptor& record, const MulticoreRuntime::TaskDesc& task,
    GM_ADDR* input_list, const __gm__ MxLaunchDescriptor* launch, uint32_t group_slot, bool backward, bool column_only,
    bool row_only, bool requantize, int64_t row_begin, int64_t row_count, MxQuantAxes axes,
    GM_ADDR probability, GM_ADDR origin, GM_ADDR grad_probability) {
  if (launch->magic == INDEXED_BF16_MAGIC) {
    return RunDenseActivation(record, task, input_list, launch, group_slot, backward, row_begin, row_count,
                              probability, origin, grad_probability);
  }
#if HMC_INDEXED_SCALED
  ExecuteMxQuant(record, input_list[task.inputs[0].input_position],
    backward ? input_list[task.inputs[1].input_position] : nullptr,
    input_list[task.inputs[group_slot].input_position],
    column_only ? nullptr : input_list[task.outputs[0].input_position],
    column_only ? nullptr : input_list[task.outputs[1].input_position],
    row_only ? nullptr : input_list[task.outputs[column_only ? 0 : 2].input_position],
    row_only ? nullptr : input_list[task.outputs[column_only ? 1 : 3].input_position], row_begin, row_count,
    axes, launch->source_quant_ub_bytes, probability, origin, grad_probability,
    probability ? launch->buffer_bytes[record.origin_position] /
                  ((backward ? record.columns / 2 : record.columns) * sizeof(bfloat16_t)) : 0,
    requantize ? input_list[task.inputs[1].input_position] : nullptr);
#else
  AscendC::Trap();
#endif
}

__aicore__ static __attribute__((noinline)) void ExecuteMxQuantTask(
    const MulticoreRuntime::TaskDesc& task, GM_ADDR* input_list, const __gm__ MxLaunchDescriptor* launch,
    int64_t row_begin = 0, int64_t row_count = -1) {
  const bool backward = static_cast<uint32_t>(task.task_type) == MX_SWIGLU_GRAD_TASK;
  const auto axes = static_cast<MxQuantAxes>(task.extra_value_1);
  const bool row_only = axes == MxQuantAxes::ROW;
  // Saved and replayed input columns use the same packed group layout.
  const bool column_only = task.num_outputs == 2 && !row_only;
  if (!ValidateMxQuantPorts(task, axes, backward)) return;
  // MX row input carries an extra scale port before the group list and descriptor table.
  const bool requantize = task.task_type == MulticoreRuntime::TaskType::TASK_MX_QUANT && task.num_inputs == 4;
  const uint32_t group_slot = backward || requantize ? 2 : 1;
  AscendC::GlobalTensor<uint64_t> records;
  records.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(
    input_list[task.inputs[group_slot + 1].input_position]));
  MxQuantDescriptor record;
  auto values = reinterpret_cast<uint64_t*>(&record);
  for (uint32_t index = 0; index < sizeof(record) / sizeof(uint64_t); ++index)
    values[index] = records.GetValue(task.extra_value_0 * (sizeof(record) / sizeof(uint64_t)) + index);
  if (!IsMxQuantDescriptorValid(record) || record.task_type != static_cast<uint32_t>(task.task_type)) {
    AscendC::Trap();
    return;
  }
  if (task.task_split_value > 1) {
    const uint64_t columns = static_cast<uint64_t>(record.columns) * (task.task_type ==
        MulticoreRuntime::TaskType::TASK_MX_SWIGLU_QUANT ? 2 : 1);
    row_begin = task.inputs[0].base_ptr_offset / columns;
    row_count = task.task_split_value - 1;
  }
  GM_ADDR probability = nullptr;
  GM_ADDR origin = nullptr;
  GM_ADDR grad_probability = nullptr;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  if (launch->joint_stride) {
    return RunJointActivation(record, task, input_list, launch, group_slot, backward, row_begin, row_count);
  }
#endif
  if (!BindMxQuantProbabilities(record, input_list, launch, backward, probability, origin, grad_probability)) return;
  RunBoundMxQuant(record, task, input_list, launch, group_slot, backward, column_only, row_only,
                  requantize, row_begin, row_count, axes, probability, origin, grad_probability);
}
}  // namespace MulticoreMx
