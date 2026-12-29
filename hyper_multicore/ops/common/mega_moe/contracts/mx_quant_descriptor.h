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
#ifndef HYPER_MULTICORE_MX_QUANT_DESCRIPTOR_H_
#define HYPER_MULTICORE_MX_QUANT_DESCRIPTOR_H_
#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace MulticoreMx {
constexpr uint32_t MX_FP8_E4M3FN_GE_TYPE = 36;
constexpr uint32_t MX_QUANT_MAGIC = 0x4D585154;
constexpr uint32_t MX_QUANT_TASK = 143;
constexpr uint32_t MX_SWIGLU_TASK = 145;
constexpr uint32_t MX_SWIGLU_GRAD_TASK = 146;
constexpr uint32_t MX_ACTIVATION_SITU_GLU = 2;
constexpr uint32_t MX_ACTIVATION_SITU_GLU_PIECEWISE = 3;

struct MxQuantDescriptor {
  uint32_t magic;
  uint16_t version, input_bytes;
  uint32_t columns, expert_index, worker_index, worker_count;
  uint32_t block_rows, block_columns, task_type, size;
  float clamp_limit;
  uint32_t dense_swiglu_grad;
  uint32_t probability_position, origin_position;
  uint64_t probability_stride;
};
static_assert(sizeof(MxQuantDescriptor) == 64, "MX quant descriptor size mismatch");
static_assert(offsetof(MxQuantDescriptor, columns) == 8, "MX quant column offset mismatch");
static_assert(offsetof(MxQuantDescriptor, clamp_limit) == 40, "MX quant clamp offset mismatch");
static_assert(offsetof(MxQuantDescriptor, dense_swiglu_grad) == 44, "MX SwiGLU variant offset mismatch");

static_assert(offsetof(MxQuantDescriptor, probability_position) == 48);
static_assert(offsetof(MxQuantDescriptor, origin_position) == 52);
static_assert(offsetof(MxQuantDescriptor, probability_stride) == 56);

template <typename Record>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxQuantTaskShapeValid(const Record& r) {
  switch (r.task_type) {
    case MX_QUANT_TASK:
      return r.columns % 64 == 0 && r.block_columns == 256 && r.clamp_limit == 0.0f;
    case MX_SWIGLU_TASK:
      return r.columns % 64 == 0 && r.block_columns == 256;
    case MX_SWIGLU_GRAD_TASK:
      return r.columns % 128 == 0 && r.block_columns == 128;
    default:
      return false;
  }
}

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool HasValidMxRowWeights(const MxQuantDescriptor& r) {
  if (r.probability_position == 0) return r.origin_position == 0 && r.probability_stride == 0;
  return r.probability_position < 64 && r.origin_position > 0 && r.origin_position < 64 &&
    r.probability_position != r.origin_position && r.probability_stride > 0;
}

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxQuantProbabilityValid(const MxQuantDescriptor& r) {
  const bool activation = r.task_type == MX_SWIGLU_TASK || r.task_type == MX_SWIGLU_GRAD_TASK;
  if (r.dense_swiglu_grad == MX_ACTIVATION_SITU_GLU) {
    return activation && r.clamp_limit == 0.0f && r.probability_position == 0 &&
      r.origin_position == 0 && r.probability_stride != 0;
  }
  if (r.dense_swiglu_grad == MX_ACTIVATION_SITU_GLU_PIECEWISE) {
    return activation && r.clamp_limit == 0.0f && HasValidMxRowWeights(r);
  }
  return HasValidMxRowWeights(r) &&
    (r.probability_position == 0 || (r.task_type != MX_QUANT_TASK && r.dense_swiglu_grad == 0));
}

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxActivationValid(const MxQuantDescriptor& r) {
  return r.dense_swiglu_grad == 0 ||
      (r.dense_swiglu_grad == 1 && r.task_type == MX_SWIGLU_GRAD_TASK && r.clamp_limit == 0.0f) ||
      r.dense_swiglu_grad == MX_ACTIVATION_SITU_GLU || r.dense_swiglu_grad == MX_ACTIVATION_SITU_GLU_PIECEWISE;
}

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxQuantDescriptorValid(const MxQuantDescriptor& r) {
  return r.magic == MX_QUANT_MAGIC && r.version == 3 && r.size == sizeof(r) && r.input_bytes == 2
    && r.columns > 0 && r.worker_index < r.worker_count && r.block_rows == 64
    && IsMxActivationValid(r)
    && IsMxQuantProbabilityValid(r)
    && r.clamp_limit >= 0.0f && r.clamp_limit <= FLT_MAX && IsMxQuantTaskShapeValid(r);
}
}  // namespace MulticoreMx
#endif
