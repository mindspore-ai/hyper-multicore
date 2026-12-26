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

struct MxQuantDescriptor {
  uint32_t magic;
  uint16_t version, input_bytes;
  uint32_t columns, expert_index, worker_index, worker_count;
  uint32_t block_rows, block_columns, task_type, size;
  float clamp_limit, beta, linear_beta;
  uint8_t dense_swiglu_grad, probability_position, origin_position, reserved;
  uint64_t probability_stride;
};
static_assert(sizeof(MxQuantDescriptor) == 64, "MX quant descriptor size mismatch");
static_assert(offsetof(MxQuantDescriptor, columns) == 8, "MX quant column offset mismatch");
static_assert(offsetof(MxQuantDescriptor, clamp_limit) == 40, "MX quant clamp offset mismatch");
static_assert(offsetof(MxQuantDescriptor, beta) == 44, "MX SiTUGLU beta offset mismatch");
static_assert(offsetof(MxQuantDescriptor, linear_beta) == 48, "MX SiTUGLU linear_beta offset mismatch");
static_assert(offsetof(MxQuantDescriptor, dense_swiglu_grad) == 52, "MX variant offset mismatch");
static_assert(offsetof(MxQuantDescriptor, probability_stride) == 56, "MX probability stride offset mismatch");

static_assert(offsetof(MxQuantDescriptor, probability_position) == 53);
static_assert(offsetof(MxQuantDescriptor, origin_position) == 54);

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
inline bool IsMxQuantProbabilityValid(const MxQuantDescriptor& r) {
  if (r.probability_position == 0) return r.origin_position == 0 && r.probability_stride == 0;
  return r.probability_position < 64 && r.origin_position > 0 && r.origin_position < 64 &&
    r.probability_position != r.origin_position && r.probability_stride > 0 &&
    r.task_type != MX_QUANT_TASK && r.dense_swiglu_grad == 0;
}

template <typename Record>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxActivationValid(const Record& r) {
  if (r.beta == 0.0f) return r.linear_beta == 0.0f && r.clamp_limit >= 0.0f && r.clamp_limit <= FLT_MAX;
  constexpr float max_bound = 1.0f / FLT_MIN;
  return r.task_type != MX_QUANT_TASK && r.clamp_limit == 0.0f
    && r.beta >= FLT_MIN && r.beta <= max_bound
    && (r.linear_beta == 0.0f || (r.linear_beta >= FLT_MIN && r.linear_beta <= max_bound));
}

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxDenseGradientValid(const MxQuantDescriptor& r) {
  return r.dense_swiglu_grad == 0 ||
    (r.dense_swiglu_grad == 1 && r.task_type == MX_SWIGLU_GRAD_TASK && r.clamp_limit == 0.0f && r.beta == 0.0f);
}

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxQuantDescriptorValid(const MxQuantDescriptor& r) {
  return r.magic == MX_QUANT_MAGIC && r.version == 4 && r.reserved == 0 && r.size == sizeof(r) && r.input_bytes == 2
    && r.columns > 0 && r.worker_index < r.worker_count && r.block_rows == 64
    && IsMxDenseGradientValid(r) && IsMxQuantProbabilityValid(r)
    && IsMxActivationValid(r) && IsMxQuantTaskShapeValid(r);
}
}  // namespace MulticoreMx
#endif
