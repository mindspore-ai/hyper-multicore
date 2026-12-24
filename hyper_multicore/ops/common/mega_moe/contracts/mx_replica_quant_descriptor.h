// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_REPLICA_QUANT_DESCRIPTOR_H_
#define HYPER_MULTICORE_MX_REPLICA_QUANT_DESCRIPTOR_H_
#include "mx_quant_descriptor.h"
#include "mx_row_wave.h"
#include "moe_inline.h"

namespace MulticoreMx::replica {
struct alignas(8) MxQuantDescriptor {
  uint32_t magic;
  uint16_t version, input_bytes;
  uint32_t columns, expert_index, worker_index, worker_count;
  uint32_t block_rows, block_columns, task_type, size;
  float clamp_limit;
  // V3 binds a probability buffer and a BF16 origin after the normal graph
  // ports. A zero stride denotes local rows with a separate dP output port.
  uint32_t probability_port;
  uint32_t probability_stride;
  float beta;
  uint32_t row_wave;
  float linear_beta;
};
static_assert(sizeof(MxQuantDescriptor) == 64, "MX quant descriptor size mismatch");
static_assert(offsetof(MxQuantDescriptor, columns) == 8, "MX quant column offset mismatch");
static_assert(offsetof(MxQuantDescriptor, clamp_limit) == 40, "MX quant clamp offset mismatch");

static_assert(offsetof(MxQuantDescriptor, probability_port) == 44);
static_assert(offsetof(MxQuantDescriptor, probability_stride) == 48);
static_assert(offsetof(MxQuantDescriptor, beta) == 52);
static_assert(offsetof(MxQuantDescriptor, row_wave) == 56);
static_assert(offsetof(MxQuantDescriptor, linear_beta) == 60);

HMC_MOE_INLINE bool IsMxQuantModeValid(const MxQuantDescriptor& r) {
  const bool wave = r.row_wave == 1 || r.row_wave == 2;
  const uint16_t version = (r.beta == 0.0f ? 2 : 6) + (wave ? 2 : 0);
  const bool plain = r.version == version && r.probability_port == 0 && r.probability_stride == 0;
  const bool weighted = r.version == version + 1 && r.probability_port > 0 && r.probability_port < 63 &&
                        r.task_type != MX_QUANT_TASK;
  return (plain || weighted) && (wave || r.row_wave == 0);
}

HMC_MOE_INLINE bool IsMxQuantDescriptorValid(const MxQuantDescriptor& r) {
  return r.magic == MX_QUANT_MAGIC && IsMxQuantModeValid(r)
    && r.size == sizeof(r) && r.input_bytes == 2
    && r.columns > 0 && r.worker_index < r.worker_count && r.block_rows == 64
    && IsMxActivationValid(r) && IsMxQuantTaskShapeValid(r);
}
}  // namespace MulticoreMx::replica
#endif
