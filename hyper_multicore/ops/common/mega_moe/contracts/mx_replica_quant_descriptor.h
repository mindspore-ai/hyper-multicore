// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_REPLICA_QUANT_DESCRIPTOR_H_
#define HYPER_MULTICORE_MX_REPLICA_QUANT_DESCRIPTOR_H_
#include "mx_quant_descriptor.h"
#include "mx_row_wave.h"
#include "moe_inline.h"

namespace MulticoreMx::replica {
struct MxQuantDescriptor {
  uint32_t magic;
  uint16_t version;
  uint8_t input_bytes, fp32_swiglu;
  uint32_t columns, expert_index, worker_index, worker_count;
  uint32_t block_rows, block_columns, task_type, size;
  float clamp_limit;
  // V3 binds a probability buffer and a BF16 or FP32 origin after the normal graph
  // ports. A zero stride denotes local rows with a separate dP output port.
  uint32_t probability_port;
  uint64_t probability_stride, reserved;
};
static_assert(sizeof(MxQuantDescriptor) == 64, "MX quant descriptor size mismatch");
static_assert(offsetof(MxQuantDescriptor, columns) == 8, "MX quant column offset mismatch");
static_assert(offsetof(MxQuantDescriptor, clamp_limit) == 40, "MX quant clamp offset mismatch");

static_assert(offsetof(MxQuantDescriptor, probability_port) == 44);
static_assert(offsetof(MxQuantDescriptor, probability_stride) == 48);
static_assert(offsetof(MxQuantDescriptor, reserved) == 56);

HMC_MOE_INLINE bool IsMxQuantModeValid(const MxQuantDescriptor& r) {
  const bool wave = r.reserved == 1 || r.reserved == 2;
  const bool plain = r.version == (wave ? 4 : 2) && r.probability_port == 0 && r.probability_stride == 0;
  const bool weighted = r.version == (wave ? 5 : 3) && r.probability_port > 0 && r.probability_port < 63 &&
                        r.probability_stride <= UINT32_MAX && r.task_type != MX_QUANT_TASK;
  return (plain || weighted) && (wave || r.reserved == 0);
}

HMC_MOE_INLINE bool IsMxQuantDescriptorValid(const MxQuantDescriptor& r) {
  return r.magic == MX_QUANT_MAGIC && IsMxQuantModeValid(r)
    && r.size == sizeof(r) && r.input_bytes == 2
    && r.fp32_swiglu <= 1 && (!r.fp32_swiglu || r.task_type != MX_QUANT_TASK)
    && r.columns > 0 && r.worker_index < r.worker_count && r.block_rows == 64
    && r.clamp_limit >= 0.0f && r.clamp_limit <= FLT_MAX && IsMxQuantTaskShapeValid(r);
}
}  // namespace MulticoreMx::replica
#endif
