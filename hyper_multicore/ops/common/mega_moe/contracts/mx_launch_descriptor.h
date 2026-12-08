// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_LAUNCH_DESCRIPTOR_H_
#define HYPER_MULTICORE_MX_LAUNCH_DESCRIPTOR_H_
#include <cstdint>
#include <cstddef>
namespace MulticoreMx {
constexpr uint32_t MX_LAUNCH_MAGIC = 0x4D584C47;
constexpr uint32_t MX_LAUNCH_VERSION = 1;
constexpr uint32_t MX_INDEXED_DISPATCH_VERSION = 9;
constexpr uint32_t MX_INDEXED_BACKWARD_VERSION = 11;
constexpr uint32_t MX_INDEXED_MXFP8_DISPATCH_VERSION = 12;
constexpr uint32_t MX_INDEXED_MXFP8_PUSH_VERSION = 13;
constexpr uint32_t MX_INDEXED_BACKWARD_PUSH_VERSION = 14;
constexpr uint32_t MX_INDEXED_PUSH_OPERANDS = 4;
constexpr uint32_t MX_INDEXED_BACKWARD_PUSH_OPERANDS = 2;
constexpr uint32_t MX_INDEXED_DISPATCH_OPERANDS = 5;
constexpr uint32_t MX_QUANT_X_ROW_OPERANDS = 2;
constexpr uint32_t MX_FORWARD_SOURCE_Q = 2;
constexpr uint32_t MX_FORWARD_RECEIVED_SCALE = 17;
constexpr uint32_t MX_INDEXED_BACKWARD_OPERANDS = 3;
// TaskDesc.extra_value_0 on indexed replay transfers.
constexpr uint32_t MX_INDEXED_INPUT_REPLAY = 1;
constexpr uint32_t MX_PREWEIGHTED_FORWARD_OPERANDS = 29;
constexpr uint32_t MX_PREWEIGHTED_BACKWARD_OPERANDS = 35;
constexpr uint32_t MX_FORWARD_COMBINE_OUTPUT = 12;
constexpr uint32_t MX_BACKWARD_COMBINE_OUTPUT = 13;
constexpr uint32_t MX_BUFFER_LIMIT = 72;
struct MxLaunchDescriptor {
  int64_t rank, ep, experts, hidden, local_tokens, cube_count;
  uint64_t runtime_bytes, event_bytes;
  uint32_t magic, version, buffer_count, wave_buffer;
  uint64_t buffer_bytes[MX_BUFFER_LIMIT];
  uint32_t unpermute_event, unpermute_top_k, unpermute_ub_bytes, quant_x_row_ub_bytes;
  uint32_t quant_x_row_event;
};
static_assert(sizeof(MxLaunchDescriptor) == 680, "MX launch descriptor size mismatch");
static_assert(offsetof(MxLaunchDescriptor, runtime_bytes) == 48, "Runtime bounds mismatch");
#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
uint32_t ForwardIndexedOperands(uint32_t version) {
  switch (version) {
    case MX_INDEXED_DISPATCH_VERSION: return MX_INDEXED_DISPATCH_OPERANDS;
    case MX_INDEXED_MXFP8_DISPATCH_VERSION: return MX_INDEXED_DISPATCH_OPERANDS + MX_QUANT_X_ROW_OPERANDS;
    case MX_INDEXED_MXFP8_PUSH_VERSION: return MX_INDEXED_PUSH_OPERANDS;
    default: return 0;
  }
}
#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
bool IsMxLaunchTopologyValid(int64_t ep, int64_t experts) {
  return ep > 0 && ep <= 0xffffffffLL && experts > 0 && experts <= 0xffffffffLL && experts % ep == 0;
}

template <class Task>
#ifdef __NPU_ARCH__
__aicore__ inline
#else
constexpr
#endif
bool AreMxOperandSlotsValid(const Task &task, uint32_t buffers, uint32_t inputs, uint32_t outputs) {
  for (uint32_t i = 0; i < inputs; ++i)
    if (task.inputs[i].input_position >= buffers) return false;
  for (uint32_t i = 0; i < outputs; ++i)
    if (task.outputs[i].input_position >= buffers) return false;
  return true;
}

template <class Task>
#ifdef __NPU_ARCH__
__aicore__ inline
#else
constexpr
#endif
bool AreMxTaskOperandsValid(const Task &task, uint32_t buffers) {
  return task.num_inputs <= 4 && task.num_outputs <= 4 &&
         AreMxOperandSlotsValid(task, buffers, task.num_inputs, task.num_outputs);
}
}  // namespace MulticoreMx
#endif
