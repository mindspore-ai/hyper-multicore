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
#ifndef HYPER_MULTICORE_MX_LAUNCH_DESCRIPTOR_H_
#define HYPER_MULTICORE_MX_LAUNCH_DESCRIPTOR_H_
#include <cstdint>
#include <cstddef>
namespace MulticoreMx {
constexpr uint32_t MX_LAUNCH_MAGIC = 0x4D584C47;
// Same indexed operand order, but two-byte matrix inputs and no scales.
// An older executor must reject this launch before accessing any tensor.
constexpr uint32_t INDEXED_BF16_MAGIC = 0x42464C47;
constexpr uint32_t MX_LAUNCH_VERSION = 1;
constexpr uint32_t MX_INDEXED_DISPATCH_VERSION = 9;
constexpr uint32_t MX_INDEXED_BACKWARD_VERSION = 20;
constexpr uint32_t MX_INDEXED_MXFP8_DISPATCH_VERSION = 12;
constexpr uint32_t MX_INDEXED_MXFP8_PUSH_VERSION = 13;
constexpr uint32_t MX_INDEXED_BACKWARD_PUSH_VERSION = 14;
constexpr uint32_t MX_INDEXED_MXFP8_BACKWARD_VERSION = 21;
constexpr uint32_t MX_INDEXED_MXFP8_BACKWARD_PUSH_VERSION = 16;
constexpr uint32_t MX_INDEXED_PUSH_VERSION = 18;
constexpr uint32_t MX_INDEXED_PUSH_OPERANDS = 2;
constexpr uint32_t MX_REPLICA_VERSION = 19;
constexpr uint32_t MX_INDEXED_BACKWARD_PUSH_OPERANDS = 2;
constexpr uint32_t MX_INDEXED_DISPATCH_OPERANDS = 5;
constexpr uint32_t MX_QUANT_X_ROW_OPERANDS = 2;
constexpr uint32_t MX_PACKED_PULL_SCALE_OPERANDS = 2;
constexpr uint32_t MX_FORWARD_SOURCE_Q = 2;
constexpr uint32_t MX_FORWARD_RECEIVED_SCALE = 17;
constexpr uint32_t MX_BACKWARD_RECEIVED_SCALE = 21;
constexpr uint32_t MX_INDEXED_BACKWARD_OPERANDS = 3;
// TaskDesc.extra_value_0 on indexed replay transfers.
constexpr uint32_t MX_INDEXED_INPUT_REPLAY = 1;
constexpr uint32_t MX_PREWEIGHTED_FORWARD_OPERANDS = 29;
constexpr uint32_t MX_PREWEIGHTED_BACKWARD_OPERANDS = 35;
constexpr uint32_t MX_FORWARD_COMBINE_OUTPUT = 12;
constexpr uint32_t MX_BACKWARD_COMBINE_OUTPUT = 13;
constexpr uint32_t MX_BUFFER_LIMIT = 84;
// Replay operands are contiguous in both whole-expert and Wave plans.
enum ReplayOperand : uint32_t {
  REPLAY_RECEIVE, REPLAY_SOURCE, REPLAY_RECEIVED_SCALE, REPLAY_SOURCE_SCALE, REPLAY_HIDDEN,
  REPLAY_MAPPING, REPLAY_PACKED_SCALE
};
// Forward only, immediately before the unpermute pair and the indexed Dispatch tail.
enum RouteOperand : uint32_t {
  ROUTE_IDS, ROUTE_PROBS, ROUTE_COUNTS, ROUTE_PARTIALS, ROUTE_HEADER, ROUTE_OFFSETS, ROUTE_SIZES, ROUTE_OPERANDS
};
constexpr uint32_t MX_ROUTE_ABORT_VERSION = 17;
constexpr uint32_t MX_ROUTE_UB_BYTES = 48 * 1024;
struct MxLaunchDescriptor {
  int64_t rank, ep, experts, hidden, local_tokens, cube_count;
  uint64_t runtime_bytes, event_bytes;
  uint32_t magic, version, buffer_count, wave_buffer;
  uint64_t buffer_bytes[MX_BUFFER_LIMIT];
  uint32_t unpermute_event, unpermute_top_k, unpermute_ub_bytes, source_quant_ub_bytes;
  uint32_t source_quant_event;
  uint32_t shared_x_event, shared_tile_rows, replay_slot, replay_ready;
  uint32_t route_event, route_mask, route_bound, route_receive_bound;
  uint32_t reduction_span;  // Routes per deterministic FP32 segment for Y or dX, zero for slot order.
  // Legacy replica operand boundary, or the logical home width for indexed Push.
  // Zero is always the ordinary routed graph.
  uint32_t replica_operands;
  // The existing last word is zero on every classic launch. The joint BF16
  // contract uses it for the received probability stride on 910C.
  uint32_t joint_stride;
};
// The ACLNN host selects a separately compiled worker from the descriptor
// length. Its input table includes the fixed runtime, event, diagnostic and
// descriptor slots. Validate the table size on device before binding a worker.
struct MxReplicaLaunchDescriptor {
  MxLaunchDescriptor launch;
  uint64_t input_count;
};
static_assert(sizeof(MxReplicaLaunchDescriptor) == 824, "Replica launch descriptor size mismatch");
static_assert(offsetof(MxLaunchDescriptor, replica_operands) == 808, "Replica operand boundary mismatch");
static_assert(offsetof(MxLaunchDescriptor, reduction_span) == 804, "Reduction span offset mismatch");
static_assert(sizeof(MxLaunchDescriptor) == 816, "MX launch descriptor size mismatch");
static_assert(offsetof(MxLaunchDescriptor, runtime_bytes) == 48, "Runtime bounds mismatch");

// The Wave plan and scratch are appended after the operator operands.
#ifdef __NPU_ARCH__
__aicore__ inline
#else
constexpr
#endif
uint32_t MxOperatorOperandCount(uint32_t buffer_count, uint32_t wave_buffer) {
  return wave_buffer ? wave_buffer : buffer_count;
}
#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
uint32_t ForwardIndexedOperands(uint32_t version) {
  switch (version) {
    case MX_INDEXED_DISPATCH_VERSION: return MX_INDEXED_DISPATCH_OPERANDS;
    case MX_INDEXED_MXFP8_DISPATCH_VERSION: return MX_INDEXED_DISPATCH_OPERANDS + MX_QUANT_X_ROW_OPERANDS;
    case MX_INDEXED_PUSH_VERSION: return MX_INDEXED_PUSH_OPERANDS;
    case MX_INDEXED_MXFP8_PUSH_VERSION: return MX_INDEXED_PUSH_OPERANDS + MX_QUANT_X_ROW_OPERANDS;
    default: return 0;
  }
}
#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
bool IsQuantizedBackward(uint32_t version) {
  return version == MX_INDEXED_MXFP8_BACKWARD_VERSION || version == MX_INDEXED_MXFP8_BACKWARD_PUSH_VERSION;
}
#ifdef __NPU_ARCH__
__aicore__ inline uint32_t MxReplicaOperandCount(const __gm__ MxLaunchDescriptor *launch) {
  return launch->replica_operands ? launch->replica_operands : launch->buffer_count;
}

__aicore__ inline uint32_t PackedPullScaleOperands(const __gm__ MxLaunchDescriptor *launch) {
  return launch->ep > 1 && (launch->version == MX_INDEXED_MXFP8_DISPATCH_VERSION ||
                                 launch->version == MX_INDEXED_MXFP8_BACKWARD_VERSION)
      ? MX_PACKED_PULL_SCALE_OPERANDS - (launch->replay_slot != 0) : 0;
}
__aicore__ inline uint32_t PackedPullScaleSlot(const __gm__ MxLaunchDescriptor *launch) {
  return MxOperatorOperandCount(launch->buffer_count, launch->wave_buffer) - MX_QUANT_X_ROW_OPERANDS - 1;
}
#endif
#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
uint32_t BackwardIndexedOperands(uint32_t version, bool mx_replay) {
  // The MX replay block already contains its own source and destination.
  const auto pull = MX_INDEXED_BACKWARD_OPERANDS - static_cast<uint32_t>(mx_replay);
  const auto push = MX_INDEXED_BACKWARD_PUSH_OPERANDS + (mx_replay ? 0u : 2u);
  switch (version) {
    case MX_INDEXED_BACKWARD_VERSION: return pull;
    case MX_INDEXED_BACKWARD_PUSH_VERSION: return push;
    case MX_INDEXED_MXFP8_BACKWARD_VERSION: return pull + MX_QUANT_X_ROW_OPERANDS;
    case MX_INDEXED_MXFP8_BACKWARD_PUSH_VERSION: return push + MX_QUANT_X_ROW_OPERANDS;
    default: return 0;
  }
}
#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
bool IsForwardPush(uint32_t version) {
  return version == MX_INDEXED_PUSH_VERSION || version == MX_INDEXED_MXFP8_PUSH_VERSION;
}
#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
bool IsIndexedPush(uint32_t version) {
  return IsForwardPush(version) || version == MX_INDEXED_BACKWARD_PUSH_VERSION ||
         version == MX_INDEXED_MXFP8_BACKWARD_PUSH_VERSION;
}

// In a joint BF16 Push the source can weight dY while copying the row.
// Larger rows and Pull transfer probabilities for the destination to apply.
#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
bool UseJointSourceWeight(uint32_t version, uint32_t joint_stride, uint32_t hidden) {
  return joint_stride != 0 && IsIndexedPush(version) && hidden <= 8192;
}

#ifdef __NPU_ARCH__
__aicore__ inline
#else
inline
#endif
bool IsReplayRangeValid(uint32_t version, uint32_t operands, uint32_t slot, bool replica, uint32_t scale_tail) {
  const uint32_t first = MX_PREWEIGHTED_BACKWARD_OPERANDS + (replica ? 8 : 0);
  const uint32_t size = IsIndexedPush(version) ? REPLAY_HIDDEN + 1 : REPLAY_PACKED_SCALE + 1;
  const uint32_t required = size + BackwardIndexedOperands(version, true) + scale_tail;
  return slot >= first && operands >= required && slot <= operands - required;
}

#ifdef __NPU_ARCH__
__aicore__ inline
#else
constexpr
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
