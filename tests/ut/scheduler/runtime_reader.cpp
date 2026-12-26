/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#define __aicore__
#define __gm__

// Host stand-ins for AscendC primitives. Queue binding and ABI reads use the
// production implementation without instantiating device capture.
using GM_ADDR = uint8_t *;
constexpr int PIPE_ALL = 0;
namespace AscendC {
enum class HardEvent {};
struct Pipe {
  uint32_t FetchEventID(HardEvent) { return 0; }
};
inline Pipe *GetTPipePtr() { return nullptr; }
template <HardEvent event>
inline void SetFlag(uint32_t) {}
template <HardEvent event>
inline void WaitFlag(uint32_t) {}
template <int pipe>
inline void PipeBarrier() {}
inline uint64_t GetSystemCycle() { return 0; }
[[noreturn]] inline void Trap() { std::abort(); }

enum class CacheLine { SINGLE_CACHE_LINE, ENTIRE_DATA_CACHE };
enum class DcciDst { CACHELINE_OUT };
template <typename T>
class GlobalTensor {
 public:
  void SetGlobalBuffer(T *, size_t);
  T GetValue(size_t) const;
  void SetValue(size_t, T);
  GlobalTensor operator[](size_t) const;
};
template <typename T, CacheLine line, DcciDst dst = DcciDst::CACHELINE_OUT>
inline void DataCacheCleanAndInvalid(GlobalTensor<T>) {}
}  // namespace AscendC
using AscendC::GetTPipePtr;
#include "runtime/aiv_pipeline_worker.h"
#include "runtime/runtime_storage_bounds_host.h"
#include "runtime/graph_runtime_reader.h"
#include "common/mega_moe/runtime_reader.h"
// Compile only the protocol's pure completion decision, without a SHMEM device.
#define __DAV_CUBE__
#include "common/mega_moe/invocation_protocol.h"
#undef __DAV_CUBE__

#include "common/swiglu_task_options.h"
#include "common/mega_moe/probability_abi.h"
#include "common/mega_moe/task_options.h"

namespace Runtime = MulticoreRuntime;

static_assert(sizeof(Runtime::TensorDesc) == 64);
static_assert(sizeof(Runtime::TaskDesc) == 576);

extern "C" bool valid_task_id(uint32_t id, uint32_t capacity) {
  return Runtime::isTaskIdValid(id, capacity);
}

extern "C" void read_device_diagnostic_modes(uint32_t *result) {
  result[0] = static_cast<uint32_t>(Runtime::DeviceDiagnosticMode::DISABLED);
  result[1] = static_cast<uint32_t>(Runtime::DeviceDiagnosticMode::CYCLE_PROFILE);
  result[2] = static_cast<uint32_t>(Runtime::DeviceDiagnosticMode::TASK_TENSOR_DUMP);
  result[3] = static_cast<uint32_t>(Runtime::DeviceDiagnosticMode::WAVE_PROFILE);
  result[4] = static_cast<uint32_t>(Runtime::DeviceDiagnosticMode::PROFILE_LIGHTWEIGHT);
}

extern "C" void read_probability_layout(uint32_t *result) {
  using Layout = Runtime::ProbabilityLayout;
  const uint32_t values[] = {Layout::PLANES, Layout::ELEMENT_BYTES, Layout::FORWARD_POSITION,
                            Layout::BACKWARD_POSITION, Layout::SOURCE, Layout::RECEIVED,
                            Layout::RECEIVED_GRADIENT, Layout::RETURNED_GRADIENT};
  for (uint32_t index = 0; index < 8; ++index) {
    result[index] = values[index];
  }
}

extern "C" void read_transport_and_kernel_task_types(uint32_t *result) {
  result[0] = static_cast<uint32_t>(Runtime::TaskType::TASK_SHMEM_GET_MEM);
  result[1] = static_cast<uint32_t>(Runtime::TaskType::TASK_MHC_POST);
  result[2] = static_cast<uint32_t>(Runtime::TaskType::TASK_GATE_SOFTPLUS);
  result[3] = static_cast<uint32_t>(Runtime::TaskType::TASK_GATE_GRAD_ZEROS);
}

struct LocalProgram {
  enum : uint32_t { RUNTIME_BOUNDS_OFFSET = 72 };
};

static_assert(LocalProgram::RUNTIME_BOUNDS_OFFSET == 9 * sizeof(uint64_t), "Unexpected tiling prefix");

extern "C" bool valid_program_storage(uint8_t *runtime, uint8_t *tiling, bool distributed) {
  if (distributed) return MulticoreMoE::RuntimeReader::Validate<LocalProgram>(runtime, tiling);
  return Runtime::GraphRuntimeReader::Validate<LocalProgram>(runtime, tiling);
}

extern "C" bool worker_publishes(uint32_t task) {
  return MulticoreMoE::InvocationProtocol::WorkerPublishes(static_cast<Runtime::TaskType>(task));
}

extern "C" bool valid_runtime(uint8_t *image, uint64_t bytes, uint64_t event_bytes) {
  return Runtime::isRuntimeStorageValid(image, bytes, event_bytes);
}

extern "C" size_t append_runtime_bounds(uint8_t *tiling, size_t capacity, size_t native_bytes,
                                       int64_t runtime_bytes, int64_t event_bytes) {
  return Runtime::AppendRuntimeStorageBounds(tiling, capacity, native_bytes, runtime_bytes, event_bytes);
}

extern "C" bool valid_runtime_from_launch(uint8_t *image, uint8_t *tiling, size_t native_bytes) {
  auto bounds = reinterpret_cast<Runtime::RuntimeStorageBounds *>(
    tiling + Runtime::RuntimeStorageBoundsOffset(native_bytes));
  return Runtime::isRuntimeStorageValid(image, bounds->runtime_config_bytes, bounds->event_counter_bytes);
}

extern "C" bool valid_ready_runtime(uint8_t *image, uint64_t bytes, uint64_t event_bytes, uint32_t ep_size) {
  return Runtime::isRuntimeStorageValid(image, bytes, event_bytes, ep_size);
}

extern "C" bool valid_expert_runtime(uint8_t *image, uint64_t bytes, uint64_t event_bytes, uint64_t local_experts) {
  return Runtime::isRuntimeStorageValid(image, bytes, event_bytes, 1, local_experts);
}

extern "C" uint32_t read_ready_event(uint8_t *image) {
  Runtime::ReadyHandshakeMeta meta;
  Runtime::getReadyHandshakeMeta(image, &meta);
  return meta.ready_event;
}

extern "C" uint32_t group_list_offset(uint8_t *image, uint32_t worker_id) {
  return Runtime::getGroupedMatmulGroupListOffsetById(image, worker_id);
}

extern "C" void read_task(uint8_t *image, uint32_t index, Runtime::TaskDesc *result) {
  Runtime::getTaskDesc(image, result, index);
}

extern "C" uint64_t vector_task_indexs_end(uint8_t *image) {
  return Runtime::getVectorTaskIndexsEnd(image);
}

extern "C" bool bind_vector_task_queue(uint8_t *image, uint64_t bytes, uint32_t stage_count) {
  struct QueueReader : Runtime::AivPipelineWorkerBase<QueueReader> {};
  QueueReader reader;
  return reader.BindQueue(0, image, bytes, stage_count, nullptr, 0);
}

extern "C" void read_priority_dependencies(uint8_t *image, uint32_t worker, uint32_t task_id, uint32_t *result) {
  Runtime::TaskDesc task;
  Runtime::getTaskDesc(image, &task, task_id);
  const auto *pair = Runtime::getEventPair(image, task.dependent_event & ~Runtime::EVENT_PAIR_FLAG);
  result[0] = Runtime::getQueueLayout(image);
  result[1] = Runtime::getWorkerQueueField(image, worker, 0);
  result[2] = Runtime::getWorkerQueueField(image, worker, 1);
  result[3] = task.dependent_event;
  result[4] = pair->first_event;
  result[5] = pair->second_event;
  result[6] = result[0] == Runtime::FIFO_CANDIDATE_WORKER_QUEUES
      ? Runtime::getWorkerQueueField(image, worker, 2) : Runtime::getWorkerQueue(image, worker).end;
}

extern "C" void read_layout(uint8_t *image, uint32_t *result) {
  result[0] = Runtime::getAllEventNumTriggersOffset();
  result[1] = Runtime::getAllTasksOffset(image);
  result[2] = Runtime::getAllEventsOffset(image);
  result[3] = Runtime::getTaskIndexNumOffset(image);
  result[4] = Runtime::getCubeTaskIndexsOffset(image);
  result[5] = Runtime::getVectorTaskIndexsOffset(image);
  result[6] = Runtime::getMixTaskIndexsOffset(image);
  result[7] = Runtime::getDynamicDataOffset(image);
  result[8] = Runtime::getGroupedMatmulGroupListOffsetById(image, 1);
  result[9] = Runtime::getAtomicAddValuesOffset(image);
  result[10] = Runtime::getRuntimeTaskCapacity(image);
  result[11] = Runtime::getRuntimeEventCapacity(image);
}

extern "C" void read_task_option_values(uint32_t *result) {
  result[0] = static_cast<uint32_t>(Runtime::GroupedMatmulTaskMode::PER_EXPERT);
  result[1] = static_cast<uint32_t>(Runtime::GroupedMatmulTaskMode::SINGLE_GROUP);
  result[2] = static_cast<uint32_t>(Runtime::GroupedMatmulTaskMode::BATCHED);
  result[3] = static_cast<uint32_t>(Runtime::GroupedMatmulTaskMode::BATCHED_READY);
  result[4] = static_cast<uint32_t>(Runtime::SwiGluClampPosition::BEFORE_SILU);
  result[5] = static_cast<uint32_t>(Runtime::SwiGluClampPosition::AFTER_SILU);
  result[6] = static_cast<uint32_t>(Runtime::SwiGluTaskIteration::TILED);
  result[7] = static_cast<uint32_t>(Runtime::SwiGluTaskIteration::PERSISTENT_LANES);
  result[8] = static_cast<uint32_t>(Runtime::ShmemTaskPartition::FIXED_ROWS);
  result[9] = static_cast<uint32_t>(Runtime::ShmemTaskPartition::RUNTIME_ROWS);
  result[10] = static_cast<uint32_t>(Runtime::MegaMoeActivationWeighting::UNWEIGHTED);
  result[11] = static_cast<uint32_t>(Runtime::MegaMoeActivationWeighting::BEFORE_FC2);
  result[12] = static_cast<uint32_t>(Runtime::MegaMoeTransportPayload::TOKENS);
  result[13] = static_cast<uint32_t>(Runtime::MegaMoeTransportPayload::TOKENS_WITH_PROBABILITIES);
  result[14] = static_cast<uint32_t>(Runtime::MegaMoeTransportPayload::TOKENS_WITH_PROBABILITY_GRADIENTS);
}

extern "C" void read_protocol_profile(uint8_t *image, uint32_t *result) {
  Runtime::ReadyHandshakeMeta meta;
  Runtime::getReadyHandshakeMeta(image, &meta);
  result[0] = meta.ready_event;
  result[1] = meta.completion_event;
  result[2] = Runtime::isCycleProfileEnabled(image);
  result[3] = Runtime::getAicProfileRecordCapacity(image);
  result[4] = Runtime::getAivProfileRecordCapacity(image);
}

extern "C" bool valid_moe_task(const Runtime::TaskDesc *task, uint32_t position) {
  return Runtime::IsMoeTaskOptionsValid(*task, position);
}

extern "C" bool uses_explicit_worker_queues(uint8_t *image) {
  return Runtime::usesExplicitWorkerQueues(image);
}

extern "C" bool task_profile_enabled(uint8_t *image) {
  return Runtime::isCycleProfileEnabled(image);
}
