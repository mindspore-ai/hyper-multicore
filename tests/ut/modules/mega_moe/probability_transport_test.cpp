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
#include <cstdint>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>

#define __aicore__
#define __gm__

// Use host stand-ins for synchronization and transport primitives. Layout and
// task decoding below compile the production header itself.
namespace AscendC {
[[noreturn]] inline void Trap() { std::abort(); }
enum class HardEvent {};
struct Pipe {
  uint32_t FetchEventID(HardEvent) { return 0; }
};
inline Pipe *GetTPipePtr() { return nullptr; }
template <HardEvent event>
inline void SetFlag(uint32_t) {}
template <HardEvent event>
inline void WaitFlag(uint32_t) {}
}  // namespace AscendC
using AscendC::GetTPipePtr;
#include "hyper_multicore/ops/runtime/runtime_config.hpp"
#include "hyper_multicore/ops/runtime/runtime_storage_bounds_host.h"

#include "hyper_multicore/ops/common/swiglu_task_options.h"
#include "hyper_multicore/ops/common/mega_moe/probability_abi.h"


using GM_ADDR = uint8_t *;
struct CopyCall {
  int64_t elements;
  int peer;
  uint64_t burst_bytes;
};
std::vector<CopyCall> calls;

template <typename T>
void PullToLocal(GM_ADDR destination, GM_ADDR source, int64_t elements, int peer,
                 uint64_t burst_bytes = 4 * 1024) {
  calls.push_back({elements, peer, burst_bytes});
  std::memcpy(destination, source, elements * sizeof(T));
}
// Simulate only the transport endpoints. A credit records how many copies had
// completed at publication, including the zero-row case.
int published;
constexpr int ACLSHMEM_SIGNAL_ADD = 1;
void aclshmemx_signal_op(int32_t *event, int step, int op, int peer) {
  assert((peer == 1 || peer == 2) && step == 1 && op == ACLSHMEM_SIGNAL_ADD);
  published = static_cast<int>(calls.size());
  *event += step;
}

namespace hyper_multicore {
template <class T>
struct PutMemSignalKernel {
  void Init(GM_ADDR dst, int64_t to, GM_ADDR src, int64_t from, int64_t count, GM_ADDR, int, int, int,
            int peer, bool, void *) {
    PullToLocal<T>(dst + to * sizeof(T), src + from * sizeof(T), count, peer);
  }
  void Process(bool notify) { assert(!notify); }
};

namespace shmem::data_plane {
enum class TransferEngine { Mte, Udma };
enum class SignalOp { Add };
int my_pe() { return 0; }
struct UdmaByteRequest {
  int peer;
  GM_ADDR source;
  GM_ADDR destination;
  uint64_t bytes;
};
void put_peer_pair_complete(UdmaByteRequest *requests) {
  for (int i = 0; i < 2; ++i) {
    const auto &request = requests[i];
    PullToLocal<uint8_t>(request.destination, request.source, request.bytes, request.peer);
  }
}
template <bool Pull, class T>
void transfer_dual_qp_complete(GM_ADDR, GM_ADDR, int64_t, int) { assert(false); }
template <class T>
void get_complete(GM_ADDR dst, GM_ADDR src, int64_t count, int peer, TransferEngine) {
  PullToLocal<T>(dst, src, count, peer);
}
template <class T>
void put_complete(GM_ADDR dst, GM_ADDR src, int64_t count, int peer, TransferEngine engine) {
  get_complete<T>(dst, src, count, peer, engine);
}
void signal(int32_t *event, int step, SignalOp, int peer) {
  aclshmemx_signal_op(event, step, ACLSHMEM_SIGNAL_ADD, peer);
}
}  // namespace shmem::data_plane
}  // namespace hyper_multicore

void put_mem_signal_kernel(GM_ADDR dst, int64_t to, GM_ADDR src, int64_t from, int64_t count, GM_ADDR events,
                           int64_t id, int step, void *, int, int peer, bool) {
  PullToLocal<uint16_t>(dst + to * 2, src + from * 2, count, peer);
  aclshmemx_signal_op(reinterpret_cast<int32_t *>(events) + id, step, ACLSHMEM_SIGNAL_ADD, peer);
}
#define HYPER_MULTICORE_MULTICORE_GET_MEM_H
#include "hyper_multicore/ops/common/mega_moe/transport.h"

void CheckGradient(MulticoreRuntime::TaskDesc task, GM_ADDR *parameters, GM_ADDR tiling, float *probabilities,
                   int elements) {
  using namespace MulticoreRuntime;  // NOLINT(build/namespaces)
  auto *destination = reinterpret_cast<uint16_t *>(parameters[0]);
  auto *source = reinterpret_cast<uint16_t *>(parameters[1]);
  int32_t events[2] = {};
  published = -1;
  task.trigger_event = 1;
  task.task_type = TaskType::TASK_SHMEM_PUT_MEM_SIGNAL;
  task.outputs[1].input_position = ProbabilityLayout::BACKWARD_POSITION;
  parameters[ProbabilityLayout::BACKWARD_POSITION] = reinterpret_cast<GM_ADDR>(probabilities);
  task.extra_value_1 = static_cast<uint32_t>(MegaMoeTransportPayload::TOKENS_WITH_PROBABILITY_GRADIENTS);
  assert(IsTransportTaskOptionsValid(task, ProbabilityLayout::BACKWARD_POSITION));
  probabilities[64 + 3] = 1.25f;
  ExecuteClassicTransfer<uint16_t>(task, parameters, tiling, reinterpret_cast<GM_ADDR>(events));
  assert(events[0] == 0 && events[1] == 1 && published == (elements ? 2 : 0));
  assert(static_cast<int>(calls.size()) == published);
  assert(probabilities[96 + 5] == (elements ? 1.25f : -1.0f));
  assert(destination[20] == (elements ? source[12] : 0));
  if (elements) {
    assert(calls[0].elements == (__NPU_ARCH__ == 3510 ? elements : elements / 4));
    assert(calls[1].elements == (__NPU_ARCH__ == 3510 ? elements / 4 : elements));
  }
}

#if __NPU_ARCH__ == 3510
void CheckPairedPut() {
  using namespace MulticoreRuntime;  // NOLINT(build/namespaces)
  uint16_t src[8] = {1, 2, 3, 4, 5, 6, 7, 8}, dst[8] = {};
  int64_t offsets[] = {0, 0, 4}, tiling[] = {0, 3, 3, 4};
  int32_t sizes[] = {0, 4, 4}, events[3] = {};
  GM_ADDR inputs[] = {reinterpret_cast<GM_ADDR>(dst), reinterpret_cast<GM_ADDR>(src),
                      reinterpret_cast<GM_ADDR>(offsets), reinterpret_cast<GM_ADDR>(sizes)};
  TaskDesc task = {};
  task.task_type = TaskType::TASK_SHMEM_PUT_MEM_SIGNAL;
  task.task_split_num = 3;
  task.task_split_value = 1;
  task.num_inputs = 4;
  task.num_outputs = 1;
  task.inputs[0].input_position = task.inputs[2].input_position = 2;
  task.inputs[1].input_position = 1;
  task.inputs[3].input_position = 3;
  calls.clear();
  for (int i : {1, 2}) {
    task.task_index = task.trigger_event = i;
    task.extra_value_0 = 3 - i;
    auto role = i == 1 ? ShmemTransferOptions::PAIR_LEADER : ShmemTransferOptions::PAIR_FOLLOWER;
    task.extra_value_1 = static_cast<uint32_t>(role) | static_cast<uint32_t>(ShmemTransferOptions::DUAL_QP) |
                         static_cast<uint32_t>(ShmemTransferEngine::UDMA);
    for (int index : {0, 2, 3}) task.inputs[index].base_ptr_offset = i;
    ExecuteClassicTransfer<uint16_t>(task, inputs, reinterpret_cast<GM_ADDR>(tiling),
                                     reinterpret_cast<GM_ADDR>(events));
    assert(events[i] == 1 && calls.size() == 2 && published == 2);
  }
  assert(calls[0].peer == 1 && calls[1].peer == 2 && std::memcmp(dst, src, sizeof(src)) == 0);
}
#endif

void CheckPlanes(const float *probabilities, bool weighted, int first, int elements) {
  for (int row = 0; row < 32; ++row) {
    const bool copied = weighted && row >= first && row < first + elements / 4;
    assert(probabilities[32 + row] == (copied ? probabilities[row - 2] : -1.0f));
    assert(probabilities[64 + row] == -1.0f);
    assert(probabilities[96 + row] == -1.0f);
  }
}

void CheckTokenPull(const std::vector<CopyCall> &transfers, bool weighted, int elements) {
  assert(transfers.size() == (weighted ? 2U : 1U));
  assert(transfers.back().peer == 1);
  assert(transfers.back().elements == elements);
  assert(transfers.back().burst_bytes == 4 * 1024);
}

void CheckTransfer(bool weighted, bool runtime_rows, int32_t size, int start, int elements, bool push = false) {
  using namespace MulticoreRuntime;  // NOLINT(build/namespaces)
  uint16_t source[64], destination[64];
  float probabilities[4 * 32];
  for (int index = 0; index < 64; ++index) {
    source[index] = index + 100;
    destination[index] = 0;
  }
  for (int index = 0; index < 4 * 32; ++index) {
    probabilities[index] = index < 32 ? index + 0.25f : -1.0f;
  }
  int64_t destination_offset = 12, source_offset = 4;
  int64_t tiling[] = {0, 2, 4, 4};
  GM_ADDR parameters[26] = {};
  parameters[0] = reinterpret_cast<GM_ADDR>(destination);
  parameters[1] = reinterpret_cast<GM_ADDR>(source);
  parameters[2] = reinterpret_cast<GM_ADDR>(&destination_offset);
  parameters[3] = reinterpret_cast<GM_ADDR>(&source_offset);
  parameters[4] = reinterpret_cast<GM_ADDR>(&size);
  parameters[ProbabilityLayout::FORWARD_POSITION] = reinterpret_cast<GM_ADDR>(probabilities);
  TaskDesc task = {};
  task.num_inputs = 4;
  task.task_index = 5;  // Peer 1, second tile.
  task.task_split_num = 8;
  task.task_split_value = 2;
  task.inputs[0].input_position = 2;
  task.inputs[1].input_position = 1;
  task.inputs[2].input_position = 3;
  task.inputs[3].input_position = 4;
  task.outputs[0].input_position = 0;
  task.outputs[1].input_position = ProbabilityLayout::FORWARD_POSITION;
  task.outputs[1].data_type = ProbabilityLayout::ELEMENT_BYTES;
  task.outputs[1].dim[0] = ProbabilityLayout::PLANES;
  task.outputs[1].dim[1] = 32;
  task.num_outputs = weighted ? 2 : 1;
  task.extra_value_1 = weighted ? static_cast<uint32_t>(MegaMoeTransportPayload::TOKENS_WITH_PROBABILITIES) : 0;
  if (runtime_rows) {
    task.extra_value_1 |= static_cast<uint32_t>(ShmemTaskPartition::RUNTIME_ROWS);
  }
  calls.clear();
  if (push) return CheckGradient(task, parameters, reinterpret_cast<GM_ADDR>(tiling), probabilities, elements);
  ExecuteMoeShmemGetMem<uint16_t>(task, parameters, reinterpret_cast<GM_ADDR>(tiling));
  if (elements == 0) {
    assert(calls.empty());
    assert(probabilities[32 + 5] == -1.0f);
    assert(destination[20] == 0);
    return;
  }
  CheckTokenPull(calls, weighted, elements);
  for (int index = 0; index < elements; ++index) {
    assert(destination[destination_offset + start + index] == source[source_offset + start + index]);
  }
  CheckPlanes(probabilities, weighted, (destination_offset + start) / 4, elements);
  if (weighted) {
    assert(calls[0].peer == 1);
    assert(calls[0].elements == elements / 4);
  }
}

int main() {
#if __NPU_ARCH__ == 3510
  CheckPairedPut();
#endif
  CheckTransfer(true, false, 8, 8, 0, true);
  CheckTransfer(true, false, 12, 8, 4, true);
  for (bool weighted : {false, true}) {
    CheckTransfer(weighted, false, 0, 8, 0);
    CheckTransfer(weighted, false, 8, 8, 0);
    CheckTransfer(weighted, false, 12, 8, 4);
    CheckTransfer(weighted, false, 20, 8, 8);
    CheckTransfer(weighted, true, 4, 4, 0);
    CheckTransfer(weighted, true, 8, 4, 4);
    CheckTransfer(weighted, true, 20, 12, 8);
  }
}
