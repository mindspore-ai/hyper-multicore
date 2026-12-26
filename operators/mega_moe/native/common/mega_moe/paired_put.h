// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "hmc_sdk/comm/data_plane/rma.h"
#include "hmc_sdk/runtime/runtime_config.hpp"
#include "hmc_sdk/comm/data_plane/dual_qp_rma.h"
#include "common/mega_moe/task_options.h"

namespace MulticoreMoE {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__aicore__ inline void ValidatePairedPut(const MulticoreRuntime::TaskDesc &task, int64_t width, int64_t fragments) {
  namespace plane = hyper_multicore::shmem::data_plane;
  using MulticoreRuntime::GetShmemPairRole;
  using MulticoreRuntime::GetShmemTransferEngine;
  using MulticoreRuntime::ShmemTransferEngine;
  if (!MulticoreRuntime::IsTransportTaskOptionsValid(task, 0) || !GetShmemPairRole(task) ||
      GetShmemTransferEngine(task) != ShmemTransferEngine::UDMA ||
      task.extra_value_0 % width != task.task_index % width ||
      task.task_index / width == plane::my_pe() || task.extra_value_0 / width == plane::my_pe()) AscendC::Trap();
  for (uint32_t index = 0; index < 4; ++index)
    if (index != 1 && task.inputs[index].base_ptr_offset != task.task_index / fragments) AscendC::Trap();
}

/** Read current-invocation route sizes/offsets, never cached fixed-route maps. */
template <typename T>
__aicore__ inline hyper_multicore::shmem::data_plane::UdmaByteRequest MakePairedPutRequest(
    const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs, uint32_t route,
    int64_t width, int64_t fragments, uint64_t extent) {
  hyper_multicore::shmem::data_plane::UdmaByteRequest request{};
  request.peer = route / width;
  const uint32_t index = route / fragments;
  auto sizes = reinterpret_cast<__gm__ int32_t *>(inputs[task.inputs[3].input_position]);
  const int64_t total = sizes[index];
  if (total < 0) AscendC::Trap();
  const uint64_t tile = route % fragments;
  if (tile >= static_cast<uint64_t>(total) / extent + (total % extent != 0)) return request;
  const uint64_t first = tile * extent;
  const uint64_t count = total - first < extent ? total - first : extent;
  auto dst = reinterpret_cast<__gm__ int64_t *>(inputs[task.inputs[0].input_position]);
  auto src = reinterpret_cast<__gm__ int64_t *>(inputs[task.inputs[2].input_position]);
  const uint64_t limit = ~uint64_t{0} / sizeof(T);
  if (src[index] < 0 || dst[index] < 0 || first > limit || count > limit - first ||
      static_cast<uint64_t>(src[index]) > limit - first - count ||
      static_cast<uint64_t>(dst[index]) > limit - first - count) AscendC::Trap();
  request.source = inputs[task.inputs[1].input_position] + (src[index] + first) * sizeof(T);
  request.destination = inputs[task.outputs[0].input_position] + (dst[index] + first) * sizeof(T);
  request.bytes = count * sizeof(T);
  return request;
}

/** Partner index is compiled only after proving same readiness and FIFO owner. */
template <typename T>
__aicore__ inline void CompletePairedPut(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                       int64_t ep, int64_t experts, int64_t hidden) {
  namespace plane = hyper_multicore::shmem::data_plane;
  const int64_t fragments = task.task_split_num / experts;
  const int64_t width = task.task_split_num / ep;
  ValidatePairedPut(task, width, fragments);
  if (MulticoreRuntime::GetShmemPairRole(task) ==
      static_cast<uint32_t>(MulticoreRuntime::ShmemTransferOptions::PAIR_FOLLOWER)) return;
  const uint64_t extent = static_cast<uint64_t>(task.task_split_value) * hidden;
  if (!extent) AscendC::Trap();
  plane::UdmaByteRequest requests[2]{
    MakePairedPutRequest<T>(task, inputs, task.task_index, width, fragments, extent),
    MakePairedPutRequest<T>(task, inputs, task.extra_value_0, width, fragments, extent),
  };
  plane::put_peer_pair_complete(requests);
}
#endif
}  // namespace MulticoreMoE
