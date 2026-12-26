// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_REPLICA_GRADIENT_UDMA_H
#define HYPER_MULTICORE_REPLICA_GRADIENT_UDMA_H

#include "hmc_sdk/comm/cann/device.h"
#include "hmc_sdk/runtime/runtime_config.hpp"
#include "common/mega_moe/replica_gradient_bands.h"
#include "shmem.h"

namespace MulticoreRuntime {

__aicore__ inline uint32_t ReplicaGradientChunkSize(int64_t elements, int64_t offset, uint32_t chunk_elements) {
  return static_cast<uint32_t>(elements - offset < chunk_elements ? elements - offset : chunk_elements);
}

__aicore__ inline void ValidateReplicaGradientUdmaLayout(GM_ADDR scratch, uint64_t chunk_elements, uint64_t workers) {
  if (scratch == nullptr || reinterpret_cast<uint64_t>(scratch) % kReplicaFlagLineBytes != 0 ||
      chunk_elements == 0 || chunk_elements % 8 != 0 || chunk_elements > (1U << 19) ||
      workers != 4) {
    AscendC::Trap();
  }
}

#if !defined(__DAV_CUBE__) && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
// Load a second independent tile before waiting on the first. Four 32 KiB
// ranges occupy the same 128 KiB UB allocation as two serial 64 KiB ranges.
__aicore__ inline void AddStagedReplicaTiles(AscendC::GlobalTensor<float> &home,
                                            AscendC::GlobalTensor<float> &guest,
                                            AscendC::LocalTensor<float> storage, uint32_t count) {
  constexpr uint32_t width = 8192;
  for (uint32_t slot = 0; slot < 2 && slot * width < count; ++slot) {
    const uint32_t start = slot * width;
    const uint32_t size = count - start < width ? count - start : width;
    LoadReplicaGradientBlock(storage[2 * start], storage[2 * start + width],
                                    home, guest, start, size, slot);
  }
  for (uint32_t offset = 0; offset < count; offset += width) {
    const uint32_t slot = (offset / width) % 2;
    const uint32_t size = count - offset < width ? count - offset : width;
    auto local = storage[2 * slot * width];
    auto fetched = storage[(2 * slot + 1) * width];
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
    AscendC::Add(local, local, fetched, size);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(slot);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(slot);
    AscendC::SetAtomicNone();
    AscendC::DataCopyExtParams params{1, size * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPad(home[offset], local, params);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    const uint32_t next = offset + 2 * width;
    if (next < count) {
      const uint32_t length = count - next < width ? count - next : width;
      LoadReplicaGradientBlock(local, fetched, home, guest, next, length, slot);
    }
  }
  // Both arithmetic slots must drain before reusing the network bank or publishing ACK.
  AscendC::PipeBarrier<PIPE_ALL>();
}

#endif

// A caller must reserve every (peer, qp) for this helper alone.
// Source/slot iteration remains in the caller's existing deterministic order.
__aicore__ inline void AddReplicaGradientUdma(GM_ADDR output, GM_ADDR source, int64_t elements,
                                             int32_t peer, int32_t worker, int32_t workers,
                                             GM_ADDR scratch, uint32_t chunk_elements, uint32_t qp) {
#if !defined(__DAV_CUBE__) && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  ValidateReplicaGradientUdmaLayout(scratch, chunk_elements, workers);
  if (peer < 0 || peer >= aclshmem_n_pes() || elements <= 0 || worker < 0 || worker >= workers) {
    AscendC::Trap();
  }
  const int64_t stride = static_cast<int64_t>(workers) * chunk_elements;
  int64_t offset = static_cast<int64_t>(worker) * chunk_elements;
  if (peer == aclshmem_my_pe() ||
      !hyper_multicore::shmem::cann::device::supports_udma(peer)) {
    // Two guests of one expert may have different transports. Use the
    // same owner for each FP32 element across peers: the mapped reader's
    // internal 4K tiles must not redistribute the UDMA chunks among lanes.
    for (; offset < elements; offset += stride) {
      const auto bytes = offset * sizeof(float);
      const auto count = ReplicaGradientChunkSize(elements, offset, chunk_elements);
      AddReplicaGradient(output + bytes, source + bytes, count, peer, 0, 1);
    }
    return;
  }
  if (qp >= hyper_multicore::shmem::cann::device::udma_qp_count()) {
    AscendC::Trap();
  }
  if (offset >= elements) {
    return;
  }
  // Keep network banks unchanged while amortizing arithmetic fences over 64 KiB tiles.
  constexpr uint32_t tile_elements = 16384;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> arithmetic;
  AscendC::TBuf<AscendC::TPosition::VECOUT> wqe;
  pipe.InitBuffer(arithmetic, 2 * tile_elements * sizeof(float));
  pipe.InitBuffer(wqe, ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE);
  auto local = arithmetic.Get<float>();
  auto *wqe_bytes = reinterpret_cast<__ubuf__ uint8_t *>(wqe.Get<uint8_t>().GetPhyAddr());
  auto *remote = reinterpret_cast<__gm__ uint8_t *>(source);
  auto *staging = reinterpret_cast<__gm__ float *>(scratch) +
                  static_cast<int64_t>(worker) * 2 * chunk_elements;
  const uint32_t initial = ReplicaGradientChunkSize(elements, offset, chunk_elements);
  aclshmemx_udma_qp_get_nbi<uint8_t>(reinterpret_cast<__gm__ uint8_t *>(staging),
      remote + offset * sizeof(float), wqe_bytes, initial * sizeof(float), peer, qp, EVENT_ID0);
  uint32_t bank = 0;
  while (offset < elements) {
    aclshmemx_udma_qp_quiet(peer, qp);
    const int64_t next = offset + stride;
    const uint32_t count = ReplicaGradientChunkSize(elements, offset, chunk_elements);
    if (next < elements) {
      const uint32_t next_count = ReplicaGradientChunkSize(elements, next, chunk_elements);
      aclshmemx_udma_qp_get_nbi<uint8_t>(
          reinterpret_cast<__gm__ uint8_t *>(staging + (1 - bank) * chunk_elements),
          remote + next * sizeof(float), wqe_bytes, next_count * sizeof(float), peer, qp, EVENT_ID0);
    }
    AscendC::GlobalTensor<float> home, guest;
    home.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output) + offset, count);
    guest.SetGlobalBuffer(staging + bank * chunk_elements, count);
    AddStagedReplicaTiles(home, guest, local, count);
    bank = 1 - bank;
    offset = next;
  }
  pipe.Destroy();
#else
  AddReplicaGradient(output, source, elements, peer, worker, workers);
#endif
}

}  // namespace MulticoreRuntime
#endif  // HYPER_MULTICORE_REPLICA_GRADIENT_UDMA_H
