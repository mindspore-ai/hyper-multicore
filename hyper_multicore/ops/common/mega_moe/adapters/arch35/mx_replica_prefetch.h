// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include "common/mega_moe/replica_weight_ready.h"
#include "data_plane/rma.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_replica_edges.h"

namespace MulticoreMx {
// All projections and the gradient reader use the same dedicated queue per lane.
// Indexed token transport can use QP1 if at least six queues are available.
__aicore__ inline MxReplicaQueues GetMxReplicaQueues(bool indexed) {
  const auto queues = MxReplicaQueueLayout(hyper_multicore::shmem::cann::device::udma_qp_count(), indexed);
  if (!queues.lanes) AscendC::Trap();
  return queues;
}

__aicore__ inline uint32_t FirstMxReplicaQp(bool indexed) {
  return GetMxReplicaQueues(indexed).first;
}

__aicore__ inline void PutMxWeightUdma(GM_ADDR destination, GM_ADDR source, uint64_t bytes,
                                      uint32_t peer, uint32_t qp) {
  namespace device = hyper_multicore::shmem::cann::device;
  uint64_t ub_address, ub_bytes;
  if (!device::query_mte_resources(peer, ub_address, ub_bytes) ||
      ub_bytes < ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE || qp >= device::udma_qp_count()) AscendC::Trap();
  auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(ub_address);
  while (bytes) {
    const uint32_t size = bytes < (1U << 28) ? bytes : (1U << 28);
    aclshmemx_udma_qp_put_nbi<uint8_t>(destination, source, scratch, size, peer, qp, 0);
    destination += size;
    source += size;
    bytes -= size;
    if (bytes) aclshmemx_udma_qp_quiet(peer, qp);
  }
}

__aicore__ inline bool MxUdmaPeer(uint32_t peer) {
  return (aclshmemi_get_state()->topo_list[peer] & ACLSHMEM_TRANSPORT_UDMA) != 0;
}
}  // namespace MulticoreMx
