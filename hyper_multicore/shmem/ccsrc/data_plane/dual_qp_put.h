// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "data_plane/rma.h"
#include "data_plane/dual_qp_split.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace hyper_multicore::shmem::data_plane {
// The same sender owns both QPs to this peer. Each post has its own MTE
// staging area. Deferred completion requires a quiet on both queues before
// any signal or source reuse. Intermediate batches always drain here.
template <bool Defer>
__aicore__ inline void put_striped(GM_ADDR dst, GM_ADDR src, uint64_t bytes, int32_t peer,
                                   uint32_t other) {
  if (!other || other >= udma_qp_count() || peer == my_pe()) AscendC::Trap();
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECOUT> staging;
  pipe.InitBuffer(staging, 2 * ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE);
  auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(staging.Get<uint8_t>().GetPhyAddr());
  while (bytes) {
    const uint32_t batch = bytes < kUdmaBatchBytes ? bytes : kUdmaBatchBytes;
    const uint32_t head = dual_qp_first_bytes(batch);
    aclshmemx_udma_qp_put_nbi<uint8_t>(dst, src, scratch, head, peer, 0, 0);
    if (batch > head) {
      aclshmemx_udma_qp_put_nbi<uint8_t>(dst + head, src + head, scratch + ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE,
                                         batch - head, peer, other, 0);
    }
    if (!Defer || bytes > batch) {
      aclshmemx_udma_qp_quiet(peer, 0);
      if (batch > head) aclshmemx_udma_qp_quiet(peer, other);
    }
    bytes -= batch;
    dst += batch;
    src += batch;
  }
}
}  // namespace hyper_multicore::shmem::data_plane
#endif
