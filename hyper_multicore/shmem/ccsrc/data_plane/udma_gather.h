// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "data_plane/rma.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace hyper_multicore::shmem::data_plane {
struct UdmaGetSpan {
  GM_ADDR destination;
  GM_ADDR source;
  uint32_t bytes;
  uint32_t end;
};

/** Complete a gather of up to 128 ordered entries on the caller-owned QPs.
 * `span` coalesces entries within [begin, limit) and returns the next entry.
 */
template <typename Span>
__aicore__ inline void gather_udma_complete(uint32_t entries, int32_t peer, bool dual_qp,
                                          AscendC::TPipe &pipe, const Span &span) {
  constexpr uint32_t kBatch = 64;
  constexpr uint32_t kWqeBytes = 64;
  if (entries == 0) return;
  if (entries > 2 * kBatch) AscendC::Trap();
  AscendC::TBuf<AscendC::TPosition::VECCALC> staging;
  pipe.InitBuffer(staging, 2 * kBatch * kWqeBytes);
  auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(staging.Get<uint8_t>().GetPhyAddr());
  for (uint32_t begin = 0; begin < entries; begin += kBatch) {
    const uint32_t end = begin + kBatch < entries ? begin + kBatch : entries;
    const uint32_t qp = dual_qp ? begin / kBatch : 0;
    auto batch_scratch = scratch + qp * kBatch * kWqeBytes;
    aclshmemx_submit_state_t state{};
    for (uint32_t entry = begin; entry < end;) {
      const auto get = span(entry, end);
      if (get.end == end) {
        aclshmemx_udma_qp_get_nbi<uint8_t>(get.destination, get.source, batch_scratch, get.bytes,
                                         peer, qp, 0, aclshmemx_submit_t{state});
      } else {
        aclshmemx_udma_qp_get_nbi<uint8_t>(get.destination, get.source, batch_scratch, get.bytes,
                                         peer, qp, 0, aclshmemx_defer_t{state});
      }
      entry = get.end;
    }
    if (!dual_qp) aclshmemx_udma_qp_quiet(peer, qp);
  }
  if (dual_qp) {
    aclshmemx_udma_qp_quiet(peer, 0);
    if (entries > kBatch) aclshmemx_udma_qp_quiet(peer, 1);
  }
}
}  // namespace hyper_multicore::shmem::data_plane
#endif
