// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "data_plane/rma.h"
#include "data_plane/dual_qp_split.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace hyper_multicore::shmem::data_plane {
struct UdmaGetSpan {
  static constexpr uint32_t kWqes = 1;
  GM_ADDR destination;
  GM_ADDR source;
  uint32_t bytes;
  uint32_t end;
};

__aicore__ inline void post_gather_span(const UdmaGetSpan &get, __ubuf__ uint8_t *scratch,
                                       int32_t peer, uint32_t qp, aclshmemx_submit_state_t &state, bool last) {
  if (last) {
    aclshmemx_udma_qp_get_nbi<uint8_t>(get.destination, get.source, scratch, get.bytes,
                                     peer, qp, 0, aclshmemx_submit_t{state});
  } else {
    aclshmemx_udma_qp_get_nbi<uint8_t>(get.destination, get.source, scratch, get.bytes,
                                     peer, qp, 0, aclshmemx_defer_t{state});
  }
}

struct UdmaGetPair {
  static constexpr uint32_t kWqes = 2;
  UdmaGetSpan first;
  UdmaGetSpan second;
  uint32_t end;
};

__aicore__ inline void post_gather_span(const UdmaGetPair &get, __ubuf__ uint8_t *scratch,
                                       int32_t peer, uint32_t qp, aclshmemx_submit_state_t &state, bool last) {
  post_gather_span(get.first, scratch, peer, qp, state, false);
  post_gather_span(get.second, scratch, peer, qp, state, last);
}

/** Complete a gather of up to 128 ordered entries on the caller-owned QPs.
 * `span` coalesces consecutive entries. Stripe at the closest boundary between spans.
 */
template <typename Span>
__aicore__ inline void gather_udma_complete(uint32_t entries, uint32_t entry_bytes, int32_t peer, bool dual_qp,
                                          AscendC::TPipe &pipe, const Span &span) {
  constexpr uint32_t kMaxEntries = 128;
  constexpr uint32_t kWqeBytes = 64;
  if (entries == 0) return;
  if (entries > kMaxEntries) AscendC::Trap();
  const uint32_t bytes = entries * entry_bytes;
  const uint32_t cut = dual_qp ? dual_qp_first_bytes(bytes) : bytes;
  // Choosing the following boundary can place the crossing span on QP0.
  const uint32_t first_slots = cut < bytes ? cut / entry_bytes + 1 : entries;
  const uint32_t slots = entries + (cut < bytes);
  auto pending = span(0, entries);
  constexpr uint32_t kSpanWqeBytes = decltype(pending)::kWqes * kWqeBytes;
  AscendC::TBuf<AscendC::TPosition::VECCALC> staging;
  pipe.InitBuffer(staging, slots * kSpanWqeBytes);
  auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(staging.Get<uint8_t>().GetPhyAddr());
  aclshmemx_submit_state_t state{};
  uint32_t qp = 0;
  while (pending.end < entries) {
    const auto get = span(pending.end, entries);
    const uint32_t begin = pending.end * entry_bytes;
    const uint32_t end = get.end * entry_bytes;
    // Keep both stripes nonempty when there are multiple spans and a byte split.
    const bool switch_qp = qp == 0 && cut < bytes &&
        (begin >= cut || (end > cut && (get.end == entries || cut - begin <= end - cut)));
    post_gather_span(pending, scratch, peer, qp, state, switch_qp);
    if (switch_qp) {
      qp = 1;
      scratch += first_slots * kSpanWqeBytes;
      state = aclshmemx_submit_state_t{};
    }
    pending = get;
  }
  post_gather_span(pending, scratch, peer, qp, state, true);
  aclshmemx_udma_qp_quiet(peer, 0);
  if (qp != 0) aclshmemx_udma_qp_quiet(peer, qp);
}
}  // namespace hyper_multicore::shmem::data_plane
#endif
