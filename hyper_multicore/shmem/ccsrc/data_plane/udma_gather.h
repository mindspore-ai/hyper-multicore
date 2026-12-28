// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "data_plane/rma.h"
#include "data_plane/dual_qp_split.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace hyper_multicore::shmem::data_plane {
struct UdmaSpan {
  GM_ADDR destination;
  GM_ADDR source;
  uint32_t bytes;
  uint32_t end;
};

template <bool IsGet, typename Submit>
__aicore__ inline void post_indexed_span(const UdmaSpan &span, __ubuf__ uint8_t *scratch,
                                        int32_t peer, uint32_t qp, Submit submit) {
  if constexpr (IsGet) {
    aclshmemx_udma_qp_get_nbi<uint8_t>(span.destination, span.source, scratch, span.bytes, peer, qp, 0, submit);
  } else {
    aclshmemx_udma_qp_put_nbi<uint8_t>(span.destination, span.source, scratch, span.bytes, peer, qp, 0, submit);
  }
}

/** Submit bounded groups of PUTs on the caller-owned queues, then retire the whole
 * window before the caller publishes credits. Split even a single contiguous span. */
template <typename Span>
__aicore__ inline void put_indexed_rows_complete(uint32_t rows, int32_t peer, bool dual_qp,
                                                AscendC::TPipe &pipe, const Span &span, uint32_t qp_base = 0) {
  constexpr uint32_t kBatch = 32;
  constexpr uint32_t kWqeBytes = 64;
  AscendC::TBuf<AscendC::TPosition::VECCALC> staging;
  pipe.InitBuffer(staging, kBatch * kWqeBytes);
  auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(staging.Get<uint8_t>().GetPhyAddr());
  const uint32_t split = dual_qp ? (rows + 1) / 2 : rows;
  uint32_t batches = 0;
  for (uint32_t row = 0; row < rows;) {
    const uint32_t limit = row < split ? split : rows;
    const uint32_t qp = dual_qp ? batches % 2 : 0;
    aclshmemx_submit_state_t state{};
    for (uint32_t i = 0; i < kBatch; ++i) {
      const auto item = span(row, limit);
      row = item.end;
      if (row == limit || i + 1 == kBatch) {
        post_indexed_span<false>(item, scratch, peer, qp_base + qp, aclshmemx_submit_t{state});
        break;
      }
      post_indexed_span<false>(item, scratch, peer, qp_base + qp, aclshmemx_defer_t{state});
    }
    ++batches;
  }
  if (batches) aclshmemx_udma_qp_quiet(peer, qp_base);
  if (dual_qp && batches > 1) aclshmemx_udma_qp_quiet(peer, qp_base + 1);
}

// Keep a span intact at the split and choose the side with the smaller imbalance.
__aicore__ inline bool start_second_qp(uint32_t begin, uint32_t end, uint32_t cut, bool last) {
  return begin >= cut || (end > cut && (last || cut - begin <= end - cut));
}

/** Post a gather of up to 128 ordered entries on the caller-owned QPs without waiting for completion.
 * `span` coalesces consecutive entries. Stripe across address ranges without splitting a span.
 * Optional contiguous tails share the final submission on the active QP.
 * Returns true if QP1 was used (caller must quiet QP0, and QP1 when true).
 */
template <bool IsGet = true, typename Span>
__aicore__ inline bool gather_udma_post(uint32_t entries, uint32_t entry_bytes, int32_t peer, bool dual_qp,
                                        __ubuf__ uint8_t *scratch, const Span &span,
                                        const UdmaSpan *tail = nullptr, const UdmaSpan *tail2 = nullptr,
                                        uint32_t qp_base = 0) {
  constexpr uint32_t kMaxEntries = 128;
  constexpr uint32_t kWqeBytes = 64;
  if (entries == 0) return false;
  if (entries > kMaxEntries) AscendC::Trap();
  const uint32_t bytes = entries * entry_bytes + (tail == nullptr ? 0 : tail->bytes);
  const uint32_t cut = dual_qp ? dual_qp_first_bytes(bytes) : bytes;
  // Choosing the following boundary can place the crossing span on QP0.
  const uint32_t first_slots = cut < bytes ? cut / entry_bytes + 1 : entries;
  auto pending = span(0, entries);
  aclshmemx_submit_state_t state{};
  uint32_t qp = 0;
  while (pending.end < entries) {
    const auto get = span(pending.end, entries);
    const uint32_t begin = pending.end * entry_bytes;
    const uint32_t end = get.end * entry_bytes;
    // Keep both stripes nonempty when there are multiple spans and a byte split.
    const bool switch_qp = qp == 0 && cut < bytes && start_second_qp(begin, end, cut, get.end == entries);
    if (switch_qp) {
      post_indexed_span<IsGet>(pending, scratch, peer, qp_base + qp, aclshmemx_submit_t{state});
      qp = 1;
      scratch += first_slots * kWqeBytes;
      state = aclshmemx_submit_state_t{};
    } else {
      post_indexed_span<IsGet>(pending, scratch, peer, qp_base + qp, aclshmemx_defer_t{state});
    }
    pending = get;
  }
  if (tail != nullptr && tail2 != nullptr) {
    post_indexed_span<IsGet>(pending, scratch, peer, qp_base + qp, aclshmemx_defer_t{state});
    post_indexed_span<IsGet>(*tail, scratch, peer, qp_base + qp, aclshmemx_defer_t{state});
    post_indexed_span<IsGet>(*tail2, scratch, peer, qp_base + qp, aclshmemx_submit_t{state});
  } else if (tail != nullptr) {
    post_indexed_span<IsGet>(pending, scratch, peer, qp_base + qp, aclshmemx_defer_t{state});
    post_indexed_span<IsGet>(*tail, scratch, peer, qp_base + qp, aclshmemx_submit_t{state});
  } else if (tail2 != nullptr) {
    post_indexed_span<IsGet>(pending, scratch, peer, qp_base + qp, aclshmemx_defer_t{state});
    post_indexed_span<IsGet>(*tail2, scratch, peer, qp_base + qp, aclshmemx_submit_t{state});
  } else {
    post_indexed_span<IsGet>(pending, scratch, peer, qp_base + qp, aclshmemx_submit_t{state});
  }
  return qp != 0;
}

/** Complete a gather of up to 128 ordered entries on the caller-owned QPs.
 * `span` coalesces consecutive entries. Stripe across address ranges without splitting a span.
 * Optional contiguous tails share the last submission and completion wait.
 */
template <bool IsGet = true, typename Span>
__aicore__ inline void gather_udma_complete(uint32_t entries, uint32_t entry_bytes, int32_t peer, bool dual_qp,
                                          AscendC::TPipe &pipe, const Span &span,
                                          const UdmaSpan *tail = nullptr, const UdmaSpan *tail2 = nullptr,
                                          uint32_t qp_base = 0) {
  constexpr uint32_t kMaxEntries = 128;
  constexpr uint32_t kWqeBytes = 64;
  if (entries == 0) return;
  if (entries > kMaxEntries) AscendC::Trap();
  const uint32_t bytes = entries * entry_bytes + (tail == nullptr ? 0 : tail->bytes);
  const uint32_t cut = dual_qp ? dual_qp_first_bytes(bytes) : bytes;
  const uint32_t slots = entries + (cut < bytes) + (tail != nullptr) + (tail2 != nullptr);
  AscendC::TBuf<AscendC::TPosition::VECCALC> staging;
  pipe.InitBuffer(staging, slots * kWqeBytes);
  auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(staging.Get<uint8_t>().GetPhyAddr());
  const bool used_qp1 =
      gather_udma_post<IsGet>(entries, entry_bytes, peer, dual_qp, scratch, span, tail, tail2, qp_base);
  aclshmemx_udma_qp_quiet(peer, qp_base);
  if (used_qp1) aclshmemx_udma_qp_quiet(peer, qp_base + 1);
}
}  // namespace hyper_multicore::shmem::data_plane
#endif
