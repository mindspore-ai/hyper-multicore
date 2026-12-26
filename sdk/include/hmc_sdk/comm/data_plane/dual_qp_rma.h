// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rma.h"
#include "dual_qp_split.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace hyper_multicore::shmem::data_plane {
struct UdmaByteRequest {
  GM_ADDR destination;
  GM_ADDR source;
  uint64_t bytes;
  int32_t peer;
};

/** Each in-flight QP has its own staging slot until the batch is quiet. */
template <bool IsGet, uint32_t Qps>
__aicore__ inline void post_udma_batch(const UdmaByteRequest &request, uint64_t offset,
                                     __ubuf__ uint8_t *scratch, bool (&posted)[Qps]) {
  if (offset >= request.bytes) return;
  const uint32_t bytes = request.bytes - offset < kUdmaBatchBytes ? request.bytes - offset : kUdmaBatchBytes;
  const uint32_t first = Qps == 2 ? dual_qp_first_bytes(bytes) : bytes;
  for (uint32_t qp = 0; qp < Qps; ++qp) {
    const uint32_t begin = qp == 0 ? 0 : first;
    const uint32_t length = qp == 0 ? first : bytes - first;
    if (!length) continue;
    auto buffer = scratch + qp * ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE;
    if constexpr (IsGet) {
      aclshmemx_udma_qp_get_nbi<uint8_t>(request.destination + offset + begin, request.source + offset + begin,
                                       buffer, length, request.peer, qp, 0);
    } else {
      aclshmemx_udma_qp_put_nbi<uint8_t>(request.destination + offset + begin, request.source + offset + begin,
                                       buffer, length, request.peer, qp, 0);
    }
    posted[qp] = true;
  }
}

template <uint32_t Qps, uint32_t Count>
__aicore__ inline uint64_t validate_udma_requests(UdmaByteRequest (&requests)[Count]) {
  static_assert(Count == 1 || Count == 2);
  static_assert(Qps == 1 || Qps == 2);
  if (Qps == 2 && udma_qp_count() < Qps) AscendC::Trap();
  if constexpr (Count == 2) {
    if (requests[0].peer == requests[1].peer) AscendC::Trap();
  }
  uint64_t maximum = 0;
  for (uint32_t i = 0; i < Count; ++i) {
    if (requests[i].peer == my_pe()) AscendC::Trap();
    if (requests[i].bytes > maximum) maximum = requests[i].bytes;
  }
  return maximum;
}

/** Caller exclusively owns the selected QPs until all batches drain. */
template <bool IsGet, uint32_t Qps, uint32_t Count>
__aicore__ inline void complete_udma_requests(UdmaByteRequest (&requests)[Count]) {
  const uint64_t maximum = validate_udma_requests<Qps>(requests);
  if (maximum == 0) return;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECOUT> staging;
  pipe.InitBuffer(staging, Count * Qps * ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE);
  auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(staging.Get<uint8_t>().GetPhyAddr());
  uint64_t offset = 0;
  while (offset < maximum) {
    bool posted[Count][Qps]{};
    for (uint32_t i = 0; i < Count; ++i) {
      post_udma_batch<IsGet>(requests[i], offset,
                            scratch + Qps * i * ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE, posted[i]);
    }
    // Submission is not completion. Payload, scratch reuse and caller credits
    // are all ordered after every queue that was actually used in this batch.
    for (uint32_t i = 0; i < Count; ++i)
      for (uint32_t qp = 0; qp < Qps; ++qp)
        if (posted[i][qp]) aclshmemx_udma_qp_quiet(requests[i].peer, qp);
    const uint64_t remaining = maximum - offset;
    offset += remaining < kUdmaBatchBytes ? remaining : kUdmaBatchBytes;
  }
}

template <bool IsGet, typename T>
__aicore__ inline void transfer_dual_qp_complete(GM_ADDR destination, GM_ADDR source, int64_t elements, int32_t peer) {
  if (elements < 0 || static_cast<uint64_t>(elements) > ~uint64_t{0} / sizeof(T)) AscendC::Trap();
  UdmaByteRequest requests[1]{{destination, source, static_cast<uint64_t>(elements) * sizeof(T), peer}};
  complete_udma_requests<IsGet, 2>(requests);
}

__aicore__ inline void put_peer_pair_complete(UdmaByteRequest (&requests)[2]) {
  complete_udma_requests<false, 2>(requests);
}

__aicore__ inline void get_peer_pair_complete(UdmaByteRequest (&requests)[2]) {
  complete_udma_requests<true, 1>(requests);
}
}  // namespace hyper_multicore::shmem::data_plane
#endif
