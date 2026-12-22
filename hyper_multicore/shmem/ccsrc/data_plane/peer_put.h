// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "data_plane/dual_qp_rma.h"
#include "data_plane/mte_rma.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace hyper_multicore::shmem::data_plane {

// One caller owns each in-flight peer/QP pair. MTE-only writers share no queues.
// The caller supplies one pipe for the entire batch, including mixed links.
template <uint32_t Slots, DualQpSplit Split = DualQpSplit::ThreeToOne>
class PeerPuts {
 public:
  __aicore__ inline void Init(AscendC::TPipe &pipe) {
    pipe.InitBuffer(staging_, kMteBytes + Slots * kSlotBytes);
    scratch_ = reinterpret_cast<__ubuf__ uint8_t *>(staging_.Get<uint8_t>().GetPhyAddr());
  }

  __aicore__ inline void Post(uint32_t slot, int32_t peer, __gm__ int32_t *signal, int32_t generation,
                             GM_ADDR dst, GM_ADDR src, uint32_t bytes, GM_ADDR dst2 = nullptr,
                             GM_ADDR src2 = nullptr, uint32_t bytes2 = 0, bool exclusive = true) {
    if (slot >= Slots || bytes == 0 || bytes > kUdmaBatchBytes || bytes2 > kUdmaBatchBytes) {
      AscendC::Trap();
      return;
    }
    if (!exclusive || !cann::device::supports_dual_qp(peer)) {
      // Root reachability was checked collectively before provisioning the pool.
      mte_rma::put_nbi(dst, src, scratch_, kMteBytes, bytes, peer, 0U);
      mte_rma::quiet();
      if (bytes2 != 0U) {
        mte_rma::put_nbi(dst2, src2, scratch_, kMteBytes, bytes2, peer, 0U);
        mte_rma::quiet();
      }
      signal_set(signal, generation, peer);
      return;
    }
    auto &op = pending_[slot];
    op.peer = peer;
    op.signal = signal;
    op.generation = generation;
    auto scratch = scratch_ + kMteBytes + slot * kSlotBytes;
    if (bytes2 == 0U) {
      post_udma_batch<false, 2, Split>({dst, src, bytes, peer}, 0, scratch, op.posted);
    } else {
      aclshmemx_udma_qp_put_nbi<uint8_t>(dst, src, scratch, bytes, peer, 0U, 0U);
      aclshmemx_udma_qp_put_nbi<uint8_t>(dst2, src2, scratch + ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE,
                                         bytes2, peer, 1U, 0U);
      op.posted[0] = op.posted[1] = true;
    }
  }

  __aicore__ inline void Complete(uint32_t slot) {
    auto &op = pending_[slot];
    if (!op.posted[0]) return;
    aclshmemx_udma_qp_quiet(op.peer, 0U);
    if (op.posted[1]) aclshmemx_udma_qp_quiet(op.peer, 1U);
    signal_set(op.signal, op.generation, op.peer);
    op.posted[0] = op.posted[1] = false;
  }

 private:
  static constexpr uint32_t kMteBytes = 32768U;
  static constexpr uint32_t kSlotBytes = 2U * ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE;
  struct Pending {
    int32_t peer;
    __gm__ int32_t *signal;
    int32_t generation;
    bool posted[2];
  };
  Pending pending_[Slots]{};
  AscendC::TBuf<AscendC::TPosition::VECOUT> staging_;
  __ubuf__ uint8_t *scratch_ = nullptr;
};

template <DualQpSplit Split = DualQpSplit::ThreeToOne>
__aicore__ inline void put_then_signal(GM_ADDR dst, GM_ADDR src, uint32_t bytes, int32_t peer,
                                       __gm__ int32_t *signal, int32_t generation, bool exclusive = true) {
  AscendC::TPipe pipe;
  PeerPuts<1, Split> puts;
  puts.Init(pipe);
  puts.Post(0, peer, signal, generation, dst, src, bytes, nullptr, nullptr, 0, exclusive);
  puts.Complete(0);
  pipe.Destroy();
}
}  // namespace hyper_multicore::shmem::data_plane
#endif
