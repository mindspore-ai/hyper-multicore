// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#if defined(__CCE__)
#define HP_SHMEM_STRIPE_INLINE __forceinline__[host, aicore]
#else
#define HP_SHMEM_STRIPE_INLINE inline
#endif
namespace hyper_multicore::shmem::data_plane {
inline constexpr uint32_t kUdmaBatchBytes = 1U << 28;

/** First stripe of one at-most256MiB batch; exact tail is owned by QP1. */
HP_SHMEM_STRIPE_INLINE uint32_t dual_qp_first_bytes(uint32_t bytes) {
  const uint64_t aligned = ((static_cast<uint64_t>(bytes) * 3 + 2047) / 2048) * 512;
  return aligned < bytes ? static_cast<uint32_t>(aligned) : bytes;
}
}  // namespace hyper_multicore::shmem::data_plane
#undef HP_SHMEM_STRIPE_INLINE
