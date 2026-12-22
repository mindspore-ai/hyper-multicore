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
enum class DualQpSplit { ThreeToOne, Equal };

/** Round QP0's share up to 512 bytes. QP1 owns the exact remainder. */
HP_SHMEM_STRIPE_INLINE uint32_t dual_qp_first_bytes(uint32_t bytes, DualQpSplit split = DualQpSplit::ThreeToOne) {
  const uint32_t quarters = split == DualQpSplit::Equal ? 2U : 3U;
  const uint64_t aligned = ((static_cast<uint64_t>(bytes) * quarters + 2047) / 2048) * 512;
  return aligned < bytes ? static_cast<uint32_t>(aligned) : bytes;
}
}  // namespace hyper_multicore::shmem::data_plane
#undef HP_SHMEM_STRIPE_INLINE
