// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../bf16_replica_prefetch.h"
#include "data_plane/rma.h"

namespace MulticoreMx {
// Route packing has drained its UB before the weight helpers start. Reuse
// the regular BF16 double buffer for a stripe owned by one producer.
__aicore__ inline void PutReplicaWeightMte(GM_ADDR destination, GM_ADDR source, uint64_t bytes, int32_t peer) {
  namespace prefetch = MulticoreMoE::prefetch;
  auto mapped = hyper_multicore::shmem::data_plane::remote_ptr(destination, peer);
  if (!mapped || bytes % 32) AscendC::Trap();
  AscendC::LocalTensor<int> local(AscendC::TPosition::VECCALC, 0, 2 * prefetch::kChunk);
  prefetch::CopyStripe(local, reinterpret_cast<__gm__ int *>(source),
                       reinterpret_cast<__gm__ int *>(mapped), bytes / sizeof(int), 0, 1);
}
}  // namespace MulticoreMx
