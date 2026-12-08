/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_KDA_SHMEM_RMA_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_KDA_SHMEM_RMA_H_

#include <climits>
#include <cstdint>
#include "kernel_operator.h"
#include "shmem.h"

namespace MegaKdaShmem {

using namespace AscendC;  // NOLINT(build/namespaces)

constexpr uint64_t kReadyStride = 16ULL;

__aicore__ inline uint64_t MinEventBytes(uint32_t cpSize) {
  return 2ULL * static_cast<uint64_t>(cpSize + 1U) * kReadyStride * sizeof(int32_t);
}

__aicore__ inline void PutSet(GM_ADDR recvBuf, GM_ADDR sendBuf, GM_ADDR evBuf,
                              int64_t sigIdx, int32_t sigVal,
                              int64_t dstByteOff, int64_t srcByteOff,
                              int64_t numBytes, int64_t dstRank, bool doSignal) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  aclshmem_putmem_nbi(reinterpret_cast<__gm__ uint8_t *>(recvBuf) + dstByteOff,
                      reinterpret_cast<__gm__ uint8_t *>(sendBuf) + srcByteOff,
                      static_cast<size_t>(numBytes), static_cast<int>(dstRank));
  aclshmem_quiet();
  if (doSignal) {
    aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(evBuf) + sigIdx,
                        sigVal, ACLSHMEM_SIGNAL_SET, static_cast<int>(dstRank));
  }
#else
  (void)recvBuf;
  (void)sendBuf;
  (void)evBuf;
  (void)sigIdx;
  (void)sigVal;
  (void)dstByteOff;
  (void)srcByteOff;
  (void)numBytes;
  (void)dstRank;
  (void)doSignal;
#endif
}

__aicore__ inline int32_t GenBarrier(GM_ADDR evAddr, uint64_t eventCounterBytes,
                                     uint32_t cpSize, uint32_t cpRank, bool completion) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (cpSize <= 1U) {
    return 1;
  }
  const uint64_t minBytes = MinEventBytes(cpSize);
  if (eventCounterBytes < minBytes) {
    AscendC::Trap();
  }
  const uint64_t totalEvInts = eventCounterBytes / sizeof(int32_t);
  const uint64_t readyBase = totalEvInts - 2ULL * static_cast<uint64_t>(cpSize + 1U) * kReadyStride;
  __gm__ int32_t *ready = reinterpret_cast<__gm__ int32_t *>(evAddr) + readyBase;
  if (completion) {
    ready += static_cast<uint64_t>(cpSize + 1U) * kReadyStride;
  }

  GlobalTensor<int32_t> readyState;
  readyState.SetGlobalBuffer(ready, static_cast<uint32_t>((cpSize + 1U) * kReadyStride));
  const uint32_t genIdx = static_cast<uint32_t>(cpSize * kReadyStride);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(readyState[genIdx]);
  const int32_t prevGen = readyState.GetValue(genIdx);
  if (prevGen == INT32_MAX) {
    AscendC::Trap();
  }
  const int32_t gen = prevGen + 1;
  readyState.SetValue(genIdx, gen);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(readyState[genIdx]);
  PipeBarrier<PIPE_ALL>();

  uint32_t round = 0U;
  for (uint32_t dist = 1U; dist < cpSize; dist <<= 1, ++round) {
    const int target = static_cast<int>((cpRank + dist) % cpSize);
    __gm__ int32_t *roundReady = ready + static_cast<uint64_t>(round) * kReadyStride;
    aclshmemx_signal_op(roundReady, gen, ACLSHMEM_SIGNAL_SET, target);
    aclshmem_signal_wait_until(roundReady, ACLSHMEM_CMP_GE, gen);
  }
  return gen;
#else
  (void)evAddr;
  (void)eventCounterBytes;
  (void)cpSize;
  (void)cpRank;
  (void)completion;
  return 0;
#endif
}

__aicore__ inline int32_t ReadReadyGen(GM_ADDR evAddr, uint64_t eventCounterBytes, uint32_t cpSize) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (cpSize <= 1U) {
    return 1;
  }
  if (eventCounterBytes < MinEventBytes(cpSize)) {
    AscendC::Trap();
  }
  const uint64_t totalEvInts = eventCounterBytes / sizeof(int32_t);
  const uint64_t readyBase = totalEvInts - 2ULL * static_cast<uint64_t>(cpSize + 1U) * kReadyStride;
  GlobalTensor<int32_t> readyState;
  readyState.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(evAddr) + readyBase,
                             static_cast<uint32_t>((cpSize + 1U) * kReadyStride));
  const uint32_t genIdx = static_cast<uint32_t>(cpSize * kReadyStride);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(readyState[genIdx]);
  return readyState.GetValue(genIdx);
#else
  (void)evAddr;
  (void)eventCounterBytes;
  (void)cpSize;
  return 0;
#endif
}

}  // namespace MegaKdaShmem

#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_KDA_SHMEM_RMA_H_
