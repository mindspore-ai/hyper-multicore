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
#include "data_plane/rma.h"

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
  namespace transport = hyper_multicore::shmem::data_plane;
  auto dst = reinterpret_cast<__gm__ uint8_t *>(recvBuf) + dstByteOff;
  auto src = reinterpret_cast<__gm__ uint8_t *>(sendBuf) + srcByteOff;
  if (numBytes < 0 || static_cast<uint64_t>(numBytes) > UINT32_MAX) AscendC::Trap();
  if (doSignal) {
    transport::put_signal(dst, src, numBytes, reinterpret_cast<__gm__ int32_t *>(evBuf) + sigIdx,
                          sigVal, transport::SignalOp::Set, dstRank);
  } else {
    transport::put(dst, src, numBytes, dstRank);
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
    hyper_multicore::shmem::data_plane::signal_set(roundReady, gen, target);
    hyper_multicore::shmem::data_plane::signal_wait(roundReady, hyper_multicore::shmem::data_plane::CompareOp::GreaterEqual, gen);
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

__aicore__ inline int32_t AdvanceOrInitBarrier(GM_ADDR evAddr, uint64_t eventCounterBytes,
                                               uint32_t cpSize, uint32_t cpRank) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (cpSize <= 1U) {
    return 1;
  }
  const uint64_t minBytes = MinEventBytes(cpSize);
  if (eventCounterBytes < minBytes) {
    AscendC::Trap();
  }
  const uint64_t totalEvInts = eventCounterBytes / sizeof(int32_t);
  const uint64_t slotInts = static_cast<uint64_t>(cpSize + 1U) * kReadyStride;
  const uint64_t readyBase = totalEvInts - 2ULL * slotInts;
  __gm__ int32_t *entryReady = reinterpret_cast<__gm__ int32_t *>(evAddr) + readyBase;
  __gm__ int32_t *compReady = entryReady + slotInts;

  GlobalTensor<int32_t> entryState, compState;
  entryState.SetGlobalBuffer(entryReady, static_cast<uint32_t>(slotInts));
  compState.SetGlobalBuffer(compReady, static_cast<uint32_t>(slotInts));
  const uint32_t genIdx = static_cast<uint32_t>(cpSize * kReadyStride);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(entryState[genIdx]);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(compState[genIdx]);
  const int32_t prevGen = entryState.GetValue(genIdx);
  const int32_t compGen = compState.GetValue(genIdx);
  if (prevGen > 0 && compGen == prevGen) {
    if (prevGen == INT32_MAX) {
      AscendC::Trap();
    }
    const int32_t gen = prevGen + 1;
    entryState.SetValue(genIdx, gen);
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(entryState[genIdx]);
    PipeBarrier<PIPE_ALL>();
    return gen;
  }
  return GenBarrier(evAddr, eventCounterBytes, cpSize, cpRank, false);
#else
  (void)evAddr;
  (void)eventCounterBytes;
  (void)cpSize;
  (void)cpRank;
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
