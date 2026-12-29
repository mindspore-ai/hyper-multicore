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

#ifndef HYPER_MEGA_KDA_ZERO_TRANSITION_H
#define HYPER_MEGA_KDA_ZERO_TRANSITION_H

#include "kernel_operator.h"
#include "data_plane/sync.h"

namespace MegaKdaZeroTransition {

using namespace AscendC;  // NOLINT(build/namespaces)

__aicore__ inline uint64_t RequiredLines(uint32_t cp, uint32_t lanes, uint32_t stripes) {
  return 1ULL + cp * stripes + lanes + 1U + cp + 2U * (cp + 1U);
}

__aicore__ inline uint64_t DecisionLine(uint64_t bytes, uint32_t cp, uint32_t lanes) {
  return bytes / 64U - 2U * (cp + 1U) - cp - lanes - 1U;
}

__aicore__ inline uint32_t ReadLine(GM_ADDR events, uint64_t line) {
  GlobalTensor<uint32_t> word;
  word.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(events) + 16U * line, 8);
  DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(word);
  return word.GetValue(0);
}

// Test IEEE magnitude bits, including subnormals and NaN payloads, without
// floating-point arithmetic. The bound on B also ensures its BF16 cast is finite.
__aicore__ inline uint32_t MaxMagnitude(LocalTensor<uint32_t> words, GlobalTensor<uint32_t> source,
                                        uint32_t elements) {
  DataCopy(words, source, elements);
  PipeBarrier<PIPE_ALL>();
  ShiftLeft(words, words, static_cast<uint32_t>(1), elements);
  PipeBarrier<PIPE_V>();
  ShiftRight(words, words, static_cast<uint32_t>(1), elements);
  PipeBarrier<PIPE_V>();
  auto positive = words.ReinterpretCast<int32_t>();
  for (uint32_t half = elements / 2; half >= 8; half /= 2) {
    Max(positive, positive, positive[half], half);
    PipeBarrier<PIPE_V>();
  }
  PipeBarrier<PIPE_ALL>();
  uint32_t largest = 0;
  for (uint32_t i = 0; i < 8; ++i) {
    const uint32_t value = words.GetValue(i);
    if (value > largest) {
      largest = value;
    }
  }
  return largest;
}

__aicore__ inline void StoreLine(GM_ADDR events, uint64_t line, LocalTensor<uint32_t> words, uint32_t value) {
  GlobalTensor<uint32_t> dest;
  dest.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(events) + 16U * line, 8);
  Duplicate(words, value, 8);
  PipeBarrier<PIPE_ALL>();
  DataCopy(dest, words, 8);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline bool CheckLocalSummarySafe(GM_ADDR send, LocalTensor<uint32_t> words,
                                             uint32_t wid, uint32_t lanes, uint32_t heads, uint32_t d,
                                             uint32_t perGroup, uint64_t groupHalfBytes,
                                             bool hasB, bool hasM, bool genValid) {
  constexpr uint32_t tile = 4096U;
  bool safe = genValid;
  const uint32_t tilesPerHead = d * d / tile;
  for (uint32_t job = wid; hasB && safe && job < heads * tilesPerHead; job += lanes) {
    const uint32_t h = job / tilesPerHead;
    const uint64_t off = (h / perGroup) * (2ULL * groupHalfBytes) +
                         ((h % perGroup) * d * d + (job % tilesPerHead) * tile) * 4ULL;
    GlobalTensor<uint32_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(send + off), tile);
    safe = MaxMagnitude(words, source, tile) <= 0x7f000000U;
    if (safe && hasM) {
      source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(send + off + groupHalfBytes), tile);
      safe = MaxMagnitude(words, source, tile) == 0U;
    }
  }
  return safe;
}

__aicore__ inline void ExchangeZeroDecision(GM_ADDR events, uint64_t decision, uint64_t signals,
                                            LocalTensor<uint32_t> words, uint32_t wid, uint32_t lanes,
                                            uint32_t rank, uint32_t cp, int32_t gen) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  for (uint32_t peer = wid; peer < cp; peer += lanes) {
    bool complete = true;
    for (uint32_t i = 0; i < lanes; ++i) {
      complete = complete && ReadLine(events, decision + 1U + i) != 0U;
    }
    hyper_multicore::shmem::data_plane::signal_set(reinterpret_cast<__gm__ int32_t *>(events) + 16U * (signals + rank),
                        2 * gen + static_cast<int32_t>(complete), peer);
  }
  if (wid == 0U) {
    bool complete = true;
    for (uint32_t src = 0; src < cp; ++src) {
      hyper_multicore::shmem::data_plane::signal_wait(reinterpret_cast<__gm__ int32_t *>(events) + 16U * (signals + src),
                                 hyper_multicore::shmem::data_plane::CompareOp::GreaterEqual, 2 * gen);
      if (ReadLine(events, signals + src) != static_cast<uint32_t>(2 * gen + 1)) {
        complete = false;
      }
    }
    StoreLine(events, decision, words, complete ? 1U : 0U);
  }
#else
  (void)events;
  (void)decision;
  (void)signals;
  (void)words;
  (void)wid;
  (void)lanes;
  (void)rank;
  (void)cp;
  (void)gen;
#endif
}

// All ranks exchange a predicate on their current, complete FP32 summaries.
// A failed predicate leaves the ordinary data movement and reduction intact.
__aicore__ inline bool DecideAiv(GM_ADDR events, GM_ADDR send, uint64_t eventBytes,
                                 uint32_t wid, uint32_t lanes, uint32_t rank, uint32_t cp, int32_t gen,
                                 uint32_t heads, uint32_t d, uint32_t perGroup, uint64_t groupHalfBytes,
                                 bool hasB, bool hasM) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  const uint64_t decision = DecisionLine(eventBytes, cp, lanes);
  const uint64_t signals = decision + 1U + lanes;
  constexpr uint32_t tile = 4096U;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, tile * 4U);
  auto words = buffer.Get<uint32_t>();
  const bool genValid = gen > 0 && gen < 0x40000000;
  const bool safe = CheckLocalSummarySafe(send, words, wid, lanes, heads, d,
                                          perGroup, groupHalfBytes, hasB, hasM, genValid);
  StoreLine(events, decision + 1U + wid, words, safe ? 1U : 0U);
  SyncAll();
  if (genValid) {
    ExchangeZeroDecision(events, decision, signals, words, wid, lanes, rank, cp, gen);
  } else if (wid == 0U) {
    StoreLine(events, decision, words, 0U);
  }
  SyncAll();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(7);
  const bool complete = ReadLine(events, decision) != 0U;
  pipe.Destroy();
  return complete;
#else
  return false;
#endif
}

__aicore__ inline bool DecideAic(GM_ADDR events, uint64_t bytes, uint32_t cp, uint32_t lanes) {
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(7);
  // Order the scalar decision read after the MTE2 wait.
  PipeBarrier<PIPE_ALL>();
  return ReadLine(events, DecisionLine(bytes, cp, lanes)) != 0U;
}

}  // namespace MegaKdaZeroTransition

#endif  // HYPER_MEGA_KDA_ZERO_TRANSITION_H
