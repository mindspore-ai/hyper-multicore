// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <kernel_operator.h>
#include "acl/acl.h"
#include "./launch.h"

namespace {
using AscendC::CacheLine;
using AscendC::DataCacheCleanAndInvalid;
using AscendC::DataCopy;
using AscendC::DcciDst;
using AscendC::Duplicate;
using AscendC::GetBlockIdx;
using AscendC::GetBlockNum;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::PipeBarrier;
using AscendC::SetFlag;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TPosition;
using AscendC::Trap;
using AscendC::WaitFlag;
using ReplicaRole::kBandHeader;
using ReplicaRole::kHeader;
using ReplicaRole::kMaxHome;
constexpr int kLine = 16;  // one 64-byte signal in int32 words
constexpr int kChunk = 8192;
constexpr int kTile = 2048;

template <HardEvent Event>
__aicore__ inline void Sync() {
  SetFlag<Event>(EVENT_ID0);
  WaitFlag<Event>(EVENT_ID0);
}

// Count each owner's edges, then reuse the counts as stable write cursors.
__aicore__ inline void MakeOutgoingEdges(__gm__ int *guests, __ubuf__ int *role, int *last, int rank,
                                         int peers, int home, int slots, bool bf16) {
  int cursor[kMaxHome] = {};
  for (int peer = 0; peer < peers; ++peer) {
    for (int s = 0; s < slots; ++s) {
      const int e = guests[peer * slots + s];
      if (e >= 0 && e / home == rank) ++cursor[e % home];
    }
  }
  int n = 0;
  for (int i = 0; i < home; ++i) {
    const int count = cursor[i];
    cursor[i] = n;
    n += count;
    last[i] = -1;
  }
  role[0] = n;
  role[2] = home;
  role[3] = slots;
  role[5] = peers;
  auto edges = role + kHeader;
  int next = 0;
  for (int peer = 0; peer < peers; ++peer) {
    for (int s = 0; s < slots; ++s) {
      const int e = guests[peer * slots + s];
      if (e < 0 || e / home != rank) continue;
      const int owner = e % home;
      // Stable group by owner for BF16. FP32 retains peer/slot order.
      const int idx = bf16 ? cursor[owner]++ : next++;
      edges[4 * idx] = peer;
      edges[4 * idx + 1] = s;
      edges[4 * idx + 2] = owner;
      last[owner] = idx;
    }
  }
}

// Mirror the band ABI directly from the shared planner. No token IDs or
// count matrix are needed. The last bit marks the final partial per owner.
__global__ __aicore__ void MakeReplicaRole(__gm__ int *guests, __gm__ int64_t *groups, GM_ADDR result,
                                           int words, int rank, int peers, int home, int slots, bool bf16) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, words * sizeof(int));
  auto local = storage.Get<int>();
  auto role = (__ubuf__ int *)local.GetPhyAddr();
  for (int i = 0; i < words; ++i) role[i] = 0;
  int last[kMaxHome];
  MakeOutgoingEdges(guests, role, last, rank, peers, home, slots, bf16);
  const int n = role[0];
  auto edges = role + kHeader;
  // The home-to-scratch map and the incoming guest list are independent.
  // MoonEP can assign both roles on one rank.
  auto map = edges + 4 * n;
  int touched = 0;
  for (int i = 0; i < home; ++i) {
    if (last[i] < 0) continue;
    edges[4 * last[i] + 3] = 1;
    const bool empty = groups[i] == (i ? groups[i - 1] : 0);
    if (empty) role[touched < 32 ? 4 : 6] |= 1u << (touched % 32);
    map[i] = ++touched;
  }
  for (int s = 0; s < slots; ++s) {
    const int e = guests[rank * slots + s];
    map[home + s] = e < 0 ? -1 : e / home;
    if (e >= 0) {
      if (e >= peers * home || e / home == rank) Trap();
      ++role[1];
    }
  }
  GlobalTensor<int> out;
  out.SetGlobalBuffer((__gm__ int *)result);
  Sync<HardEvent::S_MTE3>();
  DataCopy(out, local, words);
}

__aicore__ inline void WaitFor(__gm__ int *line, int epoch) {
  GlobalTensor<int> flag;
  flag.SetGlobalBuffer(line);
  auto value = (__gm__ volatile int *)line;
  do {
    DataCacheCleanAndInvalid<int, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flag);
  } while (*value < epoch);
}

__aicore__ inline void Signal(LocalTensor<int> local, __gm__ int *dest, int epoch) {
  for (int i = 0; i < kLine; ++i) local.SetValue(i, i == 0 ? epoch : 0);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  GlobalTensor<int> out;
  out.SetGlobalBuffer(dest);
  DataCopy(out, local, kLine);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__global__ __aicore__ void CreditReplicaBank(__gm__ int *role, __gm__ uint64_t *bases, int rank, int epoch) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int home = role[2];
  if (GetBlockIdx() >= role[3]) return;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, kLine * sizeof(int));
  for (int slot = GetBlockIdx(); slot < role[3]; slot += GetBlockNum()) {
    const int owner = role[kHeader + 4 * role[0] + home + slot];
    if (owner < 0) continue;
    auto credit = (__gm__ int *)bases[3 * owner];
    Signal(storage.Get<int>(), credit + (rank * home + slot) * kLine, epoch);
  }
}

__aicore__ inline void CopyStripe(LocalTensor<int> local, __gm__ int *src, __gm__ int *dest,
                                   int size, int lane, int lanes) {
  GlobalTensor<int> from, to;
  from.SetGlobalBuffer(src);
  to.SetGlobalBuffer(dest);
  // The bridge bounds one matrix to signed int. The product with up
  // to 64 AIVs can still overflow before division by the stripe count.
  const int64_t lines = size / 8;
  const int begin = static_cast<int>(lines * lane / lanes) * 8;
  const int end = static_cast<int>(lines * (lane + 1) / lanes) * 8;
  for (int i = begin, index = 0; i < end; i += kChunk, ++index) {
    const int n = end - i < kChunk ? end - i : kChunk;
    const int buf = index & 1;
    if (index >= 2) WaitFlag<HardEvent::MTE3_MTE2>(buf);
    DataCopy(local[buf * kChunk], from[i], n);
    SetFlag<HardEvent::MTE2_MTE3>(buf);
    WaitFlag<HardEvent::MTE2_MTE3>(buf);
    DataCopy(to[i], local[buf * kChunk], n);
    if (i + 2 * kChunk < end) SetFlag<HardEvent::MTE3_MTE2>(buf);
  }
  PipeBarrier<PIPE_ALL>();
}

// All guest credits precede the first wait. A dual-role rank must send
// before waiting for incoming publications. Its guest GMM checks the
// per-slot ready epoch, just as it does for the host-planned path.
__global__ __aicore__ void PublishReplicaStripes(__gm__ int *role, __gm__ uint64_t *bases,
                                                 __gm__ int *first, __gm__ int *second,
                                                 int rank, int epoch, int area) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int b = GetBlockIdx(), blocks = GetBlockNum(), n = role[0], home = role[2];
  auto flags = (__gm__ int *)bases[3 * rank];
  if (n == 0) {
    for (int slot = b; slot < role[3]; slot += blocks) {
      if (role[kHeader + home + slot] >= 0) WaitFor(flags + (3 * role[5] * home + slot) * kLine, epoch);
    }
    return;
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, 2 * kChunk * sizeof(int));
  // Physical slot keys are independent of the number of active transfers.
  for (int i = b % n; i < n; i += blocks) {
    auto edge = role + kHeader + 4 * i;
    const int peer = edge[0], slot = edge[1], owner = edge[2];
    const int lanes = (blocks - 1 - (i % blocks)) / n + 1;
    WaitFor(flags + (peer * home + slot) * kLine, epoch);
    for (int m = 0; m < 2; ++m) {
      const int words = m ? area / 2 : area;
      auto src = (m ? second : first) + owner * words;
      auto dest = (__gm__ int *)bases[3 * peer + 1 + m] + slot * words;
      CopyStripe(storage.Get<int>(), src, dest, words, b / n, lanes);
    }
  }
}

__global__ __aicore__ void CommitReplicaWeights(__gm__ int *role, __gm__ uint64_t *bases, int epoch) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int b = GetBlockIdx(), home = role[2];
  if (b >= role[0]) return;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, kLine * sizeof(int));
  for (int i = b; i < role[0]; i += GetBlockNum()) {
    auto edge = role + kHeader + 4 * i;
    auto ready = (__gm__ int *)bases[3 * edge[0]] + (3 * role[5] * home + edge[1]) * kLine;
    // W13 readiness closes the lease handoff after both projection copies.
    Signal(storage.Get<int>(), ready + home * kLine, epoch);
    Signal(storage.Get<int>(), ready, epoch);
  }
}
__aicore__ inline void ClearPartial(__gm__ uint64_t *header, int slot, LocalTensor<uint64_t> local) {
  if (!header[12]) return;  // Ascend950 clears the public FP32 gradient directly.
  const int words = header[3] * header[4];
  GlobalTensor<float> target;
  target.SetGlobalBuffer((__gm__ float *)header[12] + slot * words);
  auto zero = local.ReinterpretCast<float>();
  Duplicate(zero, 0.0f, kTile);
  Sync<HardEvent::V_MTE3>();
  for (int i = 0; i < words; i += kTile) DataCopy(target[i], zero, kTile < words - i ? kTile : words - i);
}

// Fill the dynamic suffix once for W2 and W13. Independent blocks clear
// the few FP32 reduction inputs without a local matrix product.
__global__ __aicore__ void ReplicaBands(__gm__ int *role, __gm__ uint64_t *headers, GM_ADDR table,
                                         int words, int home, int protocol) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int b = GetBlockIdx();
  // The FP32 owner scratch and a live guest return cannot share the same inbox.
  if (role[0] && role[1] && (headers[12] || headers[kBandHeader + 12])) Trap();
  const int record_words = kBandHeader + words - kHeader;
  const int length64 = 4 + 2 * record_words;
  const int slot = b ? (b - 1) % home : 0;
  if (b && !(role[slot < 32 ? 4 : 6] & (1u << (slot % 32)))) return;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, b ? kTile * sizeof(float) : length64 * sizeof(uint64_t));
  auto local = storage.Get<uint64_t>();
  if (b) {
    ClearPartial(headers + ((b - 1) / home) * kBandHeader, slot, local);
    return;
  }
  auto out = (__ubuf__ uint64_t *)local.GetPhyAddr();
  for (int i = 0; i < length64; ++i) out[i] = 0;
  out[0] = protocol;
  out[1] = 3;
  out[2] = 3 + record_words;
  const int n = role[0], length = 4 * n + role[2] + role[3];
  for (int m = 0; m < 2; ++m) {
    auto record = out + out[m + 1];
    for (int i = 0; i < kBandHeader; ++i) record[i] = headers[m * kBandHeader + i];
    record[11] = n;
    for (int i = 0; i < length; ++i) record[kBandHeader + i] = static_cast<uint64_t>(role[kHeader + i]);
  }
  GlobalTensor<uint64_t> dest;
  dest.SetGlobalBuffer((__gm__ uint64_t *)table);
  Sync<HardEvent::S_MTE3>();
  DataCopy(dest, local, length64);
}

}  // namespace

extern "C" int hmc_bf16_roles(void *stream, void *ids, void *groups, void *role, int words,
                              int rank, int peers, int home, int slots, bool bf16) {
  MakeReplicaRole<<<1, nullptr, stream>>>((int *)ids, (int64_t *)groups, (uint8_t *)role, words,
                                          rank, peers, home, slots, bf16);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int hmc_bf16_bands(void *stream, void *role, void *headers, void *table,
                              int words, int home, int protocol) {
  const int blocks = protocol == ReplicaRole::kFp32ToBf16 ? 1 + 2 * home : 1;
  ReplicaBands<<<blocks, nullptr, stream>>>(
      (int *)role, (uint64_t *)headers, (uint8_t *)table, words, home, protocol);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int hmc_bf16_publish(void *stream, void *role, void *peers, void *first, void *second,
                                  int rank, int epoch, int area, int lanes) {
  auto layout = static_cast<int *>(role);
  auto bases = static_cast<uint64_t *>(peers);
  CreditReplicaBank<<<32, nullptr, stream>>>(layout, bases, rank, epoch);
  auto status = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  if (status != ACL_SUCCESS) return status;
  PublishReplicaStripes<<<lanes, nullptr, stream>>>(layout, bases, (int *)first, (int *)second, rank, epoch, area);
  status = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  if (status != ACL_SUCCESS) return status;
  CommitReplicaWeights<<<16, nullptr, stream>>>(layout, bases, epoch);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
