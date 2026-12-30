// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <kernel_operator.h>
#include "acl/acl.h"
#include "./launch.h"

namespace {
using AscendC::DataCopy;
using AscendC::Duplicate;
using AscendC::GetBlockIdx;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::SetFlag;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TPosition;
using AscendC::Trap;
using AscendC::WaitFlag;
using ReplicaRole::kBandHeader;
using ReplicaRole::kHeader;
using ReplicaRole::kMaxHome;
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
  role[7] = rank;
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

__aicore__ inline void ClearPartial(__gm__ uint64_t *header, int slot, LocalTensor<uint64_t> local) {
  if (!header[12]) return;  // Ascend950 clears the public FP32 gradient directly.
  const int64_t words = header[3] * header[4];
  GlobalTensor<float> target;
  target.SetGlobalBuffer((__gm__ float *)header[12] + slot * words);
  auto zero = local.ReinterpretCast<float>();
  Duplicate(zero, 0.0f, kTile);
  Sync<HardEvent::V_MTE3>();
  for (int64_t i = 0; i < words; i += kTile) {
    const int n = kTile < words - i ? kTile : words - i;
    DataCopy(target[i], zero, n);
  }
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
  MakeReplicaRole<<<1, nullptr, stream>>>(
      static_cast<int *>(ids), static_cast<int64_t *>(groups), static_cast<uint8_t *>(role),
      words, rank, peers, home, slots, bf16);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int hmc_bf16_bands(void *stream, void *role, void *headers, void *table,
                              int words, int home, int protocol) {
  const int blocks = protocol == ReplicaRole::kFp32ToBf16 ? 1 + 2 * home : 1;
  ReplicaBands<<<blocks, nullptr, stream>>>(
      static_cast<int *>(role), static_cast<uint64_t *>(headers), static_cast<uint8_t *>(table),
      words, home, protocol);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
