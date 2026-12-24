// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "replica_weight_ready.h"

#if !defined(__DAV_C220_CUBE__) && !defined(__DAV_CUBE__)
namespace MulticoreMoE::prefetch {
using AscendC::DataCopy;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::PipeBarrier;
using AscendC::SetFlag;
using AscendC::WaitFlag;
constexpr int kLine = kReplicaFlagLineBytes / sizeof(int);
constexpr int kChunk = 8192;
constexpr int kHeader = 8;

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

__aicore__ inline void CopyStripe(LocalTensor<int> local, __gm__ int *src, __gm__ int *dest,
                                   int64_t size, int lane, int lanes) {
  GlobalTensor<int> from, to;
  from.SetGlobalBuffer(src);
  to.SetGlobalBuffer(dest);
  // Keep the matrix, slot and stripe offsets wide. Only a single DMA
  // chunk is bounded by the size of the local buffer.
  const int64_t lines = size / 8;
  const int64_t begin = lines * lane / lanes * 8;
  const int64_t end = lines * (lane + 1) / lanes * 8;
  for (int64_t i = begin, index = 0; i < end; i += kChunk, ++index) {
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

#if HMC_BF16_REPLICA_ENABLED
// One edge per helper team. A lane handling multiple edges is its own
// team. Separate local lines for W13 and W2 let a nonleader proceed before
// the leader has observed its first completion.
struct Publication {
  const __gm__ ReplicaLaunch *launch;
  __gm__ int *role;
  __gm__ uint64_t *bases;
  int lane, helpers, rank, home, epoch;

  __aicore__ inline void Credits(LocalTensor<int> local) const {
    auto owners = role + kHeader + 4 * role[0] + home;
    for (int slot = lane; slot < role[3]; slot += helpers) {
      const int owner = owners[slot];
      if (owner < 0) continue;
      auto credit = reinterpret_cast<__gm__ int *>(bases[3 * owner]);
      Signal(local, credit + (rank * home + slot) * kLine, epoch);
    }
  }

  __aicore__ inline void FinishStripe(LocalTensor<int> local, int index, int count, int projection,
                                     int peer, int slot) const {
    if (count > 1) {
      const uint64_t base = launch->done + projection * helpers * kReplicaFlagLineBytes;
      if (lane != index) {
        MulticoreRuntime::PublishReplicaEpoch(
            reinterpret_cast<GM_ADDR>(base + lane * kReplicaFlagLineBytes), epoch);
        return;
      }
      for (int other = index + role[0]; other < helpers; other += role[0]) {
        WaitReplicaEpoch(base + other * kReplicaFlagLineBytes, epoch);
      }
    }
    auto flags = reinterpret_cast<__gm__ int *>(bases[3 * peer]);
    Signal(local, flags + ((3 * role[5] + projection) * home + slot) * kLine, epoch);
  }

  __aicore__ inline void Send(LocalTensor<int> local, int projection, bool first) const {
    const int edges = role[0];
    const int64_t words = projection ? launch->area / 2 : launch->area;
    for (int i = lane % edges; i < edges; i += helpers) {
      auto edge = role + kHeader + 4 * i;
      const int peer = edge[0], slot = edge[1], owner = edge[2];
      const int count = (helpers - 1 - (i % helpers)) / edges + 1;
      if (first) {
        WaitReplicaEpoch(bases[3 * rank] + (peer * home + slot) * kReplicaFlagLineBytes, epoch);
      }
      auto src = reinterpret_cast<__gm__ int *>(launch->local[projection]) + owner * words;
      auto dst = reinterpret_cast<__gm__ int *>(bases[3 * peer + 1 + projection]) + slot * words;
      CopyStripe(local, src, dst, words, lane / edges, count);
      FinishStripe(local, i, count, projection, peer, slot);
    }
  }
};

// All credits precede waits. Even on a dual-role MoonEP rank, no helper
// waits for a guest weight until it has completed its own publications.
__aicore__ inline void Run(const __gm__ ReplicaLaunch *launch, int worker, int helpers, bool backward,
                           MulticoreRuntime::CycleTraceRecorder *trace) {
  if (!launch || !launch->role || (worker & 1)) return;
  auto role = reinterpret_cast<__gm__ int *>(launch->role);
  if (!role[0] && !role[1]) return;
  const int lane = worker / 2;
  Publication work{launch, role, reinterpret_cast<__gm__ uint64_t *>(launch->bases), lane, helpers,
                   role[7], role[2], static_cast<int>(launch->epoch)};
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, 2 * kChunk * sizeof(int));
  auto local = storage.Get<int>();
  work.Credits(local);
  if (role[0]) {
    for (int i = 0; i < 2; ++i) {
      const int m = ReplicaProjection(backward, i);
      const auto start = ReplicaTraceCycle(trace);
      work.Send(local, m, i == 0);
      RecordReplicaStage(trace, ReplicaTraceStage::WEIGHT_PUT, m, start, ReplicaTraceCycle(trace), lane);
    }
  }
  // The same leader publishes both projections. Drain writes even when
  // a zero-row guest has no GMM consumer on this rank.
  const uint64_t last = launch->ready[ReplicaProjection(backward, 1)];
  auto owners = role + kHeader + 4 * role[0] + role[2];
  for (int slot = lane; slot < role[3]; slot += helpers) {
    if (owners[slot] >= 0) WaitReplicaEpoch(last + slot * kReplicaFlagLineBytes, launch->epoch);
  }
}
#endif
}  // namespace MulticoreMoE::prefetch
#endif
