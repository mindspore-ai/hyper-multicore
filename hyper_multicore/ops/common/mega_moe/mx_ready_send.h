// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_MX_READY_SEND_H_
#define HYPER_MULTICORE_MX_READY_SEND_H_
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_ready_rows.h"
#include "common/mega_moe/contracts/mx_slot_order.h"
#include "common/mega_moe/task_options.h"
#include "data_plane/dual_qp_rma.h"

namespace MulticoreMx::ReadyRows {
namespace plane = hyper_multicore::shmem::data_plane;
constexpr uint32_t kMaxRuns = 4 * MX_SORTED_SLOTS;
constexpr uint32_t kBurst = 4;
constexpr uint32_t kRowFlag = 1U << 30;
constexpr uint32_t kDown = 11;
constexpr uint32_t kGroups = 6;

struct ReadCounter {
  __gm__ uint32_t* events;

  __aicore__ inline uint32_t operator()(uint32_t word) const {
    return AscendC::ReadGmByPassDCache(events + word);
  }
};

// The host proves unique queue ownership per remote peer. Fragment positions
// in the live queue define the exact amount of credit owed, including empty PUTs.
struct Sender {
  Run (&runs)[kMaxRuns];
  const __gm__ MxLaunchDescriptor* launch;
  GM_ADDR* args;
  __gm__ uint32_t* events;
  uint32_t length = 0;
  uint32_t next = 0;
  uint32_t remote_credits = 0;
  uint32_t self_credits = 0;
  uint32_t event = 0;
  uint32_t rows_sent = 0;
  uint32_t rank;
  uint32_t peer;
  uint32_t hidden;

  __aicore__ inline Sender(Run (&storage)[kMaxRuns], const __gm__ MxLaunchDescriptor* desc, GM_ADDR* buffers,
                             GM_ADDR counters, uint32_t owner)
      : runs(storage), launch(desc), args(buffers), events(reinterpret_cast<__gm__ uint32_t*>(counters)),
        rank(desc->rank), peer(owner), hidden(desc->hidden) {}

  __aicore__ inline bool ReadInterval(Interval& slice, uint32_t index, uint32_t slot, int32_t words) const {
    const int64_t src = reinterpret_cast<__gm__ int64_t*>(args[14])[index];
    const int64_t dst = reinterpret_cast<__gm__ int64_t*>(args[13])[index];
    const auto groups = reinterpret_cast<__gm__ int64_t*>(args[kGroups]);
    const int64_t first = slot == 0 ? 0 : groups[slot - 1];
    return Decode(slice, src, dst, words, first, groups[slot], hidden, launch->route_receive_bound,
                  launch->buffer_bytes[kDown], launch->buffer_bytes[MX_FORWARD_COMBINE_OUTPUT]);
  }

  __aicore__ inline bool Add(uint32_t slot, uint32_t index, uint32_t fragments, uint32_t waves) {
    const uint32_t target = index / (launch->experts / launch->ep);
    if (target == rank) self_credits += fragments;
    else remote_credits += fragments;
    const int32_t words = reinterpret_cast<__gm__ int32_t*>(args[15])[index];
    if (!words) return true;
    Interval slice;
    if (!ReadInterval(slice, index, slot, words)) return false;
    for (uint32_t wave = 0; wave < waves; ++wave) {
      Run run;
      if (!Intersect(run, slice, slot, target, wave, waves, launch->cube_count, First(launch->route_event))) continue;
      if (length >= kMaxRuns) return false;
      runs[length++] = run;
    }
    return true;
  }

  __aicore__ inline void Advance(Run& run, uint32_t count) {
    rows_sent += count;
    run.source += count;
    run.destination += count;
    if (run.source == run.end) {
      --length;
      if (next < length) run = runs[length];
    } else {
      ++next;
    }
  }

  // Complete a short remote burst or one self-copy before the next Dispatch.
  // No staging or completion state is shared with that task.
  __aicore__ __attribute__((noinline)) bool Progress(uint32_t max_requests, uint32_t group_budget) {
    plane::UdmaByteRequest batch[kBurst];
    uint32_t posted = 0;
    const uint32_t scan = length;
    const uint64_t stride = hidden * sizeof(bfloat16_t);
    const uint32_t limit = plane::kUdmaBatchBytes / stride;
    for (uint32_t i = 0; i < scan && length; ++i) {
      if (next >= length) next = 0;
      Run& run = runs[next];
      const uint32_t ready = Prefix(run, ReadCounter{events}, group_budget, hidden / MX_WAVE_TILE);
      if (!ready) {
        ++next;
        continue;
      }
      const uint32_t count = ready > limit ? limit : ready;
      auto src = args[kDown] + run.source * stride;
      auto dst = args[MX_FORWARD_COMBINE_OUTPUT] + run.destination * stride;
      if (run.peer == rank) {
        if (posted) break;
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        plane::put_complete<bfloat16_t>(dst, src, count * hidden, rank, plane::TransferEngine::Udma);
        Advance(run, count);
        return true;
      }
      batch[posted++] = {dst, src, count * stride, static_cast<int32_t>(peer)};
      Advance(run, count);
      if (posted == max_requests) break;
    }
    if (posted) {
      AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
      plane::put_peer_batch_complete(batch, posted);
    }
    return posted != 0;
  }

  __aicore__ inline void Complete() const {
    auto counter = reinterpret_cast<__gm__ int32_t*>(events + event);
    if (remote_credits) plane::signal(counter, remote_credits, plane::SignalOp::Add, peer);
    if (self_credits) plane::signal(counter, self_credits, plane::SignalOp::Add, rank);
  }
};
}  // namespace MulticoreMx::ReadyRows
#endif  // HYPER_MULTICORE_MX_READY_SEND_H_
