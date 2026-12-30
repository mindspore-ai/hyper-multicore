// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "fused_route.h"

namespace MulticoreMx::route {
// An empty plan keeps the original expert order. Fill only the physical
// count table, without materializing per-expert cuts or source start arrays.
#if HMC_INDEXED_SCALED
__simt_vf__ __launch_bounds__(256) inline void PadReplicaCounts(
    Global source, Global dest, int ep, int pitch, int columns, int home, int lane, int lanes) {
  const int width = columns / ep;
  for (int row = lane; row < ep; row += lanes) {
    const int base = row * pitch;
    for (int i = threadIdx.x; i < kHeader + columns; i += kThreads) {
      const int e = i - kHeader;
      int n = 0;
      if (i < kHeader) {
        n = source[base + i];
      } else if (e % width < home) {
        n = source[base + kHeader + e / width * home + e % width];
      }
      dest[base + i] = n;
    }
  }
}

#else
__aicore__ inline void PadReplicaCounts(GM_ADDR source, GM_ADDR dest, int ep, int pitch, int columns,
                                        int home, int lane, int lanes) {
  const int width = columns / ep;
  AscendC::LocalTensor<int32_t> data(AscendC::TPosition::VECCALC, 0, kScratchWords);
  for (int row = lane; row < ep; row += lanes) {
    const int offset = row * pitch * sizeof(int32_t);
    metadata::Load(data, source + offset, kHeader + ep * home);
    for (int e = columns - 1; e >= 0; --e) {
      const int n = e % width < home ? data.GetValue(kHeader + e / width * home + e % width) : 0;
      data.SetValue(kHeader + e, n);
    }
    metadata::Store(dest + offset, data, columns + kHeader);
  }
}
#endif

// The normal indexed Push prologue publishes a logical histogram. Keep its
// records unchanged and map each physical transfer back to a logical span.
struct IndexedReplicaRoute {
  int ep, home, logical, columns, slots, pitch, rank, hidden;
  int bound, topk, cap, percent, limit;
  bool active, moon;
  int fixed_tail;
  using Address = GM_ADDR;
  Address nodes, edges, input, expanded, ids, keep, totals, wire, starts;

  __aicore__ static inline int Line(int words) { return (words + 15) / 16 * 16; }

  __aicore__ inline int FrozenExperts(bool joint) const {
    if (joint && (home % 2 || moon)) AscendC::Trap();
    return joint ? home / 2 : 0;
  }

  __aicore__ inline IndexedReplicaRoute(const __gm__ MxLaunchDescriptor *launch, GM_ADDR *args,
                                       const CountExchange &exchange)
      : ep(exchange.ep), home(launch->replica_operands), logical(exchange.experts), columns(launch->experts),
        slots(columns / ep - home), pitch(exchange.pitch), rank(exchange.rank), hidden(launch->hidden),
        bound(launch->route_bound), topk(launch->unpermute_top_k), cap(launch->route_receive_bound),
        nodes(args[34]), edges(args[35]), input(reinterpret_cast<GM_ADDR>(exchange.table)), expanded(args[36]) {
    if (ep < 2 || ep > 4095 || !home || slots < 1 || slots > home || topk > logical ||
        bound <= 0 || bound > INT32_MAX / topk / ep || bound > INT32_MAX / hidden ||
        launch->buffer_bytes[35] != ep * ep * sizeof(int32_t)) AscendC::Trap();
    ReadPolicy(launch->buffer_bytes[34]);
    fixed_tail = FrozenExperts(launch->joint_stride != 0);
    const int prefix = 3 * Line(ep * slots) + 2 * Line(ep) + Line(logical);
    const int64_t words = prefix + static_cast<int64_t>(ep) * (pitch + Line(columns));
    if (launch->buffer_bytes[36] != words * sizeof(int32_t)) AscendC::Trap();
    ids = expanded + 3 * Line(ep * slots) * sizeof(int32_t);
    keep = ids + Line(ep) * sizeof(int32_t);
    totals = keep + Line(ep) * sizeof(int32_t);
    wire = totals + Line(logical) * sizeof(int32_t);
    starts = wire + ep * pitch * sizeof(int32_t);
    CheckScratch();
  }

  __aicore__ inline void ReadPolicy(uint64_t bytes) {
    // Keep the original [nodes, percent] ABI. Only MoonEP appends a policy tag.
    moon = bytes == (ep + 2) * sizeof(int32_t);
    if (!moon && bytes != (ep + 1) * sizeof(int32_t)) AscendC::Trap();
    const auto config = reinterpret_cast<Global>(nodes);
    percent = config[ep];
    if (percent < 100 || (moon && (config[ep + 1] != metadata::kMoonEP ||
                                  slots != home || topk > 512 || percent != 200))) AscendC::Trap();
  }

  __aicore__ inline void CheckScratch() const {
    using metadata::Aligned;
    const int64_t shared = Aligned(logical) + Aligned(ep * ep) + 6 * Aligned(ep);
    const int64_t decision = shared + Aligned(logical + 3) + Aligned(3 * ep) + (moon ? 4 : 3) * Aligned(ep * slots);
    const int64_t rendering = Aligned(logical + 3) + Aligned(logical) + 2 * Aligned(ep) +
        2 * Aligned(columns + 3) + Aligned(5 * logical) + 8 * ep + Aligned(columns);
    if (decision > kScratchWords || rendering > kScratchWords || (ep + 1) * 16 > kScratchWords) AscendC::Trap();
  }

  __aicore__ inline void Reduce(int lane, int lanes) const {
    for (int stripe = lane; stripe * 16 < logical; stripe += lanes)
      metadata::ReduceReplicaPrefixes(input, wire, totals, ep, logical, pitch, bound, stripe, pitch);
  }

  __aicore__ inline void Decide() const {
    metadata::DecideReplicaPlan<true>(nodes, edges, ids, keep, totals, ep, home, cap, bound, topk,
                                     percent, MX_ROUTE_UB_BYTES, moon ? metadata::kMoonEP : 0,
                                     slots, expanded, fixed_tail);
  }

  __aicore__ inline void Render(int lane, int lanes) {
    AscendC::LocalTensor<int32_t> decision(AscendC::TPosition::VECCALC, 0, kScratchWords);
    metadata::Load(decision, totals, 2);
    limit = decision.GetValue(0);
    active = decision.GetValue(1) != 0;
    if (!active) {
#if HMC_INDEXED_SCALED
      asc_vf_call<PadReplicaCounts>(dim3(kThreads), reinterpret_cast<Global>(input),
          reinterpret_cast<Global>(wire), ep, pitch, columns, home, lane, lanes);
      AscendC::PipeBarrier<PIPE_ALL>();
#else
      PadReplicaCounts(input, wire, ep, pitch, columns, home, lane, lanes);
#endif
      return;
    }
    for (int src = lane; src < ep; src += lanes)
      metadata::RenderReplicaRow(input, wire, ids, keep, starts, ep, home, bound, topk, pitch,
                                 MX_ROUTE_UB_BYTES, nullptr, slots, expanded, moon, src, pitch);
  }

  __aicore__ inline void OffsetsFor(const LocalRoute &local, int lane, int lanes) const {
    const int stride = (columns + 31) / 32 * 32;
#if HMC_INDEXED_SCALED
    if (lane >= ep) return;
    AscendC::LocalTensor<int32_t> errors(AscendC::TPosition::VECCALC, 0, kScratchWords);
    asc_vf_call<ParallelMetadata>(dim3(kThreads), reinterpret_cast<Global>(wire),
        reinterpret_cast<Offsets>(local.args[ROUTE_OFFSETS]), local.Data(ROUTE_SIZES), ep, columns, rank,
        hidden, pitch, stride, lane, lanes, bound, topk, local.slots / topk, limit,
        reinterpret_cast<Local>(errors.GetPhyAddr()), reinterpret_cast<Global>(active ? starts : nullptr), nullptr);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < kThreads; ++i)
      if (errors.GetValue(i)) AscendC::Trap();
#else
    const int group = MetadataGroup(ep, columns, stride, pitch);
    if (!group) AscendC::Trap();
    metadata::IndexedRouteValidation validation{{limit, local.slots / topk, topk, bound}, active ? starts : nullptr};
    metadata::BuildMetadata<false>(wire, local.args[ROUTE_OFFSETS], local.args[ROUTE_SIZES], ep, columns, rank,
        hidden, stride, group, (ep + group - 1) / group, MX_ROUTE_UB_BYTES, pitch, kHeader, validation,
        nullptr, nullptr, 0, nullptr, nullptr, 0, lane, lanes);
#endif
  }
};
}  // namespace MulticoreMx::route
