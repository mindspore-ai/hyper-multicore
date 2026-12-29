// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "fused_route.h"

namespace MulticoreMx::route {
// An empty plan keeps the original expert order. Fill only the physical
// count table, without materializing per-expert cuts or source start arrays.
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

// The normal indexed Push prologue publishes a logical histogram. Keep its
// records unchanged and map each physical transfer back to a logical span.
struct IndexedReplicaRoute {
  // Optional modes in the collectively checked count header (zero = interval cuts).
  static constexpr int kPrepareQuotas = 1 << 21;
  static constexpr int kSpreadQuotas = 2 << 21;
  int ep, home, logical, columns, slots, pitch, rank, hidden;
  int bound, topk, cap, percent, limit, policy, packing, tight_fill, tight_fill_bits, sort_dispatch_bits;
  bool active, moon;
  using Address = GM_ADDR;
  Address nodes, edges, input, expanded, ids, keep, totals, wire, starts;

  __aicore__ static inline int Line(int words) { return (words + 15) / 16 * 16; }

  // Points to the [limit, active] decision pair written by Decide() before JoinRoute(event + 4).
  __aicore__ static inline GM_ADDR DecisionFlags(const __gm__ MxLaunchDescriptor *launch, GM_ADDR expanded) {
    const int ep = launch->ep;
    const int home = launch->replica_operands;
    const int slots = launch->experts / ep - home;
    return expanded + (3 * Line(ep * slots) + 2 * Line(ep)) * sizeof(int32_t);
  }

  // Points to the rendered physical wire table [ep][pitch] after JoinRoute(event + 6).
  __aicore__ static inline GM_ADDR WireTable(const __gm__ MxLaunchDescriptor *launch, GM_ADDR expanded,
                                             int &pitch_out) {
    const int ep = launch->ep;
    const int home = launch->replica_operands;
    const int logical = ep * home;
    const int slots = launch->experts / ep - home;
    pitch_out = (launch->experts + kHeader + kLine - 1) / kLine * kLine;
    const int prefix = 3 * Line(ep * slots) + 2 * Line(ep) + Line(logical);
    return expanded + prefix * sizeof(int32_t);
  }

  __aicore__ inline IndexedReplicaRoute(const __gm__ MxLaunchDescriptor *launch, GM_ADDR *args,
                                       const CountExchange &exchange)
      : ep(exchange.ep), home(launch->replica_operands), logical(exchange.experts), columns(launch->experts),
        slots(columns / ep - home), pitch(exchange.pitch), rank(exchange.rank), hidden(launch->hidden),
        bound(launch->route_bound), topk(launch->unpermute_top_k), cap(launch->route_receive_bound),
        nodes(args[34]), edges(args[35]), input(reinterpret_cast<GM_ADDR>(exchange.table)), expanded(args[36]) {
    if (ep < 2 || ep > 4095 || home <= 0 || slots < 1 || slots > home || topk <= 0 || topk > logical || hidden <= 0 ||
        bound <= 0 || bound > INT32_MAX / topk / ep || bound > INT32_MAX / hidden ||
        launch->buffer_bytes[35] != ep * ep * sizeof(int32_t)) AscendC::Trap();
    ReadPolicy(launch->buffer_bytes[34]);
    ReadOrdering(launch);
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

  __aicore__ inline void ReadOrdering(const __gm__ MxLaunchDescriptor *launch) {
    policy = launch->route_mask & (3 << 21);
    packing = launch->route_mask & (MX_BATCH_LOCAL_FORWARD | MX_BATCH_LOCAL_BACKWARD);
    tight_fill_bits = launch->route_mask & MX_PLANNER_TIGHT_FILL_MASK;
    tight_fill = tight_fill_bits >> MX_PLANNER_TIGHT_FILL_SHIFT;
    sort_dispatch_bits = launch->route_mask & (MX_SORT_FWD_DISPATCH | MX_SORT_FWD_COMBINE | MX_SORT_FWD_CUBE);
    if (policy == (3 << 21) || (moon && (policy || packing || tight_fill || sort_dispatch_bits))) AscendC::Trap();
    // The temporary per-source summary lives in the render map. Other
    // strategies do not require this extra scratch or a second producer.
    if (policy && launch->cube_count < 2) AscendC::Trap();
    if (packing && hidden % 64) AscendC::Trap();
  }

  __aicore__ inline void ReadPolicy(uint64_t bytes) {
    // Keep the original [nodes, percent] ABI. Only MoonEP appends a policy tag.
    moon = bytes == (ep + 2) * sizeof(int32_t);
    if (!moon && bytes != (ep + 1) * sizeof(int32_t)) AscendC::Trap();
    const auto config = reinterpret_cast<Global>(nodes);
    percent = config[ep];
    if (percent < 100 || (moon && (config[ep + 1] != metadata::kMoonEP ||
                                  slots != home || topk != 8 || percent != 200))) AscendC::Trap();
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
    for (int stripe = lane; stripe * metadata::kReplicaColumns < logical; stripe += lanes)
      metadata::ReduceReplicaPrefixes(input, wire, totals, ep, logical, pitch, bound, stripe, pitch);
  }

  // Only the rendering pass writes logical starts. Reuse its logical
  // words per source between the prefix fence and the decision fence.
  __aicore__ inline void PrepareQuotas(int lane, int lanes) const {
    if (policy != kSpreadQuotas && policy != kPrepareQuotas) return;
    constexpr int width = metadata::kReplicaColumns;
    AscendC::LocalTensor<int32_t> data(AscendC::TPosition::VECCALC, 0, ep * width);
    for (int begin = (lane - 1) * width; begin < logical; begin += (lanes - 1) * width) {
      metadata::LoadReplicaColumns(data, wire, begin, ep, pitch, width);
      const auto summary = metadata::AsRawUb(data);
      if (begin + width > logical) {
        for (int i = 0; i < ep; ++i)
          for (int j = logical - begin; j < width; ++j) summary.SetValue(i * width + j, 0);
      }
      metadata::PackReplicaQuotas(summary, width, ep);
      AscendC::GlobalTensor<int32_t> target;
      target.SetGlobalBuffer(reinterpret_cast<Global>(starts) + begin);
      const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(ep), width * 4, 0,
                                            static_cast<uint32_t>((Line(columns) - width) * 4), 0};
      AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
      AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
      AscendC::DataCopyPad(target, data, copy);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

  __aicore__ inline void Decide() const {
    metadata::DecideReplicaPlan<true>(nodes, edges, ids, keep, totals, ep, home, cap, bound, topk,
                                     percent, MX_ROUTE_UB_BYTES, moon ? metadata::kMoonEP : 0, slots, expanded,
                                     tight_fill);
  }

  __aicore__ inline void Render(int lane, int lanes) {
    AscendC::LocalTensor<int32_t> decision(AscendC::TPosition::VECCALC, 0, kScratchWords);
    metadata::Load(decision, totals, 2);
    limit = decision.GetValue(0);
    active = decision.GetValue(1) != 0;
    if (!active) {
      asc_vf_call<PadReplicaCounts>(dim3(kThreads), reinterpret_cast<Global>(input),
          reinterpret_cast<Global>(wire), ep, pitch, columns, home, lane, lanes);
      AscendC::PipeBarrier<PIPE_ALL>();
      return;
    }
    for (int src = lane; src < ep; src += lanes)
      metadata::RenderReplicaRow(input, wire, ids, keep, starts, ep, home, bound, topk, pitch,
                                 MX_ROUTE_UB_BYTES, nullptr, slots, expanded, moon, src, pitch,
                                 policy == kSpreadQuotas);
  }

  __aicore__ inline void OffsetsFor(const LocalRoute &local, int lane, int lanes) const {
    if (lane >= ep) return;
    AscendC::LocalTensor<int32_t> errors(AscendC::TPosition::VECCALC, 0, kScratchWords);
    const int stride = (columns + 31) / 32 * 32;
    asc_vf_call<ParallelMetadata>(dim3(kThreads), reinterpret_cast<Global>(wire),
        reinterpret_cast<Offsets>(local.args[ROUTE_OFFSETS]), local.Data(ROUTE_SIZES), ep, columns, rank,
        hidden, pitch, stride, lane, lanes, bound, topk, local.slots / topk, limit,
        reinterpret_cast<Local>(errors.GetPhyAddr()), reinterpret_cast<Global>(active ? starts : nullptr), nullptr,
        policy | packing | tight_fill_bits | sort_dispatch_bits);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < kThreads; ++i)
      if (errors.GetValue(i)) AscendC::Trap();
  }
};
}  // namespace MulticoreMx::route
