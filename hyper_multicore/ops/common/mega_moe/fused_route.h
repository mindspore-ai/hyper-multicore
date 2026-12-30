// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "contracts/mx_launch_descriptor.h"
#include "data_plane/rma.h"
#include "invocation_protocol.h"
#include "route_metadata.h"
#include "indexed_route_record.h"
#include "expert_order.h"
#include "replica_planning.h"
#include "adapters/arch_traits.h"
#if HMC_INDEXED_SCALED
#include "simt_api/asc_simt.h"
#else
#include "adapters/arch22/route_indices.h"
#endif

namespace MulticoreMx::route {
namespace transport = hyper_multicore::shmem::data_plane;
namespace metadata = hyper_multicore::moe_route;
using Global = __gm__ int32_t *;
using Local = __ubuf__ int32_t *;
constexpr int kThreads = 256;
constexpr int kHeader = 3;
constexpr int kLine = 64 / sizeof(int32_t);
constexpr int kCopyWords = 4096 / sizeof(int32_t);
constexpr int kScratchWords = MX_ROUTE_UB_BYTES / sizeof(int32_t);
constexpr int kHistogramWords = 8192;
constexpr int kMaxBuckets = 2048;
constexpr int kScanWords = kThreads + kThreads / 16;
constexpr int kMaxRuns = kHistogramWords / kThreads;

#if HMC_INDEXED_SCALED
// A run owns consecutive slots, so its ordinal is a stable secondary key.
// Ignore invalid IDs until every peer has published. SourceTotal detects the missing slots.
__simt_callee__ inline void CountRun(Global ids, bool wide, Global mapping, Local hist, Local within,
    int first, int length, int tile, int end, bool cache) {
  for (int i = 0; i < length; ++i) {
    const int64_t id = ExpertId(ids, wide, first + i);
    if (id < tile || id >= end) continue;
    const int index = hist[id - tile]++;
    if (cache) within[i] = index;
    else mapping[first + i] = index;
  }
}

__simt_vf__ __launch_bounds__(256) inline void Histogram(
    Global ids, bool wide, Global partial, Global mapping, Local hist, Local within,
    int lane, int slots, int span, int experts, int tile, int runs, int pitch, bool cache) {
  const int t = threadIdx.x;
  for (int i = t; i < runs * pitch; i += kThreads) hist[i] = 0;
  Simt::ThreadBarrier();
  const int limit = tile + pitch - 1;
  const int end = limit < experts ? limit : experts;
  if (t < runs) {
    const int run = span / runs;
    const int first = lane * span + t * run;
    const int left = slots - first;
    CountRun(ids, wide, mapping, hist + t * pitch, cache ? within + t * run : within, first, left < run ? left : run,
             tile, end, cache);
  }
  Simt::ThreadBarrier();
  for (int bucket = t; tile + bucket < end; bucket += kThreads) {
    int sum = 0;
    for (int j = 0; j < runs; ++j) {
      const int i = j * pitch + bucket;
      const int count = hist[i];
      hist[i] = sum;
      sum += count;
    }
    partial[static_cast<int64_t>(lane) * experts + tile + bucket] = sum;
  }
  // A later tile overwrites hist. Save the stable lane-local ordinal first.
  if (experts <= kMaxBuckets) return;
  Simt::ThreadBarrier();
  for (int i = t; i < span; i += kThreads) {
    const int slot = lane * span + i;
    if (slot >= slots) break;
    const int64_t id = ExpertId(ids, wide, slot);
    if (id < tile || id >= end) continue;
    const int index = cache ? within[i] : mapping[slot];
    mapping[slot] = hist[(i / (span / runs)) * pitch + id - tile] + index;
  }
}

__simt_vf__ __launch_bounds__(256) inline void Prefix(
    Global partial, Global header, Global supplied, int count_bytes, Local base, Local sums,
    int lane, int workers, int experts, int tokens, int mask, int tile) {
  const int t = threadIdx.x;
  const int e = tile + t;
  int total = 0;
  int start = 0;
  if (e < experts) {
    for (int i = 0; i < workers; ++i) {
      const int n = partial[static_cast<int64_t>(i) * experts + e];
      if (i < lane) start += n;
      total += n;
    }
    if (lane == 0) {
      if (e == 0) {
        header[0] = 0;
        header[1] = tokens;
        header[2] = mask;
      }
      const int64_t expected = count_bytes == 8 ? reinterpret_cast<__gm__ int64_t *>(supplied)[e] :
                               count_bytes == 4 ? supplied[e] : total;
      header[kHeader + e] = expected == total ? total : -1;
    }
  }
  // Carry the exclusive scan across tiles. Add earlier lanes only to this lane's base.
  sums[t] = total;
  const int carry = tile ? sums[kScanWords] : 0;
  Simt::ThreadBarrier();
  int before = 0;
  for (int i = 0; i < (t & 15); ++i) before += sums[(t & ~15) + i];
  if ((t & 15) == 15) sums[kThreads + (t >> 4)] = before + total;
  Simt::ThreadBarrier();
  for (int i = 0; i < (t >> 4); ++i) before += sums[kThreads + i];
  if (t == kThreads - 1) sums[kScanWords] = carry + before + total;
  base[t] = carry + start + before;
}

__simt_vf__ __launch_bounds__(256) inline void ApplyTilePrefix(
    Global ids, bool wide, Global mapping, Local base, int lane, int slots, int span, int tile, int experts) {
  for (int i = threadIdx.x; i < span; i += kThreads) {
    const int slot = lane * span + i;
    if (slot >= slots) break;
    const int64_t id = ExpertId(ids, wide, slot);
    if (id >= tile && id < tile + kThreads && id < experts) mapping[slot] += base[id - tile];
  }
}

__simt_vf__ __launch_bounds__(256) inline void Scatter(
    Global ids, bool wide, Global probabilities, Global mapping, Global records, Global order,
    Local hist, Local within, Local base, int lane, int slots, int span, int experts, int topk,
    int runs, int pitch, bool cache) {
  for (int i = threadIdx.x; i < span; i += kThreads) {
    const int slot = lane * span + i;
    if (slot >= slots) break;
    const int64_t id = ExpertId(ids, wide, slot);
    if (id < 0 || id >= experts) {
      // Scale packing precedes collective validation. Never index it with an unwritten slot.
      mapping[slot] = slot;
      continue;
    }
    int row;
    if (experts <= kMaxBuckets) {
      const int index = cache ? within[i] : mapping[slot];
      row = base[id] + hist[(i / (span / runs)) * pitch + id] + index;
      mapping[slot] = row;
    } else {
      row = mapping[slot];
    }
    if (order) order[ExpertOrderSlot(ids, wide, slot, topk, id)] = row;
    records[2LL * row] = slot / topk;
    records[2LL * row + 1] = probabilities[slot];
  }
}

#endif

// Metadata uses the same UB for source rows and destination columns. The
// second source group also loads the global header into a separate 32 B line.
__aicore__ inline int MetadataGroup(int ep, int experts, int stride, int pitch) {
  const int local = experts / ep;
  const int64_t available = kScratchWords - 3 * stride - 2 * metadata::Aligned(local);
  int group = 1;
  while ((group * local) % 16 != 0) group *= 2;
  for (; group; group /= 2) {
    const int owned = group < ep ? group : ep;
    const int64_t rows = metadata::Aligned(static_cast<int64_t>(owned - 1) * pitch + experts + kHeader);
    const int64_t columns = ep * metadata::Aligned(owned * local);
    if (rows + (owned < ep ? 8 : 0) <= available && (owned == ep || columns <= available)) break;
  }
  return group;
}

// All lanes cooperatively scan one source row and the transposed destination
// columns. Keep the two prefixes in row units until the final indexed stores.
using Offsets = __gm__ int64_t *;
using OffsetScan = __ubuf__ int64_t *;
constexpr int kPrefixWords = 4 * (kScanWords + 1);
static_assert(kPrefixWords <= kScratchWords);

#if HMC_INDEXED_SCALED
__simt_callee__ inline int64_t TileOffset(OffsetScan partial, int n, int tile) {
  const int t = threadIdx.x;
  const int64_t carry = tile ? partial[kScanWords] : 0;
  partial[t] = n;
  Simt::ThreadBarrier();
  int64_t before = 0;
  for (int i = 0; i < (t & 15); ++i) before += partial[(t & ~15) + i];
  if ((t & 15) == 15) partial[kThreads + (t >> 4)] = before + n;
  Simt::ThreadBarrier();
  for (int i = 0; i < (t >> 4); ++i) before += partial[kThreads + i];
  if (t == kThreads - 1) partial[kScanWords] = carry + before + n;
  return carry + before;
}

__simt_callee__ inline void StoreTransfer(Offsets offsets, int index, int unit, int64_t start, int scale) {
  offsets[index] = start;
  offsets[unit + index] = start * scale;
}

__simt_callee__ inline void StoreReceive(Global sizes, int index, int stride, int n, int hidden) {
  sizes[index] = n;
  sizes[2 * stride + index] = static_cast<int64_t>(n) * hidden;
}

__simt_callee__ inline bool SourceSpan(Offsets offsets, Global sizes, Global starts, int e, int n,
    int peer, int rank, int experts, int local, int stride, int hidden, int64_t prefix, int64_t total) {
  // An interval may begin in the middle of a logical expert after a K64 cut.
  const int64_t start = starts ? starts[static_cast<int64_t>(peer) * ((experts + 15) / 16 * 16) + e] : prefix;
  const int unit = 4 * stride + local;
  if (peer == rank) {
    StoreTransfer(offsets, e, unit, start, hidden);
    StoreReceive(sizes, e, stride, n, hidden);
  }
  const int j = e - rank * local;
  if (j >= 0 && j < local) StoreTransfer(offsets, 3 * stride + peer * local + j, unit, start, hidden);
  return start >= 0 && start + n <= total;
}

__simt_callee__ inline void DestinationSpan(Offsets offsets, Global sizes, int j, int source, int n, int peer,
    int rank, int ep, int local, int stride, int hidden, int64_t prefix) {
  const int unit = 4 * stride + local;
  if (source == rank) StoreTransfer(offsets, stride + peer * local + j, unit, prefix, hidden);
  if (peer == rank) {
    const int index = source * local + j;
    StoreTransfer(offsets, 2 * stride + index, unit, prefix, hidden);
    StoreReceive(sizes, stride + index, stride, n, hidden);
    if (source == ep - 1) StoreTransfer(offsets, 4 * stride + j, unit, prefix + n, 1);
  }
}

__simt_callee__ inline void PullSpan(Global ranges, Global row, int peer, int rank, int local) {
  const int at = rank * local;
  int64_t before = 0, size = 0;
  for (int j = 0; j < at; ++j) before += row[kHeader + j];
  for (int j = 0; j < local; ++j) size += row[kHeader + at + j];
  ranges[2 * peer] = peer == rank ? 0 : before;
  ranges[2 * peer + 1] = peer == rank ? 0 : size;
}

__simt_vf__ __launch_bounds__(256) inline void ParallelMetadata(
    Global table, Offsets offsets, Global sizes, int ep, int experts, int rank, int hidden, int pitch,
    int stride, int lane, int lanes, int bound, int topk, int tokens, int capacity,
    Local errors, Global starts, Global ranges) {
  const int local = experts / ep;
  const int t = threadIdx.x;
  const auto src = reinterpret_cast<OffsetScan>(errors);
  const auto dst = src + kScanWords + 1;
  bool valid = true;
  for (int peer = lane; peer < ep; peer += lanes) {
    const auto row = table + static_cast<int64_t>(peer) * pitch;
    const int count = row[1];
    const int64_t total = static_cast<int64_t>(count) * topk;
    valid &= !row[0] && row[2] == table[2] && !(row[2] & ~metadata::BoundedRouteValidation::kRouteMask);
    valid &= bound ? count >= 0 && count <= bound : count == tokens;
    for (int tile = 0; tile < experts; tile += kThreads) {
      const int e = tile + t;
      const int j = e / ep;
      const int source = e % ep;
      const int n = e < experts ? row[kHeader + e] : 0;
      const int m = e < experts ? table[static_cast<int64_t>(source) * pitch + kHeader + peer * local + j] : 0;
      const int64_t send = TileOffset(src, n, tile);
      const int64_t receive = TileOffset(dst, m, tile);
      if (e < experts) {
        valid &= n >= 0 && n <= count;
        valid &= SourceSpan(offsets, sizes, starts, e, n, peer, rank, experts, local, stride, hidden, send, total);
        DestinationSpan(offsets, sizes, j, source, m, peer, rank, ep, local, stride, hidden, receive);
        if (e == experts - 1) valid &= send + n == total && receive + m <= capacity;
      }
      // Publish both carries before the next tile reuses the scratch.
      Simt::ThreadBarrier();
    }
    if (ranges && t == 0) PullSpan(ranges, row, peer, rank, local);
  }
  errors[t] = !valid;
}

// The forward event allocation ends in one signal line and one padded row per
// source. Ready protects reuse. A per-source signal protects this round's reads.
#endif

struct CountExchange {
  int rank, ep, experts, pitch;
  Global signals;
  Global table;

  __aicore__ inline CountExchange(const __gm__ MxLaunchDescriptor *launch, GM_ADDR events)
      : rank(launch->rank % launch->ep), ep(launch->ep), experts(launch->experts),
        pitch((experts + kHeader + kLine - 1) / kLine * kLine) {
    table = reinterpret_cast<Global>(events + launch->event_bytes) - static_cast<int64_t>(ep) * pitch;
    signals = ep == 1 ? nullptr : table - ep * kLine;
  }

  __aicore__ inline void CheckStorage(uint64_t bytes, uint32_t counters) const {
    // Ready and completion each have ep + 1 lines, followed by ep arrival signals.
    const uint64_t control = ep == 1 ? 0 : (3ULL * ep + 2) * kLine;
    const uint64_t words = counters + control + static_cast<uint64_t>(ep) * pitch;
    if (bytes != words * sizeof(int32_t)) AscendC::Trap();
  }

  __aicore__ inline int Generation(Global ready) const {
    AscendC::GlobalTensor<int32_t> generation;
    generation.SetGlobalBuffer(ready + ep * kLine, kLine);
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                    AscendC::DcciDst::CACHELINE_OUT>(generation[0]);
    return generation.GetValue(0);
  }

  __aicore__ inline void Publish(GM_ADDR header, int lane, int lanes, int generation, bool defer = false) const {
    auto dst = reinterpret_cast<GM_ADDR>(table + static_cast<int64_t>(rank) * pitch);
    for (int relative = lane; relative < ep; relative += lanes) {
      const int peer = (rank + relative) % ep;
      if (peer == rank) {
        // The histogram and local ordinals above the copy area are still live.
        AscendC::LocalTensor<int32_t> tmp(AscendC::TPosition::VECCALC, 0, kCopyWords);
        for (int i = 0; i < experts + kHeader; i += kCopyWords) {
          const int left = experts + kHeader - i;
          const int n = left < kCopyWords ? left : kCopyWords;
          metadata::Load(tmp, header + i * sizeof(int32_t), n);
          metadata::Store(dst + i * sizeof(int32_t), tmp, n);
        }
      } else {
#if HMC_INDEXED_SCALED
        // put_udma completes QP0 before the out-of-band signal is issued.
        transport::put_udma<int32_t>(dst, header, experts + kHeader, peer, 0);
#else
        transport::put(dst, header, (experts + kHeader) * sizeof(int32_t), peer);
#endif
        if (!defer) transport::signal_set(signals + rank * kLine, generation, peer);
      }
    }
  }

  // Pull receivers may issue GET immediately after consuming this generation.
  __aicore__ inline void Notify(int lane, int lanes, int generation) const {
    for (int relative = lane; relative < ep; relative += lanes) {
      const int peer = (rank + relative) % ep;
      if (peer != rank) transport::signal_set(signals + rank * kLine, generation, peer);
    }
  }

  __aicore__ inline void Wait(int lane, int lanes, int generation) const {
    for (int relative = lane; relative < ep; relative += lanes) {
      const int peer = (rank + relative) % ep;
      if (peer != rank) transport::signal_wait(signals + peer * kLine, transport::CompareOp::GreaterEqual, generation);
    }
  }

  __aicore__ inline void Build(GM_ADDR offsets, GM_ADDR sizes, const __gm__ MxLaunchDescriptor *launch,
                              int tokens, int lane, int lanes, GM_ADDR ranges) const {
    const int stride = (experts + 31) / 32 * 32;
    const int group = MetadataGroup(ep, experts, stride, pitch);
    const int topk = launch->unpermute_top_k;
    const int bound = launch->route_bound;
    const int capacity = launch->route_receive_bound;
    if (!group) {
#if HMC_INDEXED_SCALED
      AscendC::LocalTensor<int32_t> errors(AscendC::TPosition::VECCALC, 0, kPrefixWords);
      asc_vf_call<ParallelMetadata>(dim3(kThreads), table, reinterpret_cast<Offsets>(offsets),
          reinterpret_cast<Global>(sizes), ep, experts, rank, static_cast<int>(launch->hidden), pitch, stride,
          lane, lanes, bound, topk, tokens, capacity, reinterpret_cast<Local>(errors.GetPhyAddr()), nullptr,
          reinterpret_cast<Global>(ranges));
      AscendC::PipeBarrier<PIPE_ALL>();
      for (int i = 0; i < kThreads; ++i)
        if (errors.GetValue(i)) AscendC::Trap();
      return;
#else
      AscendC::Trap();
#endif
    }
    metadata::BuildMetadata<false>(reinterpret_cast<GM_ADDR>(table), offsets, sizes, ep, experts, rank,
        launch->hidden, stride, group, (ep + group - 1) / group, MX_ROUTE_UB_BYTES, pitch, kHeader,
        metadata::BoundedRouteValidation{capacity, tokens, topk, bound}, nullptr, nullptr, 0, ranges,
        nullptr, 0, lane, lanes);
  }
};

// A preflight failure cannot bind a graph. Use the same generation and publish
// a rejected header before failing locally, so no peer waits alone in teardown.
__aicore__ inline void Reject(const __gm__ MxLaunchDescriptor *launch, GM_ADDR events, GM_ADDR header) {
  if (launch->ep < 2 || !IsMxLaunchTopologyValid(launch->ep, launch->experts) ||
      launch->experts > INT32_MAX / 16 ||
      launch->runtime_bytes < (launch->experts + kHeader) * sizeof(int32_t)) AscendC::Trap();
  CountExchange exchange(launch, events);
  // An abort descriptor carries the counter prefix length in the event slot.
  exchange.CheckStorage(launch->event_bytes, launch->route_event);
  auto ready = reinterpret_cast<Global>(events) + launch->route_event;
  const int generation = MulticoreMoE::InvocationProtocol::Handshake(ready, exchange.ep, exchange.rank);
  exchange.Publish(header, 0, 1, generation);
  exchange.Wait(0, 1, generation);
  AscendC::Trap();
}

struct LocalRoute {
  GM_ADDR *args;
  Global mapping, records, order;
  GM_ADDR ranges = nullptr;
  int lane, workers, slots, span = 0, experts, topk, count_bytes;
  int runs = 0, pitch = 0;
  bool wide, cache = false;
  Local hist, within, base;

  __aicore__ inline LocalRoute(GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch, int index, int lanes)
      : lane(index), workers(lanes - 1), experts(launch->replica_operands ?
          launch->replica_operands * launch->ep : launch->experts), topk(launch->unpermute_top_k) {
    const int pair = launch->buffer_count - ForwardIndexedOperands(launch->version) -
                     PackedPullScaleOperands(launch) - 2;
    const int first = pair - ROUTE_OPERANDS;
    args = inputs + first;
    mapping = reinterpret_cast<Global>(inputs[pair]);
    order = launch->reduction_span ? reinterpret_cast<Global>(inputs[first - 1]) : nullptr;
    // MoonEP consumes the original slot map directly in the serial FP32 reducer.
    if (order == mapping) order = nullptr;
    slots = launch->buffer_bytes[pair] / sizeof(int32_t);
    if (IsIndexedPush(launch->version)) {
      records = reinterpret_cast<Global>(inputs[pair + 2]);
      if (launch->buffer_bytes[pair + 2] < 2 * sizeof(int32_t) * slots) AscendC::Trap();
    } else {
      // Use the physical record stride shared by all peers, not this rank's live rows.
      const uint32_t routes = launch->buffer_bytes[pair + 2] / sizeof(int32_t);
      const uint64_t end = IndexedSortWords(routes) +
                           static_cast<uint64_t>(kIndexedRecordWords) * IndexedAlignedRoutes(routes);
      if (routes < slots || (end + 3 * launch->ep) * sizeof(int32_t) > launch->buffer_bytes[pair + 3])
        AscendC::Trap();
      records = reinterpret_cast<Global>(inputs[pair + 3]) + IndexedSortWords(routes);
      if (launch->ep > 1)
        ranges = inputs[pair + 3] + end * sizeof(int32_t);
    }
#if HMC_INDEXED_SCALED
    // Trade runs for buckets, skewing consecutive runs across UB banks.
    // Above the resident limit, process one thread block of experts at a time.
    int buckets = kThreads;
    if (experts <= kMaxBuckets) {
      while (buckets < experts) buckets *= 2;
    }
    runs = kHistogramWords / buckets;
    pitch = buckets + 1;
    span = (static_cast<int64_t>(slots) + workers * runs - 1) / (workers * runs) * runs;
#else
    if (workers < 1 || 3 * metadata::Aligned(experts) + 8 > kScratchWords - kCopyWords) AscendC::Trap();
#endif
    wide = launch->buffer_bytes[first + ROUTE_IDS] == slots * sizeof(int64_t);
    count_bytes = launch->buffer_bytes[first + ROUTE_COUNTS] / experts;
    CheckBuffers(launch, first, pair);
#if HMC_INDEXED_SCALED
    // Runtime credits and SHMEM scratch use low UB while histograms are live.
    static_assert(kCopyWords + kHistogramWords + kMaxRuns + kMaxBuckets + kScanWords + 1 <= kScratchWords);
    AscendC::LocalTensor<int32_t> ub(AscendC::TPosition::VECCALC, 0, kScratchWords);
    hist = reinterpret_cast<Local>(ub.GetPhyAddr()) + kCopyWords;
    within = hist + runs * pitch;
    base = reinterpret_cast<Local>(ub.GetPhyAddr()) + kScratchWords - kScanWords - 1 - buckets;
    cache = span <= base - within;
#endif
  }

  __aicore__ inline void CheckBuffers(const __gm__ MxLaunchDescriptor *launch, int first, int pair) const {
    const int stride = (launch->experts + 31) / 32 * 32;
    if (slots % topk || (launch->route_bound && slots / topk > launch->route_bound) ||
        launch->buffer_bytes[first + ROUTE_IDS] != slots * (wide ? sizeof(int64_t) : sizeof(int32_t)) ||
        launch->buffer_bytes[first + ROUTE_PROBS] != slots * sizeof(float) ||
        (count_bytes != 0 && count_bytes != 4 && count_bytes != 8) ||
        launch->buffer_bytes[first + ROUTE_PARTIALS] < sizeof(int32_t) * workers * experts ||
        launch->buffer_bytes[first + ROUTE_HEADER] < (experts + kHeader) * sizeof(int32_t) ||
        launch->buffer_bytes[first + ROUTE_OFFSETS] <
            2 * (4 * stride + launch->experts / launch->ep) * sizeof(int64_t) ||
        launch->buffer_bytes[first + ROUTE_SIZES] < 4 * stride * sizeof(int32_t)) AscendC::Trap();
  }

  __aicore__ inline Global Data(int i) const { return reinterpret_cast<Global>(args[i]); }

#if HMC_INDEXED_SCALED
  __aicore__ inline void Count() const {
    if (lane >= workers) return;
    for (int tile = 0; tile < experts; tile += pitch - 1) {
      asc_vf_call<Histogram>(dim3(kThreads), Data(ROUTE_IDS), wide, Data(ROUTE_PARTIALS), mapping, hist, within,
                             lane, slots, span, experts, tile, runs, pitch, cache);
    }
  }

  __aicore__ inline void Scan(int mask) const {
    if (lane >= workers) return;
    const bool tiled = experts > kMaxBuckets;
    for (int tile = 0; tile < experts; tile += kThreads) {
      asc_vf_call<Prefix>(dim3(kThreads), Data(ROUTE_PARTIALS), Data(ROUTE_HEADER), Data(ROUTE_COUNTS), count_bytes,
                          base + (tiled ? 0 : tile), base + pitch - 1, lane, workers, experts,
                          slots / topk, mask, tile);
      if (tiled) {
        asc_vf_call<ApplyTilePrefix>(dim3(kThreads), Data(ROUTE_IDS), wide, mapping, base, lane, slots, span,
                                     tile, experts);
      }
    }
  }

  __aicore__ inline void Pack() const {
    if (lane < workers)
      asc_vf_call<Scatter>(dim3(kThreads), Data(ROUTE_IDS), wide, Data(ROUTE_PROBS), mapping, records, order,
                           hist, within, base, lane, slots, span, experts, topk, runs, pitch, cache);
  }
#else
  // Keep the exclusive prefix resident above the credit and header copy area.
  // Only the route lanes participate. Their caller owns all joins.
  using Indices = MulticoreRuntime::IndexedArch::RouteIndices;
  __aicore__ inline AscendC::LocalTensor<int32_t> Cursor() const {
    return AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, kCopyWords * sizeof(int32_t),
                                        kScratchWords - kCopyWords);
  }
  __aicore__ inline int Boundary(int i) const {
    return (static_cast<int64_t>(slots / topk) * i / workers) * topk;
  }
  __aicore__ inline Global Keys() const { return Data(ROUTE_IDS); }
  __aicore__ inline Global Counts() const { return Data(ROUTE_COUNTS); }
  __aicore__ inline GM_ADDR Header() const { return args[ROUTE_HEADER]; }
  __aicore__ inline GM_ADDR Partials() const { return args[ROUTE_PARTIALS]; }
  __aicore__ inline void Count() const {
    if (lane < workers) Indices::Count(*this);
  }
  __aicore__ inline void Scan(int mask) const {
    if (lane < workers) Indices::Scan(*this, mask);
  }
  __aicore__ inline void Pack() const {
    if (lane < workers)
      Indices::Scatter(Cursor(), Keys(), args[ROUTE_PROBS], reinterpret_cast<GM_ADDR>(mapping),
                       reinterpret_cast<GM_ADDR>(order), reinterpret_cast<__gm__ uint32_t *>(records),
                       wide, experts, topk, Boundary(lane), Boundary(lane + 1));
  }
#endif
};
}  // namespace MulticoreMx::route
