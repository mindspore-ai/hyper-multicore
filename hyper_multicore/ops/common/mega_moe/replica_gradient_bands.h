// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_MOE_REPLICA_GRADIENT_BANDS_H
#define HMC_MOE_REPLICA_GRADIENT_BANDS_H

#include "common/mega_moe/gradient_band_producer.h"
#include "common/mega_moe/replica_weight_ready.h"
#include "data_plane/rma.h"
#include "data_plane/sync.h"

namespace MulticoreRuntime {

#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
__aicore__ inline void LoadReplicaGradientBlock(AscendC::LocalTensor<float> local,
                                                AscendC::LocalTensor<float> remote,
                                                AscendC::GlobalTensor<float> &home,
                                                AscendC::GlobalTensor<float> &guest,
                                                int64_t offset, uint32_t count, int32_t event) {
  AscendC::DataCopyExtParams params{1, count * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
  AscendC::DataCopyPadExtParams<float> padding{false, 0, 0, 0};
  AscendC::DataCopyPad(local, home[offset], params, padding);
  AscendC::DataCopyPad(remote, guest[offset], params, padding);
  AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(event);
}
#endif

// Every worker owns disjoint blocks; peers visit each block in the same FP32 order.
template <bool FinalBf16 = false>
__aicore__ inline void AddReplicaGradient(GM_ADDR output, GM_ADDR source, int64_t elements,
                                          int32_t peer, int32_t worker, int32_t workers,
                                          GM_ADDR final_output = nullptr) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  constexpr int32_t block_elements = 4096;
  constexpr int32_t buffers = 2;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, buffers * 2 * block_elements * sizeof(float));
  auto storage = buffer.Get<float>();
  AscendC::GlobalTensor<float> home, guest;
  AscendC::GlobalTensor<bfloat16_t> final_home;
  if constexpr (FinalBf16) {
    final_home.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(final_output), elements);
  }
  home.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), elements);
  auto mapped = hyper_multicore::shmem::data_plane::remote_ptr(
      reinterpret_cast<__gm__ void *>(source), peer);
  if (mapped == nullptr) AscendC::Trap();
  guest.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(mapped), elements);
  const int64_t stride = static_cast<int64_t>(workers) * block_elements;
  const int64_t first = static_cast<int64_t>(worker) * block_elements;
  for (int32_t slot = 0; slot < buffers; ++slot) {
    const int64_t offset = first + slot * stride;
    if (offset < elements) {
      const uint32_t count = static_cast<uint32_t>(elements - offset < block_elements ? elements - offset
                                                                                      : block_elements);
      LoadReplicaGradientBlock(storage[slot * 2 * block_elements], storage[(slot * 2 + 1) * block_elements],
                               home, guest, offset, count, slot);
    }
  }
  int32_t slot = 0;
  for (int64_t offset = first; offset < elements; offset += stride) {
    auto local = storage[slot * 2 * block_elements];
    auto remote = storage[(slot * 2 + 1) * block_elements];
    const uint32_t count = static_cast<uint32_t>(elements - offset < block_elements ? elements - offset
                                                                                    : block_elements);
    AscendC::DataCopyExtParams params{1, count * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
    AscendC::Add(local, local, remote, count);
    if constexpr (FinalBf16) {
      // The guest tile is dead after Add, so its UB slot can hold the final BF16 tile.
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Cast(remote.ReinterpretCast<bfloat16_t>(), local, AscendC::RoundMode::CAST_RINT, count);
      params.blockLen = count * sizeof(bfloat16_t);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(slot);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(slot);
    AscendC::SetAtomicNone();
    if constexpr (FinalBf16) {
      AscendC::DataCopyPad(final_home[offset], remote.ReinterpretCast<bfloat16_t>(), params);
    } else {
      AscendC::DataCopyPad(home[offset], local, params);
    }
    // Refill this slot only after its store; the other slot can still execute.
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    const int64_t next = offset + buffers * stride;
    if (next < elements) {
      const uint32_t next_count = static_cast<uint32_t>(elements - next < block_elements ? elements - next
                                                                                         : block_elements);
      LoadReplicaGradientBlock(local, remote, home, guest, next, next_count, slot);
    }
    slot = (slot + 1) % buffers;
  }
  AscendC::PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
#endif
}

}  // namespace MulticoreRuntime

namespace MulticoreMoE {
struct ReplicaGradientBandRecord {
  uint64_t home, slots, epoch, rows, columns, band_rows, bands;
  uint64_t owner, guest, owner_flags, guest_flags, owned;
  uint64_t scratch, rank, ack, done;
};
struct ReplicaGradientBandEdge {
  uint64_t peer, slot, owner, last;
};
static_assert(sizeof(ReplicaGradientBandRecord) == 128);
static_assert(sizeof(ReplicaGradientBandEdge) == 32);
constexpr uint64_t kFp32ToBf16ReplicaGradientTable = 2;
constexpr uint64_t kBf16ReplicaGradientTable = 3;
constexpr uint64_t kFp32ReplicaGradientTable = 4;

__aicore__ inline uint64_t ReplicaGradientProtocol(const __gm__ ReplicaLaunch *launch) {
  if (launch == nullptr || launch->gradient == 0) return 0;
  return *reinterpret_cast<const __gm__ uint64_t *>(launch->gradient);
}

__aicore__ inline uint64_t GradientBandOwnerScratch(const __gm__ ReplicaGradientBandRecord *record,
                                                     uint32_t expert) {
  const auto edges = reinterpret_cast<const __gm__ ReplicaGradientBandEdge *>(record + 1);
  const auto mapping = reinterpret_cast<const __gm__ uint64_t *>(edges + record->owned);
  return mapping[expert];
}

__aicore__ inline const __gm__ uint64_t *GradientBandGuestOwners(
    const __gm__ ReplicaGradientBandRecord *record) {
  const auto edges = reinterpret_cast<const __gm__ ReplicaGradientBandEdge *>(record + 1);
  return reinterpret_cast<const __gm__ uint64_t *>(edges + record->owned) + record->home;
}

__aicore__ inline __gm__ ReplicaGradientBandRecord *GetReplicaGradientBands(
    const __gm__ ReplicaLaunch *launch, uint32_t projection) {
  if (launch == nullptr || launch->gradient == 0) return nullptr;
  auto table = reinterpret_cast<__gm__ uint64_t *>(launch->gradient);
  const auto protocol = table[0];
#if __NPU_ARCH__ == 3510
  // The 950 worker writes FP32 throughout. Only autograd may cast at a BF16 root.
  if (protocol != kFp32ReplicaGradientTable) AscendC::Trap();
#else
  if (protocol < kFp32ToBf16ReplicaGradientTable || protocol > kFp32ReplicaGradientTable) AscendC::Trap();
#endif
  if (table[1] != 3 || table[2] < 19) AscendC::Trap();
  auto record = reinterpret_cast<__gm__ ReplicaGradientBandRecord *>(table + table[projection + 1]);
  // Completion flags reserve exactly one line per home slot on each rank.
  if (record->slots > record->home) AscendC::Trap();
  if (record->owned && ((protocol == kFp32ToBf16ReplicaGradientTable) != (record->scratch != 0))) AscendC::Trap();
  return record;
}

__aicore__ inline uint64_t GradientBandExpertFlags(const __gm__ ReplicaGradientBandRecord *record,
                                                   uint32_t expert, uint32_t cubes) {
  if (expert >= record->home + record->slots || record->bands == 0 ||
      record->bands > MulticoreRuntime::GradientBandProducer::kMaxBands ||
      record->band_rows == 0 || record->epoch == 0 || record->epoch > 0x7fffffff) AscendC::Trap();
  const uint64_t stride = record->bands * cubes * MulticoreRuntime::kReplicaFlagLineBytes;
  const uint64_t base = expert < record->home ? record->owner_flags : record->guest_flags;
  if (base == 0) AscendC::Trap();
  return base + (expert < record->home ? expert : expert - record->home) * stride;
}

#if HMC_BF16_REPLICA_ENABLED && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
__aicore__ inline void ValidateReplicaBandGeometry(const __gm__ ReplicaGradientBandRecord *record,
                                                   uint32_t worker, uint32_t cubes, uint32_t ep) {
  if (cubes == 0 || worker >= cubes || record->band_rows == 0 || record->rows == 0 || record->columns == 0 ||
      record->bands == 0 || record->bands > MulticoreRuntime::GradientBandProducer::kMaxBands ||
      record->bands != (record->rows + record->band_rows - 1) / record->band_rows ||
      record->epoch == 0 || record->epoch > 0x7fffffff || record->ack == 0 || record->done == 0 ||
      record->owned > ep * record->slots) AscendC::Trap();
}

struct ReplicaBandAssignment {
  uint32_t band, groups, lane, lanes;
};

__aicore__ inline ReplicaBandAssignment AssignReplicaBands(uint32_t worker, uint32_t cubes, uint32_t bands) {
  constexpr uint32_t kA3MergeGroups = 4;
  const uint32_t groups = bands < kA3MergeGroups ? bands : kA3MergeGroups;
  const uint32_t group = worker % groups;
  return {group, groups, worker / groups, (cubes - 1 - group) / groups + 1};
}

__aicore__ inline void FinishReplicaBandReads(const __gm__ ReplicaGradientBandRecord *record,
                                             const __gm__ ReplicaGradientBandEdge *edges,
                                             uint32_t worker, uint32_t cubes, const ReplicaGradientTrace &trace) {
  using MulticoreRuntime::PublishReplicaEpoch;
  // Advertise reuse only after every local consumer has completed its stores.
  PublishReplicaEpoch(reinterpret_cast<GM_ADDR>(record->done + worker * kReplicaFlagLineBytes), record->epoch);
  if (worker != 0) return;
  const auto drain_start = trace.Now();
  for (uint32_t lane = 0; lane < cubes; ++lane) {
    WaitReplicaEpoch(record->done + lane * kReplicaFlagLineBytes, record->epoch);
  }
  const auto drained = trace.Now();
  for (uint32_t index = 0; index < record->owned; ++index) {
    const uint64_t line = record->rank * record->home + edges[index].slot;
    hyper_multicore::shmem::data_plane::signal_set(
        reinterpret_cast<__gm__ int32_t *>(record->ack + line * kReplicaFlagLineBytes),
        static_cast<int32_t>(record->epoch), static_cast<int32_t>(edges[index].peer));
  }
  const auto published = trace.Now();
  trace.Record(ReplicaTraceStage::OWNER_DRAIN, drain_start, drained);
  trace.Record(ReplicaTraceStage::ACK_PUBLISH, drained, published);
}

__aicore__ inline void WaitBandCubeFlags(uint64_t local, uint64_t remote, bool owner_produces,
                                         uint64_t signal, uint32_t cubes, uint64_t epoch) {
  for (uint32_t cube = 0; cube < cubes; ++cube) {
    const uint64_t offset = signal + static_cast<uint64_t>(cube) * kReplicaFlagLineBytes;
    if (owner_produces) WaitReplicaEpoch(local + offset, epoch);
    WaitReplicaEpoch(remote + offset, epoch);
  }
}

__aicore__ inline void ReduceFp32ReplicaEdge(const __gm__ ReplicaGradientBandRecord *record,
                                             const __gm__ ReplicaGradientBandEdge &edge,
                                             const __gm__ int64_t *expert_groups, uint32_t band,
                                             uint64_t offset, uint64_t elements, uint64_t matrix_elements,
                                             uint32_t lane, uint32_t lanes, uint32_t cubes, uint32_t ep,
                                             ReplicaGradientTrace &trace) {
  using MulticoreRuntime::AddReplicaGradient;
  if (edge.peer >= ep || edge.slot >= record->slots || edge.owner >= record->home) AscendC::Trap();
  const int64_t owner_start = edge.owner == 0 ? 0 : expert_groups[edge.owner - 1];
  const bool owner_produces = expert_groups[edge.owner] > owner_start;
  const auto local = owner_produces ? GradientBandExpertFlags(record, edge.owner, cubes) : 0;
  const auto guest = GradientBandExpertFlags(record, record->home + edge.slot, cubes);
  auto mapped = hyper_multicore::shmem::data_plane::remote_ptr(reinterpret_cast<__gm__ void *>(guest), edge.peer);
  if (mapped == nullptr) AscendC::Trap();
  const auto wait_start = trace.Now();
  const uint64_t signal = static_cast<uint64_t>(band) * cubes * kReplicaFlagLineBytes;
  WaitBandCubeFlags(local, reinterpret_cast<uint64_t>(mapped), owner_produces, signal, cubes, record->epoch);
  trace.ObserveReadyWait(wait_start, band, edge.owner);
  auto src = reinterpret_cast<GM_ADDR>(record->guest + (edge.slot * matrix_elements + offset) * sizeof(float));
#if __NPU_ARCH__ == 2201
  // Only BF16 destinations with FP32 partials need the owner's scratch and a final cast.
  if (record->scratch != 0) {
    const uint64_t scratch = GradientBandOwnerScratch(record, edge.owner);
    if (scratch == 0) AscendC::Trap();
    auto partial = reinterpret_cast<GM_ADDR>(
        record->scratch + ((scratch - 1) * matrix_elements + offset) * sizeof(float));
    if (edge.last != 0) {
      auto final = reinterpret_cast<GM_ADDR>(
          record->owner + (edge.owner * matrix_elements + offset) * sizeof(bfloat16_t));
      AddReplicaGradient<true>(partial, src, elements, edge.peer, lane, lanes, final);
    } else {
      AddReplicaGradient(partial, src, elements, edge.peer, lane, lanes);
    }
    return;
  }
#endif
  // FP32 roots receive the sum directly. Empty owners were cleared before launch.
  auto dst = reinterpret_cast<GM_ADDR>(record->owner + (edge.owner * matrix_elements + offset) * sizeof(float));
  AddReplicaGradient(dst, src, elements, edge.peer, lane, lanes);
}
#endif

__aicore__ inline void ReturnReplicaGradientBands(const __gm__ ReplicaGradientBandRecord *record,
                                                 GM_ADDR groups_address, uint32_t worker, uint32_t cubes, uint32_t ep,
                                                 ReplicaGradientTrace &trace) {
#if HMC_BF16_REPLICA_ENABLED && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (record == nullptr || record->owned == 0) return;
  ValidateReplicaBandGeometry(record, worker, cubes, ep);
#if __NPU_ARCH__ == 3510
  // schedule.py reserves the first four even vector lanes. All Cube lanes
  // still publish completion, independently of this consumer count.
  const uint32_t readers = cubes < 4 ? cubes : 4;
  if (worker >= readers) return;
#else
  const uint32_t readers = cubes;
#endif
  const auto edges = reinterpret_cast<const __gm__ ReplicaGradientBandEdge *>(record + 1);
  const auto expert_groups = reinterpret_cast<const __gm__ int64_t *>(groups_address);
  const auto assignment = AssignReplicaBands(worker, readers, record->bands);
  const uint64_t matrix_elements = record->rows * record->columns;
  const auto reduce_start = trace.Now();
  for (uint32_t band = assignment.band; band < record->bands; band += assignment.groups) {
    const uint64_t offset = band * record->band_rows * record->columns;
    const uint64_t length = record->band_rows * record->columns;
    const uint64_t elements = matrix_elements - offset < length ? matrix_elements - offset : length;
    for (uint32_t i = 0; i < record->owned; ++i) {
      ReduceFp32ReplicaEdge(record, edges[i], expert_groups, band, offset, elements, matrix_elements,
                            assignment.lane, assignment.lanes, cubes, ep, trace);
    }
  }
  const auto reduce_end = trace.Now();
  FinishReplicaBandReads(record, edges, worker, readers, trace);
  trace.RecordReduction(reduce_start, reduce_end);
#endif
}

#if HMC_BF16_REPLICA_ENABLED && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
__aicore__ inline uint32_t WaitForBf16BandPartials(const __gm__ ReplicaGradientBandRecord *record,
                                                 const __gm__ ReplicaGradientBandEdge *edges, uint32_t first,
                                                 uint64_t owner, bool owner_produces, uint64_t signal,
                                                 uint32_t cubes, uint32_t ep) {
  if (owner_produces) {
    const auto flags = GradientBandExpertFlags(record, owner, cubes);
    for (uint32_t cube = 0; cube < cubes; ++cube) {
      WaitReplicaEpoch(flags + signal + static_cast<uint64_t>(cube) * kReplicaFlagLineBytes, record->epoch);
    }
  }
  uint32_t last = first;
  do {
    if (last >= record->owned || edges[last].owner != owner ||
        edges[last].peer >= ep || edges[last].slot >= record->slots) AscendC::Trap();
    const auto flags = GradientBandExpertFlags(record, record->home + edges[last].slot, cubes);
    const auto remote = hyper_multicore::shmem::data_plane::remote_ptr(
        reinterpret_cast<__gm__ void *>(flags), edges[last].peer);
    if (remote == nullptr) AscendC::Trap();
    for (uint32_t cube = 0; cube < cubes; ++cube) {
      WaitReplicaEpoch(
          reinterpret_cast<uint64_t>(remote) + signal + static_cast<uint64_t>(cube) * kReplicaFlagLineBytes,
          record->epoch);
    }
  } while (edges[last++].last == 0);
  return last;
}

__aicore__ inline void ReduceBf16OwnerBand(const __gm__ ReplicaGradientBandRecord *record,
                                           const __gm__ ReplicaGradientBandEdge *edges, uint32_t first, uint32_t last,
                                           uint64_t owner, bool owner_produces, uint64_t start, uint64_t end,
                                           uint64_t matrix, uint32_t lane, uint32_t lanes,
                                           AscendC::LocalTensor<float> &accum, AscendC::LocalTensor<float> &partial,
                                           AscendC::LocalTensor<bfloat16_t> &native_home,
                                           AscendC::LocalTensor<bfloat16_t> &native_guest) {
  constexpr uint32_t tile = 4096;
  const auto owner_base = reinterpret_cast<__gm__ bfloat16_t *>(record->owner);
  const auto guest_base = reinterpret_cast<__gm__ bfloat16_t *>(record->guest);
  AscendC::DataCopyPadExtParams<bfloat16_t> padding{false, 0, 0, 0};
  for (uint64_t offset = start + lane * tile; offset < end; offset += lanes * tile) {
    const uint32_t count = end - offset < tile ? end - offset : tile;
    AscendC::DataCopyExtParams transfer{1, count * static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::GlobalTensor<bfloat16_t> home;
    home.SetGlobalBuffer(owner_base + owner * matrix + offset, count);
    if (owner_produces) AscendC::DataCopyPad(native_home, home, transfer, padding);
    for (uint32_t edge = first; edge < last; ++edge) {
      auto remote = hyper_multicore::shmem::data_plane::remote_ptr(
          reinterpret_cast<__gm__ void *>(guest_base + edges[edge].slot * matrix), edges[edge].peer);
      if (remote == nullptr) AscendC::Trap();
      AscendC::GlobalTensor<bfloat16_t> guest;
      guest.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(remote) + offset, count);
      AscendC::DataCopyPad(native_guest, guest, transfer, padding);
      AscendC::PipeBarrier<PIPE_ALL>();
      if (edge == first) {
        if (owner_produces) AscendC::Cast(accum, native_home, AscendC::RoundMode::CAST_NONE, count);
        else AscendC::Duplicate(accum, 0.0f, count);
      }
      AscendC::Cast(partial, native_guest, AscendC::RoundMode::CAST_NONE, count);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Add(accum, accum, partial, count);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
    AscendC::Cast(native_home, accum, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetAtomicNone();
    AscendC::DataCopyPad(home, native_home, transfer);
    AscendC::PipeBarrier<PIPE_ALL>();
  }
}
#endif

__aicore__ inline void ReturnBf16ReplicaGradientBands(const __gm__ ReplicaGradientBandRecord *record,
                                                     GM_ADDR groups_address, uint32_t worker,
                                                     uint32_t cubes, uint32_t ep, ReplicaGradientTrace &trace) {
#if HMC_BF16_REPLICA_ENABLED && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (record == nullptr || record->owned == 0) return;
  ValidateReplicaBandGeometry(record, worker, cubes, ep);
  if (record->scratch != 0) AscendC::Trap();
  const auto edges = reinterpret_cast<const __gm__ ReplicaGradientBandEdge *>(record + 1);
  const auto expert_groups = reinterpret_cast<const __gm__ int64_t *>(groups_address);
  const auto assignment = AssignReplicaBands(worker, cubes, record->bands);
  const uint64_t matrix = record->rows * record->columns;
  constexpr uint32_t tile = 4096;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, tile * (2 * sizeof(float) + 2 * sizeof(bfloat16_t)));
  auto accum = buffer.Get<float>();
  auto partial = accum[tile];
  auto native_home = accum[2 * tile].ReinterpretCast<bfloat16_t>();
  auto native_guest = native_home[tile];

  const auto reduce_start = trace.Now();
  for (uint32_t band = assignment.band; band < record->bands; band += assignment.groups) {
    const uint64_t start = band * record->band_rows * record->columns;
    const uint64_t length = record->band_rows * record->columns;
    const uint64_t end = start + length < matrix ? start + length : matrix;
    const uint64_t signal = static_cast<uint64_t>(band) * cubes * kReplicaFlagLineBytes;
    // The host groups edges by owner and retains the original peer/slot order
    // inside each group. Keep the FP32 sum in UB through all its contributors.
    for (uint32_t first = 0; first < record->owned;) {
      const uint64_t owner = edges[first].owner;
      if (owner >= record->home) AscendC::Trap();
      const int64_t owner_start = owner == 0 ? 0 : expert_groups[owner - 1];
      const bool owner_produces = expert_groups[owner] > owner_start;
      const auto wait_start = trace.Now();
      const uint32_t last = WaitForBf16BandPartials(record, edges, first, owner, owner_produces, signal, cubes, ep);
      trace.ObserveReadyWait(wait_start, band, owner);
      ReduceBf16OwnerBand(record, edges, first, last, owner, owner_produces, start, end, matrix,
                          assignment.lane, assignment.lanes, accum, partial, native_home, native_guest);
      first = last;
    }
  }
  pipe.Destroy();
  const auto reduce_end = trace.Now();
  FinishReplicaBandReads(record, edges, worker, cubes, trace);
  trace.RecordReduction(reduce_start, reduce_end);
#endif
}

__aicore__ inline void WaitReplicaGradientAcks(const __gm__ ReplicaGradientBandRecord *record, uint32_t ep,
                                             const ReplicaGradientTrace &trace) {
#if HMC_BF16_REPLICA_ENABLED && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (record == nullptr || record->epoch == 0 || record->epoch > 0x7fffffff ||
      record->ack == 0 || record->slots > record->home) AscendC::Trap();
  const auto owners = GradientBandGuestOwners(record);
  for (uint32_t slot = 0; slot < record->slots; ++slot) {
    if (owners[slot] != UINT64_MAX) {
      if (owners[slot] >= ep) AscendC::Trap();
      const uint64_t line = owners[slot] * record->home + slot;
      const auto start = trace.Now();
      WaitReplicaEpoch(record->ack + line * kReplicaFlagLineBytes, record->epoch);
      trace.Record(ReplicaTraceStage::GUEST_ACK_WAIT, start, trace.Now(), slot,
                   trace.physical_base + record->home + slot);
    }
  }
#endif
}

}  // namespace MulticoreMoE

#endif  // HMC_MOE_REPLICA_GRADIENT_BANDS_H
