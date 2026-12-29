// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#ifndef MULTICORE_MEGA_MOE_MX_TOKEN_WAVE_STATE_H
#define MULTICORE_MEGA_MOE_MX_TOKEN_WAVE_STATE_H

#include "kernel_operator.h"
#include "adapters/arch_traits.h"
#if !HMC_INDEXED_FETCH_ADD && !defined(__DAV_CUBE__)
#include "adapters/arch22/wave_credit.h"
#endif
#include "common/mega_moe/contracts/mx_token_wave.h"
#include "common/mega_moe/mx_token_wave_trace.h"

namespace MulticoreMx {

// Map only the scalar control region. On a 910C a bypass store reaches
// the first 32 bytes of each aligned 128-byte line. Dispatch cursors use
// ordinary per-lane stores and keep their original dense stride.
constexpr uint32_t kWaveStoreSpan = MulticoreRuntime::IndexedArch::kWaveStoreSpan;

__aicore__ inline uint32_t WaveScratchWords(const TokenWaveStorage &layout) {
  return layout.words + (kWaveStoreSpan - 1) * layout.dispatch_cursors;
}

__aicore__ inline uint32_t WaveWord(uint32_t word) {
  if constexpr (kWaveStoreSpan == 1) return word;
  return (word / 8) * (8 * kWaveStoreSpan) + word % 8;
}

__aicore__ inline uint32_t WaveRecord(uint32_t word) {
  // Align each four-word packet and FIX ring before mapping its base.
  // The unused ready bitmap and the aligned cursor base absorb the gap.
  if constexpr (kWaveStoreSpan == 1) return word;
  return WaveWord((word + 3U) & ~3U);
}

struct TokenTile {
  uint32_t expert;
  uint32_t expert_start;
  RowRange rows;
};

struct TokenWaveRowOrder {
  uint32_t preferred = 0;
  uint32_t warmup = 0;
  uint32_t tail_begin = UINT32_MAX;

  __aicore__ inline uint32_t FirstStage(uint32_t up_head) const {
    return warmup != 0 ? 0 : up_head >= tail_begin ? 1 : preferred;
  }

  __aicore__ inline void Submitted(uint32_t stage) {
    if (stage == 0 && warmup != 0) --warmup;
    preferred = stage ^ 1U;
  }
};

class TokenWaveState {
 public:
  __aicore__ inline TokenWaveState(const TokenWavePlan &plan, __gm__ uint32_t *storage,
                                  __gm__ int64_t *group_list, uint32_t experts, uint32_t cubes, uint32_t ep)
      : plan(plan), experts(experts), storage_(storage), group_list_(group_list),
        layout_(WaveStorage(plan.tile_capacity, experts, cubes, ep)), cubes_(cubes) {}

  __aicore__ inline __gm__ WaveDispatchCursor *DispatchCursors(uint32_t lane) const {
    return reinterpret_cast<__gm__ WaveDispatchCursor *>(
        storage_ + kWaveStoreSpan * layout_.dispatch_cursors + lane * layout_.dispatch_cursor_stride);
  }

  __aicore__ inline void Init(bool publisher) {
    uint32_t regular_tiles = 0;
    if (publisher) {
      uint32_t prefix = 0;
      int64_t start = 0;
      for (uint32_t expert = 0; expert < experts; ++expert) {
        const int64_t end = group_list_[expert];
        if (end < start || end > UINT32_MAX) AscendC::Trap();
        const uint32_t rows = static_cast<uint32_t>(end - start);
        const auto ids = ExpertTileIds({static_cast<uint32_t>(start), static_cast<uint32_t>(end)},
                                       plan.compute_rows, prefix);
        const uint32_t count = ids.end - ids.begin;
        if (expert == 0 && rows % plan.compute_rows == 0) regular_tiles = count;
        if (rows != regular_tiles * plan.compute_rows) regular_tiles = 0;
        prefix = ids.end;
        if (prefix > plan.tile_capacity) AscendC::Trap();
        AscendC::WriteGmByPassDCache(storage_ + WaveWord(layout_.expert_ends + expert), prefix + 1);
        start = end;
      }
      AscendC::WriteGmByPassDCache(storage_, regular_tiles + 1);
    } else {
      uint32_t ready;
      do {
        ready = AscendC::ReadGmByPassDCache(storage_);
      } while (ready == 0);
      regular_tiles = ready - 1;
    }
    tiles_per_expert_ = regular_tiles;
    tiles = ExpertTiles(experts - 1).end;
  }

  __aicore__ inline RowRange ExpertRows(uint32_t expert) const {
    if (tiles_per_expert_ != 0) {
      const uint32_t stride = tiles_per_expert_ * plan.compute_rows;
      return {expert * stride, (expert + 1) * stride};
    }
    return {expert == 0 ? 0U : static_cast<uint32_t>(group_list_[expert - 1]),
            static_cast<uint32_t>(group_list_[expert])};
  }

  __aicore__ inline PartitionRange ExpertTiles(uint32_t expert) const {
    if (tiles_per_expert_ != 0) return {expert * tiles_per_expert_, (expert + 1) * tiles_per_expert_};
    return {expert == 0 ? 0U : ExpertEnd(expert - 1), ExpertEnd(expert)};
  }

  __aicore__ inline TokenTile Tile(uint32_t id) const {
    if (tiles_per_expert_ != 0) {
      const uint32_t expert = id / tiles_per_expert_;
      return {expert, expert * tiles_per_expert_ * plan.compute_rows,
              {id * plan.compute_rows, (id + 1) * plan.compute_rows}};
    }
    uint32_t expert = 0;
    auto ids = ExpertTiles(expert);
    while (id >= ids.end && expert + 1 < experts) ids = ExpertTiles(++expert);
    const auto rows = ExpertRows(expert);
    return {expert, rows.begin, RowPartition(rows, plan.compute_rows, id - ids.begin)};
  }

  __aicore__ inline uint32_t Read(uint32_t tile, TileEvent event) const {
    return AscendC::ReadGmByPassDCache(Event(tile, event));
  }

#ifndef __DAV_CUBE__
#if HMC_INDEXED_FETCH_ADD
  __aicore__ inline uint32_t Credit(uint32_t tile, TileEvent event, uint32_t amount = 1) const {
    return AscendC::AtomicAdd<int32_t>(
        reinterpret_cast<__gm__ int32_t *>(Event(tile, event)), static_cast<int32_t>(amount));
  }

  __aicore__ inline void MarkQuantInputReady(uint32_t tile, QuantInput input) const {
    // Only the credit that reaches the completion threshold adds this bit.
    AscendC::AtomicAdd<uint32_t>(ReadyBitmap(input) + tile / 32, 1U << (tile % 32));
  }

  __aicore__ inline uint32_t ReadyQuantInputs(uint32_t head, uint32_t width, QuantInput input) const {
    const auto word = ReadyBitmap(input) + head / 32;
    const uint32_t shift = head % 32;
    const uint32_t first = AscendC::ReadGmByPassDCache(word);
    const uint32_t second = shift + width > 32 ? AscendC::ReadGmByPassDCache(word + 1) : 0;
    return ReadyBitmapWindow(first, second, shift, width);
  }
#else
  __aicore__ inline void Credit(uint32_t tile, TileEvent event, uint32_t amount = 1) const {
    MulticoreRuntime::Arch22::AddWaveCredit(Event(tile, event), amount);
  }

  __aicore__ inline void PushReady(uint32_t tile) const {
    const auto rows = Tile(tile).rows;
    AscendC::WriteGmByPassDCache(Event(tile, TileEvent::GET_ROWS), rows.end - rows.begin);
  }

  uint32_t first_columns = 0;
  __aicore__ inline uint32_t ReadyQuantInputs(uint32_t head, uint32_t width, QuantInput input) const {
    const bool received = input == QuantInput::DISPATCH;
    const auto event = received ? TileEvent::GET_ROWS : TileEvent::FIRST_GMM;
    for (uint32_t i = 0; i < width; ++i) {
      const uint32_t credit = Read(head + i, event);
      if (!credit) continue;
      const auto rows = Tile(head + i).rows;
      const auto count = rows.end - rows.begin;
      const auto required = received ? count : PartitionCount(count, plan.base_m) * first_columns;
      if (credit == required) return 1U << i;
    }
    return 0;
  }
#endif
#endif

  __aicore__ inline void Publish(uint32_t index, const WavePacket &packet) const {
    auto dst = Packet(index);
    uint32_t header = WaveHeader(packet.stage, packet.size);
    if (packet.size != UINT32_MAX) {
      const uint32_t packed = PackedWave(packet);
      if (packed != 0) {
        header = packed;
      } else {
        for (uint32_t i = 0; i < packet.size; ++i)
          AscendC::WriteGmByPassDCache(dst->groups + i, packet.groups[i] + 1);
      }
    }
    AscendC::WriteGmByPassDCache(&dst->header, header);
  }

  __aicore__ inline bool WavePublished(uint32_t index) const {
    return AscendC::ReadGmByPassDCache(&Packet(index)->header) != 0;
  }

  __aicore__ inline WavePacket ReadWave(uint32_t index, bool wait = true) const {
    auto src = Packet(index);
    uint32_t header;
    do {
      header = AscendC::ReadGmByPassDCache(&src->header);
    } while (header == 0 && wait);
    if (header == 0) return {};
    if (header == UINT32_MAX) return {0, {}, UINT32_MAX};
    if (header & MX_TOKEN_WAVE_PACKED) return UnpackWave(header);
    WavePacket packet{header >> 2, {}, header & 3};
    for (uint32_t i = 0; i < packet.size; ++i) {
      uint32_t group;
      do {
        group = AscendC::ReadGmByPassDCache(src->groups + i);
      } while (group == 0);
      packet.groups[i] = group - 1;
    }
    return packet;
  }

  __aicore__ inline __gm__ uint32_t *FixRing(uint32_t stage, uint32_t lane) const {
    return storage_ + WaveRecord(layout_.fix_rings + (stage * cubes_ + lane) * MX_TOKEN_WAVE_FIX_SLOTS);
  }

  const TokenWavePlan &plan;
  const uint32_t experts;
  uint32_t tiles = 0;

 private:
  __aicore__ inline uint32_t ExpertEnd(uint32_t expert) const {
    const auto word = storage_ + WaveWord(layout_.expert_ends + expert);
    uint32_t end;
    do {
      end = AscendC::ReadGmByPassDCache(word);
    } while (end == 0);
    return end - 1;
  }

  __aicore__ inline __gm__ uint32_t *Event(uint32_t tile, TileEvent event) const {
    return storage_ + WaveWord(layout_.tile_events + tile * MX_TOKEN_WAVE_TILE_EVENTS + static_cast<uint32_t>(event));
  }

  __aicore__ inline __gm__ uint32_t *ReadyBitmap(QuantInput input) const {
    return storage_ + layout_.ready_bitmaps + static_cast<uint32_t>(input) * ReadyBitmapWords(plan.tile_capacity);
  }

  __aicore__ inline __gm__ WaveSlot *Packet(uint32_t index) const {
    const auto offset = layout_.waves + index * (MX_TOKEN_WAVE_GROUPS + 1);
    return reinterpret_cast<__gm__ WaveSlot *>(storage_ + WaveRecord(offset));
  }

  __gm__ uint32_t *storage_;
  __gm__ int64_t *group_list_;
  TokenWaveStorage layout_;
  uint32_t cubes_;
  // The publisher derives this stride from the current routes. Zero uses the expert prefix.
  uint32_t tiles_per_expert_ = 0;
};

// Each AIC has one SPSC ring for each of its two vector consumers. GM carries
// the tile ID. Only the FIX flag authorizes the consumer to credit the write.
class TokenWaveFixRing {
 public:
  __aicore__ inline TokenWaveFixRing(TokenWaveState &state, WaveStage stage, uint32_t lane,
                                    MulticoreRuntime::CycleTraceRecorder *trace = nullptr, uint32_t columns = 0,
                                    bool sparse_trace = false)
      : state_(state), slots_(state.FixRing(static_cast<uint32_t>(stage), lane)), stage_(stage),
        trace_(trace), columns_(columns), sparse_trace_(sparse_trace) {}

#ifdef __DAV_CUBE__
  __aicore__ inline void Submit(uint32_t tile) {
    WaitForFreeSlot();
#if HMC_INDEXED_FETCH_ADD
    const uint16_t target = stage_ == WaveStage::LAST_GMM ? 16 : 0;
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(target | (8 + cursor_.slot));
#else
    // The dense projection drains FIX before returning to its producer.
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
    AscendC::WriteGmByPassDCache(slots_ + cursor_.slot, cursor_.Encode(tile + 1));
    cursor_.Advance();
  }

  __aicore__ inline void Finish() {
    WaitForFreeSlot();
    AscendC::WriteGmByPassDCache(slots_ + cursor_.slot, cursor_.Encode(Cursor::kEnd));
  }
#else
  __aicore__ inline void CreditProducer(uint32_t message) {
    const bool first = stage_ == WaveStage::FIRST_GMM;
    const auto tile = message - 1;
    const auto event = first ? TileEvent::FIRST_GMM : TileEvent::LAST_GMM;
#if HMC_INDEXED_FETCH_ADD
    AscendC::CrossCoreWaitFlag<4, PIPE_S>(8 + cursor_.slot);
    const uint64_t start = trace_ != nullptr && !sparse_trace_ ? trace_->Stamp() : 0;
    const auto done = state_.Credit(tile, event) + 1;
    if ((!first && trace_ == nullptr) || (done != columns_ && done != 2 * columns_)) return;
    const uint64_t last_credit = !first && trace_ != nullptr && start != 0 ? trace_->Stamp() : 0;
    const auto rows = state_.Tile(tile).rows;
    if (done != PartitionCount(rows.end - rows.begin, state_.plan.base_m) * columns_) return;
    if (first) state_.MarkQuantInputReady(tile, QuantInput::FIRST_GMM);
    if (trace_ != nullptr) RecordFix(tile, first, start, last_credit);
#else
    state_.Credit(tile, event);
#endif
  }

  __aicore__ inline bool Poll() {
    if (finished_) return false;
    const uint32_t message = cursor_.Decode(AscendC::ReadGmByPassDCache(slots_ + cursor_.slot));
    if (message == 0) return false;
    if (message == Cursor::kEnd) {
      finished_ = true;
    } else {
      CreditProducer(message);
    }
    AscendC::WriteGmByPassDCache(slots_ + cursor_.slot, cursor_.Release());
    cursor_.Advance();
    return true;
  }

  __aicore__ inline bool Finished() const { return finished_; }

  __aicore__ inline void Drain() {
    while (!Finished()) Poll();
  }
#endif

 private:
#ifdef __DAV_CUBE__
  __aicore__ inline void WaitForFreeSlot() {
    while (AscendC::ReadGmByPassDCache(slots_ + cursor_.slot) != cursor_.phase) {}
  }
#elif HMC_INDEXED_FETCH_ADD
  __aicore__ inline void RecordFix(uint32_t tile, bool first, uint64_t start, uint64_t last_credit) {
    const uint32_t task = first ? state_.plan.first_gmm_task : state_.plan.last_gmm_task;
    const uint64_t end = last_credit != 0 ? last_credit : trace_->Stamp();
    if (sparse_trace_) {
      trace_->RecordSparse(CYCLE_TRACE_TILE_FIX, task, tile, UINT32_MAX, end, end);
    } else {
      // Leave the slot release independent of the recorder's PIPE_ALL flush.
      trace_->RecordSparse(CYCLE_TRACE_TILE_FIX_TRIGGER, task, tile, UINT32_MAX, start, end);
    }
  }
#endif
  // Only the asynchronous FIX producer reuses a flag independently of its GM payload.
  using Cursor = WaveFixCursor<HMC_INDEXED_FETCH_ADD != 0>;
  TokenWaveState &state_;
  __gm__ uint32_t *slots_;
  WaveStage stage_;
  MulticoreRuntime::CycleTraceRecorder *trace_;
  uint32_t columns_;
  bool sparse_trace_;
  Cursor cursor_{};
  bool finished_ = false;
};

}  // namespace MulticoreMx
#endif
