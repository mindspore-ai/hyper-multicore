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
#ifndef MULTICORE_MEGA_MOE_MX_TOKEN_WAVE_H
#define MULTICORE_MEGA_MOE_MX_TOKEN_WAVE_H

#include <cstdint>

#if defined(__CCE_AICORE__)
#define MX_WAVE_INLINE __aicore__ inline
#else
#define MX_WAVE_INLINE constexpr
#endif

namespace MulticoreMx {

constexpr uint32_t MX_TOKEN_WAVE_MAGIC = 0x4D585756;  // MXWV
constexpr uint32_t MX_TOKEN_WAVE_VERSION = 8;
constexpr uint32_t MX_TOKEN_WAVE_GROUPS = 3;
constexpr uint32_t MX_TOKEN_WAVE_FIX_SLOTS = 4;
constexpr uint32_t MX_TOKEN_WAVE_PACKED = 1U << 31;

// A FIX flag authorizes one completed store. Match its tile ID to the current
// lap of the ring, even if a polling load still sees the preceding message.
template <bool Tagged>
struct WaveFixCursor {
  static constexpr uint32_t kPhaseBit = Tagged ? 1U << 31 : 0;
  static constexpr uint32_t kEnd = UINT32_MAX ^ kPhaseBit;
  uint32_t slot = 0;
  uint32_t phase = 0;

  MX_WAVE_INLINE uint32_t Encode(uint32_t payload) const { return phase | payload; }
  MX_WAVE_INLINE uint32_t Decode(uint32_t word) const {
    const uint32_t payload = word ^ phase;
    return payload & kPhaseBit ? 0 : payload;
  }
  MX_WAVE_INLINE uint32_t Release() const { return phase ^ kPhaseBit; }
  MX_WAVE_INLINE void Advance() {
    slot = (slot + 1) % MX_TOKEN_WAVE_FIX_SLOTS;
    if (slot == 0) phase ^= kPhaseBit;
  }
};

struct TokenWavePlan {
  uint32_t magic;
  uint32_t version;
  uint32_t compute_rows;
  uint32_t base_m;
  uint32_t tile_capacity;
  uint32_t dispatch_task;
  uint32_t quant_task;
  uint32_t first_gmm_task;
  uint32_t activation_task;
  uint32_t last_gmm_task;
  uint32_t dw2_task;
  uint32_t dw1_task;
  uint32_t dispatch_split;
  uint32_t dispatch_size_slot;
  uint32_t dispatch_fragments;
  uint32_t dispatch_routes;
  uint32_t restore_activation_task;
  uint32_t restore_input_dispatch;
  uint32_t restore_input_quant;
};
static_assert(sizeof(TokenWavePlan) == 19 * sizeof(uint32_t));

MX_WAVE_INLINE bool IsTokenWavePlanValid(const TokenWavePlan &plan) {
  return plan.magic == MX_TOKEN_WAVE_MAGIC && plan.version == MX_TOKEN_WAVE_VERSION &&
         plan.tile_capacity < WaveFixCursor<true>::kEnd &&
         plan.base_m == 256 && (plan.compute_rows == 256 || plan.compute_rows == 512);
}

// A sender's view of the destination expert in row space and in the
// receiver's dense Tile ID space. Both prefixes reset at each peer.
struct WaveDestination {
  uint32_t row_begin;
  uint32_t tile_begin;
};
static_assert(sizeof(WaveDestination) == 2 * sizeof(uint32_t));

struct WaveDispatchRoute {
  uint32_t route;
  uint32_t first_fragment;
  uint32_t step;
};

struct WaveDispatchCursor {
  uint32_t next_fragment;
  uint32_t limit;
  uint32_t elements;
};

static_assert(sizeof(WaveDispatchRoute) == 3 * sizeof(uint32_t));
static_assert(sizeof(WaveDispatchCursor) == 3 * sizeof(uint32_t));

// A worker's table holds the original queue position of Combine and cumulative route offsets by expert.
MX_WAVE_INLINE uint64_t WaveDispatchQueueWords(uint32_t experts, uint32_t cubes) {
  return (static_cast<uint64_t>(experts) + 2) * cubes;
}

MX_WAVE_INLINE uint32_t WaveDispatchCursorCount(uint32_t ep, uint32_t cubes) {
  const uint32_t remote = ep - 1;
  return remote / cubes + (remote % cubes != 0) + 1;
}

struct RowRange {
  uint32_t begin;
  uint32_t end;
};

struct PartitionRange {
  uint32_t begin;
  uint32_t end;
};

enum class WaveStage : uint32_t { FIRST_GMM, LAST_GMM, DW2, DW1 };

struct WavePacket {
  uint32_t stage;
  uint32_t groups[MX_TOKEN_WAVE_GROUPS];
  uint32_t size;
};

struct WaveSlot {
  // Large IDs use separate nonzero words. Small IDs are carried in header.
  uint32_t groups[MX_TOKEN_WAVE_GROUPS];
  uint32_t header;
};

MX_WAVE_INLINE uint32_t WaveHeader(uint32_t stage, uint32_t size) {
  return size == UINT32_MAX ? size : (stage << 2) | size;
}

MX_WAVE_INLINE uint32_t PackedWave(const WavePacket &wave) {
  uint32_t header = MX_TOKEN_WAVE_PACKED | (wave.stage << 24);
  for (uint32_t i = 0; i < wave.size; ++i) {
    if (wave.groups[i] >= UINT8_MAX) return 0;
    header |= (wave.groups[i] + 1) << (8 * i);
  }
  return header;
}

MX_WAVE_INLINE WavePacket UnpackWave(uint32_t header) {
  WavePacket wave{(header >> 24) & 3U, {}, 0};
  for (uint32_t ids = header & 0xffffffU; ids != 0; ids >>= 8)
    wave.groups[wave.size++] = (ids & 0xffU) - 1;
  return wave;
}

// Match the active column order after assigning the expert's row blocks to Cube lanes.
MX_WAVE_INLINE uint32_t WaveColumn(uint32_t column, uint32_t row_block, uint32_t columns, uint32_t cores) {
  const uint32_t shift = (row_block * columns) % cores;
  return (column + (shift < columns ? shift : 0)) % columns;
}

enum class TileEvent : uint32_t { GET_ROWS, QUANT, FIRST_GMM, ACTIVATION, LAST_GMM };
constexpr uint32_t MX_TOKEN_WAVE_TILE_EVENTS = 5;
enum class QuantInput : uint32_t { DISPATCH, FIRST_GMM };

struct WaveReadyCursor {
  static constexpr uint32_t width = 32;
  uint32_t head = 0;
  uint32_t issued = 0;

  MX_WAVE_INLINE bool IsIssued(uint32_t offset) const { return (issued & (1U << offset)) != 0; }
  MX_WAVE_INLINE void Mark(uint32_t offset) { issued |= 1U << offset; }
  MX_WAVE_INLINE void Advance() {
    while (issued & 1U) {
      issued >>= 1;
      ++head;
    }
  }
};

struct TokenWaveStorage {
  uint32_t expert_ends;
  uint32_t tile_events;
  uint32_t waves;
  uint32_t fix_rings;
  uint32_t ready_bitmaps;
  uint32_t dispatch_cursors;
  uint32_t dispatch_cursor_stride;
  uint32_t words;
};

MX_WAVE_INLINE uint32_t ReadyBitmapWords(uint32_t tiles) {
  return tiles / 32 + (tiles % 32 != 0);
}

MX_WAVE_INLINE uint32_t AlignWaveCacheLine(uint32_t words) {
  constexpr uint32_t line_words = 64 / sizeof(uint32_t);
  return (words + line_words - 1) / line_words * line_words;
}

MX_WAVE_INLINE uint32_t ReadyBitmapWindow(uint32_t first, uint32_t second, uint32_t shift, uint32_t width) {
  const uint32_t bits = (first >> shift) | (shift == 0 ? 0 : second << (32 - shift));
  return bits & (UINT32_MAX >> (32 - width));
}

MX_WAVE_INLINE TokenWaveStorage WaveStorage(uint32_t tiles, uint32_t experts, uint32_t cubes, uint32_t ep) {
  // Word zero publishes the equal-expert tile stride + 1 after initialization.
  TokenWaveStorage storage{};
  storage.expert_ends = 1;
  storage.tile_events = storage.expert_ends + experts;
  storage.waves = storage.tile_events + tiles * MX_TOKEN_WAVE_TILE_EVENTS;
  const uint32_t groups = 2 * (tiles + experts);
  storage.fix_rings = storage.waves + (groups + 1) * (sizeof(WaveSlot) / sizeof(uint32_t));
  storage.ready_bitmaps = storage.fix_rings + 2 * cubes * MX_TOKEN_WAVE_FIX_SLOTS;
  // AIV scalar write-back must never touch another lane's cursors or the ready bitmaps.
  storage.dispatch_cursors = AlignWaveCacheLine(storage.ready_bitmaps + 2 * ReadyBitmapWords(tiles));
  storage.dispatch_cursor_stride = AlignWaveCacheLine(WaveDispatchCursorCount(ep, cubes) *
      (sizeof(WaveDispatchCursor) / sizeof(uint32_t)));
  storage.words = storage.dispatch_cursors + storage.dispatch_cursor_stride * cubes;
  return storage;
}

MX_WAVE_INLINE uint32_t PartitionCount(uint32_t rows, uint32_t split) {
  return rows / split + (rows % split != 0);
}

// Cumulative expert rows define the packing order. Empty experts consume no
// IDs, and the next expert starts after this expert's last tile.
MX_WAVE_INLINE PartitionRange ExpertTileIds(RowRange expert, uint32_t split, uint32_t first_tile) {
  return {first_tile, first_tile + PartitionCount(expert.end - expert.begin, split)};
}

// The partition origin is the peer start for transfers and the expert
// start for compute. Short and empty slots preserve their original origin.
MX_WAVE_INLINE RowRange RowPartition(RowRange rows, uint32_t split, uint32_t slot) {
  if (slot >= PartitionCount(rows.end - rows.begin, split)) {
    return {rows.end, rows.end};
  }
  const uint32_t begin = rows.begin + slot * split;
  const uint32_t remaining = rows.end - begin;
  return {begin, begin + (remaining < split ? remaining : split)};
}

// Return a half-open range of partition indices intersecting the payload.
MX_WAVE_INLINE PartitionRange IntersectingPartitions(RowRange rows, uint32_t split, RowRange payload) {
  const uint32_t begin = rows.begin > payload.begin ? rows.begin : payload.begin;
  const uint32_t end = rows.end < payload.end ? rows.end : payload.end;
  if (begin >= end) {
    return {0, 0};
  }
  return {(begin - rows.begin) / split, PartitionCount(end - rows.begin, split)};
}

MX_WAVE_INLINE uint32_t IntersectingRows(RowRange left, RowRange right) {
  const uint32_t begin = left.begin > right.begin ? left.begin : right.begin;
  const uint32_t end = left.end < right.end ? left.end : right.end;
  return begin < end ? end - begin : 0;
}

}  // namespace MulticoreMx

#undef MX_WAVE_INLINE
#endif
