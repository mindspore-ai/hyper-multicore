// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_MX_READY_ROWS_H_
#define HYPER_MULTICORE_MX_READY_ROWS_H_
#include "mx_row_wave.h"

namespace MulticoreMx::ReadyRows {
// The seven route joins end before this cache-line-aligned, zero-initialized
// counter range. Host scheduling proves that it fits without adding storage.
HMC_MOE_INLINE uint32_t First(uint32_t route_event) {
  constexpr uint32_t joins = 7;
  constexpr uint32_t atomic_words = 8;
  constexpr uint32_t line_words = 32;
  return (route_event + joins + atomic_words + line_words - 1) / line_words * line_words;
}

// Allocate a counter per balanced row group. One additional word for
// each preceding wave covers non-aligned starts and partial final tiles.
HMC_MOE_INLINE uint32_t Bucket(uint32_t base, uint32_t begin, uint32_t slot, uint32_t wave,
                               uint32_t waves, uint32_t tile_m) {
  return base + begin / tile_m + slot * waves + wave;
}

// Mirrors Blaze BaseMBalance for non-transposed A. The actual producer
// checks its balanced height before publishing the first completed group.
HMC_MOE_INLINE uint32_t Height(uint32_t rows, uint32_t tile_m) {
  if (!rows) return 0;
  const uint32_t groups = (rows - 1) / tile_m + 1;
  const uint32_t mean = (rows - 1) / groups + 1;
  return (mean + 15U) & ~15U;
}
// Offsets in the transport table are BF16 elements. A single expert's
// interval must lie inside both buffers and the live prefix of its slot.
struct Interval {
  uint32_t first;
  uint32_t last;
  uint32_t source;
  uint32_t destination;
  uint32_t rows;
};

HMC_MOE_INLINE bool Fits(int64_t offset, uint32_t words, uint32_t hidden, uint64_t bytes) {
  return offset >= 0 && offset % hidden == 0 && static_cast<uint64_t>(offset) + words <= bytes / sizeof(uint16_t);
}

HMC_MOE_INLINE bool Decode(Interval& slice, int64_t src, int64_t dst, int32_t words, int64_t first,
                           int64_t last, uint32_t hidden, uint32_t bound, uint64_t src_bytes, uint64_t dst_bytes) {
  if (!hidden || words <= 0 || words % hidden || first < 0 || last <= first || last > bound) return false;
  if (!Fits(src, words, hidden, src_bytes) || !Fits(dst, words, hidden, dst_bytes)) return false;
  const uint32_t rows = words / hidden;
  if (src / hidden < first || src / hidden + rows > last || dst / hidden > UINT32_MAX - rows) return false;
  slice = {static_cast<uint32_t>(first), static_cast<uint32_t>(last), static_cast<uint32_t>(src / hidden),
           static_cast<uint32_t>(dst / hidden), rows};
  return true;
}

// A transfer may start halfway through a group or cross multiple waves.
// Store the intersection with each non-empty wave as a separate cursor.
struct Run {
  uint32_t source;
  uint32_t destination;
  uint32_t end;
  uint32_t wave_start;
  uint32_t height;
  uint32_t bucket;
  uint32_t peer;

  HMC_MOE_INLINE uint32_t Group() const { return (source - wave_start) / height; }

  HMC_MOE_INLINE uint32_t Limit(uint32_t next_group) const {
    const uint64_t until = wave_start + static_cast<uint64_t>(next_group) * height;
    return until > end ? end : static_cast<uint32_t>(until);
  }
};

// Each row counter covers all N tiles of a balanced row group. Only examine
// consecutive complete groups, up to the requested budget, without waiting.
template <typename Counter>
HMC_MOE_INLINE uint32_t Prefix(const Run& run, Counter counter, uint32_t budget, uint32_t columns) {
  uint32_t until = run.source;
  uint32_t group = run.Group();
  for (uint32_t i = 0; i < budget && until < run.end; ++i) {
    if (counter(run.bucket + group) != columns) break;
    until = run.Limit(++group);
  }
  return until - run.source;
}

HMC_MOE_INLINE bool Intersect(Run& run, const Interval& slice, uint32_t slot, uint32_t peer, uint32_t wave,
                              uint32_t waves, uint32_t cubes, uint32_t base) {
  uint64_t begin, end;
  MxRowWaveSlice(slice.last - slice.first, wave, waves, cubes, begin, end);
  const uint32_t low = slice.first + begin;
  const uint32_t high = slice.first + end;
  const uint32_t lo = slice.source > low ? slice.source : low;
  const uint32_t hi = slice.source + slice.rows < high ? slice.source + slice.rows : high;
  if (lo >= hi) return false;
  run = {lo, slice.destination + (lo - slice.source), hi, low, Height(high - low, MX_WAVE_TILE),
         Bucket(base, low, slot, wave, waves, MX_WAVE_TILE), peer};
  return true;
}
}  // namespace MulticoreMx::ReadyRows
#endif  // HYPER_MULTICORE_MX_READY_ROWS_H_
