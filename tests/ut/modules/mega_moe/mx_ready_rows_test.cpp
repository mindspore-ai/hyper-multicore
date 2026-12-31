// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

#include "common/mega_moe/contracts/mx_gmm_descriptor.h"
#include "common/mega_moe/contracts/mx_ready_rows.h"

namespace {
namespace mx = MulticoreMx;
namespace rows = MulticoreMx::ReadyRows;

void CheckBounds() {
  rows::Interval edge{};
  assert(rows::Decode(edge, 24, 16, 32, 3, 7, 8, 9, 112, 96));
  assert(edge.source == 3 && edge.destination == 2 && edge.rows == 4);
  assert(!rows::Decode(edge, 24, 16, 32, 3, 7, 8, 9, 111, 96));
  assert(!rows::Decode(edge, 24, 16, 32, 3, 7, 8, 9, 112, 95));
  assert(!rows::Decode(edge, 24, 16, 32, 3, 7, 8, 6, 112, 96));
  assert(!rows::Decode(edge, 24, 16, 32, 3, 6, 8, 9, 112, 96));
  assert(!rows::Decode(edge, 24, 16, 32, 4, 7, 8, 9, 112, 96));
  assert(!rows::Decode(edge, -8, 16, 32, 3, 7, 8, 9, 112, 96));
  assert(!rows::Decode(edge, 24, 15, 32, 3, 7, 8, 9, 112, 96));
  assert(!rows::Decode(edge, 24, 16, 31, 3, 7, 8, 9, 112, 96));
  assert(!rows::Decode(edge, 24, 16, 0, 3, 7, 8, 9, 112, 96));
}

// The last row starts a new counter group. An unexpanded slot still
// reserves the entire wave budget when calculating the bucket stride.
void CheckLastRow(uint32_t count, uint32_t waves, uint32_t wave) {
  constexpr uint32_t end = 81920, base = 512, slot = 12;
  rows::Interval edge{end - count, end, end - 2, 7, 2};
  rows::Run run{};
  const bool hit = rows::Intersect(run, edge, slot, 31, wave, waves, 32, base);
  assert(hit);
  const uint32_t tail = base + (end - 1) / 256 + slot * waves + wave;
  assert(run.bucket + run.Group() + 1 == tail);
  auto pending = [tail](uint32_t i) { return i == tail ? 13U : 14U; };
  assert(rows::Prefix(run, pending, 8, 14) == 1);
  ++run.source;
  assert(rows::Prefix(run, pending, 8, 14) == 0);
  assert(rows::Prefix(run, [](uint32_t) { return 14U; }, 8, 14) == 1);
}

void Drain(rows::Run run, uint32_t columns, const std::vector<uint32_t>& word,
           std::vector<uint32_t>& pending, std::vector<uint32_t>& visits) {
  const auto count = [&](uint32_t index) { return pending.at(index); };
  while (run.source < run.end) {
    const uint32_t first = word.at(run.source);
    assert(first == run.bucket + run.Group());
    // Even a later completed group cannot release an incomplete earlier group.
    pending[first] = columns - 1;
    assert(rows::Prefix(run, count, 2, columns) == 0);
    pending[first] = columns;
    const uint32_t ready = rows::Prefix(run, count, 2, columns);
    assert(ready && run.source + ready <= run.end);
    for (uint32_t row = run.source; row < run.source + ready; ++row) {
      assert(word[row] == first || word[row] == first + 1);
      ++visits[row];
      assert(visits[row] == 1);
    }
    run.source += ready;
    run.destination += ready;
    if (run.source < run.end) assert(word[run.source] == first + 2);
  }
}

// Produce from the GMM's own wave resolver. Derive the expected row pitch
// independently of the sender so a disagreement cannot pass by construction.
void CheckWaves(uint32_t cubes, uint32_t waves, uint32_t hidden) {
  const uint32_t cuts[] = {0, 0, 1, 258, 258, 6274, 31197, 31197};
  const uint32_t base = rows::First(77);
  const uint32_t slots = sizeof(cuts) / sizeof(cuts[0]) - 1;
  const uint32_t size = cuts[slots];
  std::vector<uint32_t> word(size), visits(size);
  std::vector<uint32_t> credits(base + slots * waves + (size + 255) / 256);
  for (uint32_t slot = 0; slot < slots; ++slot) {
    const uint32_t first = cuts[slot], last = cuts[slot + 1];
    for (uint32_t wave = 0; wave < waves; ++wave) {
      mx::MxGmmDescriptor r{};
      r.n = hidden;
      r.version = mx::MX_GMM_WAVE_VERSION;
      r.flags = ((wave + 1) << mx::MX_GMM_WAVE_INDEX_SHIFT) | (waves << mx::MX_GMM_WAVE_COUNT_SHIFT);
      assert(mx::ResolveMxGmmGroup(r, first, last, cubes, mx::MxGmmPartition::INDEXED_WAVES));
      if (!r.m) continue;
      const uint32_t start = r.y_offset / (2 * hidden);
      const uint32_t tiles = (r.m + 255) / 256;
      const uint32_t pitch = ((r.m + tiles - 1) / tiles + 15) / 16 * 16;
      const uint32_t bucket = rows::Bucket(base, start, slot, wave, waves, 256);
      for (uint32_t i = 0; i < tiles; ++i) {
        assert(!credits.at(bucket + i));
        credits[bucket + i] = hidden / 256;
      }
      for (uint32_t i = 0; i < r.m; ++i) word.at(start + i) = bucket + i / pitch;
    }
    // Two peers split a row group. Visit the later peer and later waves first.
    const uint32_t middle = first + (last - first) / 3;
    for (uint32_t peer : {1, 0}) {
      const uint32_t lo = peer ? middle : first, hi = peer ? last : middle;
      rows::Interval edge{first, last, lo, 7, hi - lo};
      for (uint32_t i = waves; i > 0; --i) {
        rows::Run run{};
        if (!rows::Intersect(run, edge, slot, peer, i - 1, waves, cubes, base)) continue;
        assert(run.peer == peer && run.source >= lo && run.end <= hi && run.destination == run.source - lo + 7);
        Drain(run, hidden / 256, word, credits, visits);
      }
    }
  }
  assert(std::count(visits.begin(), visits.end(), 1U) == size);
}
}  // namespace

int main() {
  CheckBounds();
  CheckLastRow(4097, 4, 0);
  CheckLastRow(8193, 2, 1);
  CheckLastRow(16385, 4, 3);
  assert(rows::First(17) == 32 && rows::First(18) == 64);
  for (uint32_t waves : {2, 4, 8}) {
    CheckWaves(16, waves, 2048);
    CheckWaves(24, waves, 1536);
    CheckWaves(32, waves, 3584);
  }
}
