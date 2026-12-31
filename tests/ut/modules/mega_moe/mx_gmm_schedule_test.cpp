// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "common/mega_moe/contracts/mx_gmm_schedule.h"

namespace {
namespace mx = MulticoreMx;
using Policy = mx::MxGmmSchedule;

uint32_t Flags(Policy policy, uint32_t argument) {
  return mx::MX_GMM_DYNAMIC_GROUP | (static_cast<uint32_t>(policy) << mx::MX_GMM_SCHEDULE_SHIFT) |
         (argument << mx::MX_GMM_ARGUMENT_SHIFT);
}

void CheckModes() {
  mx::MxGmmDescriptor r{};
  r.version = mx::MX_GMM_WAVE_VERSION;
  r.n = 1536;
  r.base_m = r.base_n = 256;
  r.flags = Flags(Policy::DOWN_PUBLISH, 224) | mx::MX_GMM_WAVE_SECOND;
  assert(mx::IsMxGmmModeValid(r, true));
  assert(!mx::IsMxGmmModeValid(r, false));
  assert(mx::DecodeMxGmmWaveIndex(r.flags) == 1);
  assert(mx::DecodeMxGmmWaveCount(r.flags) == 2);
  r.n -= 128;
  assert(!mx::IsMxGmmModeValid(r, true));
  r.flags = Flags(Policy::UP_CLAIM, 57) | mx::MX_GMM_WAVE_FIRST;
  assert(mx::IsMxGmmModeValid(r, true));
  r.layout = static_cast<uint32_t>(mx::MxLayout::NT);
  assert(!mx::IsMxGmmModeValid(r, true));
  r.version = mx::MX_GMM_VERSION;
  for (Policy policy : {Policy::NT_FIRST, Policy::NT_SECOND}) {
    r.flags = Flags(policy, 7);
    assert(mx::IsMxGmmModeValid(r, true));
    assert(!mx::IsMxGmmModeValid(r, false));
    r.flags |= mx::MX_GMM_WAVE_FIRST;
    assert(!mx::IsMxGmmModeValid(r, true));
  }
  r.layout = static_cast<uint32_t>(mx::MxLayout::TN);
  r.flags = Flags(Policy::TN_CLAIM, 45) | mx::MX_GMM_PREZEROED_OUTPUT;
  assert(!mx::IsMxGmmModeValid(r, true));
  r.output_dtype = static_cast<uint32_t>(mx::MxOutput::FP32);
  assert(mx::IsMxGmmModeValid(r, true));
  r.flags = Flags(Policy::TN_CLAIM, 45);
  assert(!mx::IsMxGmmModeValid(r, true));
  for (uint32_t flags : {Flags(Policy::DEFAULT, 10), Flags(static_cast<Policy>(6), 1), Flags(Policy::TN_CLAIM, 0)}) {
    r.flags = flags | mx::MX_GMM_PREZEROED_OUTPUT;
    assert(!mx::IsMxGmmModeValid(r, true));
  }
}

void CheckTickets(uint32_t cores, uint32_t blocks, uint32_t pairs) {
  std::vector<uint32_t> hits(blocks);
  // One last unsuccessful claim on every Cube. Its ticket must not alias a valid tile.
  for (uint32_t ticket = 0; ticket < blocks - pairs + cores; ++ticket) {
    uint32_t second = 0;
    const auto first = mx::MxClaimBlock(ticket, pairs, cores, second);
    if (ticket >= blocks - pairs) {
      assert(first >= blocks && !second);
      continue;
    }
    assert(first < blocks);
    ++hits[first];
    if (ticket < pairs) {
      assert(second == first + cores && second < blocks);
      ++hits[second];
    } else {
      assert(!second);
    }
  }
  assert(std::count(hits.begin(), hits.end(), 1U) == blocks);
}

void CheckNt(uint32_t cores, uint32_t da, uint32_t dx) {
  const uint32_t ends[] = {0, 1, 257, 257, 270, 6000, 6244, 6244};
  std::vector<uint32_t> load(cores);
  mx::MxGmmDescriptor r{};
  r.base_m = 128;
  r.base_n = 256;
  r.cube_count = cores;
  uint32_t prefix = 0;
  uint32_t start = 0;
  for (auto end : ends) {
    r.m = end - start;
    start = end;
    for (auto policy : {Policy::NT_FIRST, Policy::NT_SECOND}) {
      r.n = policy == Policy::NT_FIRST ? da : dx;
      const auto peer = policy == Policy::NT_FIRST ? dx : da;
      r.flags = Flags(policy, (peer + 255) / 256);
      const uint32_t tiles = ((r.m + 127) / 128) * ((r.n + 255) / 256);
      for (uint32_t lane = 0; lane < cores; ++lane) {
        r.cube_index = lane;
        const auto first = mx::MxNtLane(r, ends);
        assert(first < cores && (first + prefix) % cores == lane);
        for (uint32_t tile = first; tile < tiles; tile += cores) ++load[lane];
      }
      prefix += tiles;
    }
    r.group_list_offset += sizeof(int64_t);
  }
  const auto span = std::minmax_element(load.begin(), load.end());
  assert(*span.second - *span.first <= 1);
}

// Two descriptors with the same flags describe different intervals on the
// two workers. In particular, 681 rows have a producer fence at row 512
// on the segmented replica path, even with 32 cubes.
void CheckReplicaBands() {
  constexpr uint64_t first = 1369;
  constexpr auto bands = mx::MxGmmPartition::REPLICA_BANDS;
  for (uint64_t size = 0; size <= 50000; ++size) {
    const uint64_t cut = mx::MxRowWaveCut(size);
    for (uint32_t wave = 0; wave < 2; ++wave) {
      mx::MxGmmDescriptor r{};
      r.n = 256;
      r.k = 512;
      r.version = mx::MX_GMM_WAVE_VERSION;
      r.flags = mx::MX_GMM_DYNAMIC_GROUP | mx::EncodeMxGmmWaveFlags(wave, 2);
      const uint64_t start = first + (wave == 0 ? 0 : cut);
      assert(mx::ResolveMxGmmGroup(r, first, first + size, 32, bands));
      assert(r.m == (wave == 0 ? cut : size - cut));
      assert(r.x_offset == start * 512 && r.y_offset == start * 256 * 2);
      assert(r.x_scale_offset == start * 16);
    }
  }
  mx::MxGmmDescriptor r{};
  r.version = mx::MX_GMM_WAVE_VERSION;
  r.flags = mx::MX_GMM_DYNAMIC_GROUP | mx::MX_GMM_WAVE_FIRST;
  auto indexed = r;
  assert(mx::ResolveMxGmmGroup(r, first, first + 681, 32, bands) && r.m == 512);
  assert(mx::ResolveMxGmmGroup(indexed, first, first + 681, 32, mx::MxGmmPartition::INDEXED_WAVES));
  assert(indexed.m == 681);
  r.flags = mx::MX_GMM_DYNAMIC_GROUP | mx::EncodeMxGmmWaveFlags(0, 4);
  assert(!mx::ResolveMxGmmGroup(r, first, first + 681, 32, bands));
}
}  // namespace

int main() {
  mx::MxGmmDescriptor record{};
  while (std::cin.read(reinterpret_cast<char*>(&record), sizeof(record))) {
    assert(mx::IsMxGmmDescriptorValid(record, true));
  }
  assert(std::cin.eof() && !std::cin.gcount());
  CheckModes();
  CheckReplicaBands();
  assert(mx::MxPairedClaims(98, 32) == 32);
  assert(mx::MxPairedClaims(196, 32) == 64);
  for (uint32_t cores : {1, 13, 16, 24, 28, 32, 64}) {
    for (uint32_t tiles = 0; tiles <= 512; ++tiles) {
      CheckTickets(cores, tiles, 0);
      CheckTickets(cores, tiles, mx::MxPairedClaims(tiles, cores));
    }
    CheckNt(cores, 1792, 3584);
    CheckNt(cores, 384, 1200);
  }
}
