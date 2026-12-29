// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>

#include "common/mega_moe/replica_quota.h"
#include "common/mega_moe/indexed_route_record.h"

namespace {
using hyper_multicore::moe_route::PackReplicaQuotas;
using hyper_multicore::moe_route::QuotaBits;
using hyper_multicore::moe_route::SingleGuestRows;

struct Buffer {
  std::vector<int32_t> &words;
  int32_t GetValue(int32_t i) const { return words.at(i); }
  void SetValue(int32_t i, int32_t value) { words.at(i) = value; }
};

// Each source must use the same decision. A reversed slice keeps the right
// part on the owner, so its internal boundary is measured from the end.
bool Check(const std::vector<int32_t> &prefix, int32_t cut, bool must_fallback = false) {
  auto packed = prefix;
  const int32_t peers = prefix.size();
  PackReplicaQuotas(Buffer{packed}, 1, peers);
  int32_t sum = 0, fallback = 0, begin = 0;
  for (int32_t i = 0; i < peers; ++i) {
    const int32_t end = prefix[i];
    int32_t rows = -1;
    const bool reverse = SingleGuestRows(packed[i], {begin, end}, cut, rows, peers);
    if (rows == -1) {
      assert(!reverse);
      ++fallback;
    } else {
      assert(rows >= 0 && rows <= end - begin);
      if (rows && rows != end - begin) assert((reverse ? end - rows : begin + rows) % 64 == 0);
      sum += rows;
    }
    begin = end;
  }
  if (must_fallback || fallback) assert(fallback == peers);
  else assert(sum == cut);
  return fallback == 0;
}
}  // namespace

void CheckLocalPacking() {
  using MulticoreMx::kDispatchTileRows;
  using MulticoreMx::kIndexedRecordWords;
  using MulticoreMx::LocalMxBatchSize;
  using MulticoreMx::MX_ROUTE_UB_BYTES;
  constexpr uint32_t reserved = kDispatchTileRows * (kIndexedRecordWords + 1) * sizeof(uint32_t);
  for (uint32_t width = 64; width <= MX_ROUTE_UB_BYTES; width += 64) {
    const uint32_t stride = width + (width / 32 + 31) / 32 * 32;
    const auto rows = LocalMxBatchSize(width);
    assert(rows <= kDispatchTileRows);
    assert(2 * rows * stride + reserved <= MX_ROUTE_UB_BYTES);
    assert(rows == kDispatchTileRows || 2 * (rows + 1) * stride + reserved > MX_ROUTE_UB_BYTES);
    assert(!LocalMxBatchSize(width - 1));
  }
  assert(!LocalMxBatchSize(0) && !LocalMxBatchSize(UINT32_MAX));
  assert(LocalMxBatchSize(3584) == 6);
}

int main() {
  CheckLocalPacking();
  std::mt19937 rng(149);
  for (int peers : {2, 3, 8, 15, 16, 24, 31, 32, 33, 64, 96}) {
    std::vector<int32_t> prefix(peers);
    assert(Check(prefix, 0));
    prefix.back() = 64 * ((1 << QuotaBits(peers)) - 1);
    assert(Check(prefix, prefix.back()));
    prefix.back() += 64;
    Check(prefix, 64, true);
    for (int trial = 0; trial < 512; ++trial) {
      int32_t total = 0;
      for (auto &end : prefix) {
        if (rng() % 3) total += rng() % 8193;
        end = total;
      }
      Check(prefix, 64 * (rng() % (total / 64 + 1)));
    }
  }
  Check({0, 65, 64, 128}, 64, true);
  Check({1, 2, 3, INT32_MAX}, 64, true);
}
