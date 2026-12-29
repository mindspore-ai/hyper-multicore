// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <tuple>
#include <utility>
#include <vector>

#include "common/mega_moe/contracts/mx_restore_rows.h"

namespace {
using MulticoreMx::PartitionRestoreRows;
using Descriptor = std::pair<uint64_t, uint64_t>;

using Slice = std::tuple<uint64_t, uint64_t, uint32_t>;

void CheckRows(const std::vector<Slice> &tasks, uint64_t rows, uint64_t capacity) {
  std::vector<Descriptor> spans;
  for (auto [index, splits, tag] : tasks) {
    const auto part = PartitionRestoreRows(rows, index, splits, tag);
    const auto flat = PartitionRestoreRows(rows, index, splits, 1);
    const uint64_t extra = rows % splits;
    assert(flat.first == index * (rows / splits) + std::min(index, extra));
    assert(flat.length == rows / splits + (index < extra));
    if (tag == 1 || (rows == capacity && (capacity == 4096 || capacity == 8192))) {
      assert(part.first == flat.first && part.length == flat.length);
    }
    spans.emplace_back(part.first, part.length);
  }
  std::sort(spans.begin(), spans.end());
  uint64_t cursor = 0;
  for (auto [first, length] : spans) {
    assert(first == cursor);
    cursor += length;
  }
  assert(cursor == rows);
}
}  // namespace

int main() {
  for (uint32_t bytes : {0, 895, 896, 4096, 128 * 1024, 178 * 1024, 248 * 1024}) {
    const auto capacity = MulticoreMx::ResidualTileCapacity(bytes);
    assert(capacity % 32 == 0);
    assert(28 * capacity <= bytes && 28 * (capacity + 32) > bytes);
  }
  uint64_t capacity, index, splits;
  std::cin >> capacity;
  assert(capacity > 0);
  std::vector<Slice> tasks;
  uint32_t tag;
  while (std::cin >> index >> splits >> tag) tasks.emplace_back(index, splits, tag);
  assert(!tasks.empty());
  assert(PartitionRestoreRows(7, 0, 4, 0).length == 0);
  assert(PartitionRestoreRows(7, 0, 5, 2).length == 0);
  assert(PartitionRestoreRows(7, 4, 4, 2).length == 0);
  for (uint64_t rows = 0; rows <= capacity; ++rows) CheckRows(tasks, rows, capacity);
  return 0;
}
