// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>

#include "common/mega_moe/contracts/mx_restore_rows.h"

namespace {
using MulticoreMx::PartitionRestoreRows;
using Descriptor = std::pair<uint64_t, uint64_t>;

void CheckRows(const std::vector<Descriptor> &tasks, uint64_t rows, uint64_t capacity) {
  std::vector<Descriptor> spans;
  for (auto [index, splits] : tasks) {
    const auto part = PartitionRestoreRows(rows, index, splits, true);
    const auto flat = PartitionRestoreRows(rows, index, splits, false);
    const uint64_t extra = rows % splits;
    assert(flat.first == index * (rows / splits) + std::min(index, extra));
    assert(flat.length == rows / splits + (index < extra));
    if (rows == capacity) {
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
  uint64_t capacity, index, splits;
  std::cin >> capacity;
  assert(capacity == 4096 || capacity == 8192);
  std::vector<Descriptor> tasks;
  while (std::cin >> index >> splits) tasks.emplace_back(index, splits);
  assert(tasks.size() == 64);
  for (uint64_t rows = 0; rows <= capacity; ++rows) CheckRows(tasks, rows, capacity);
  return 0;
}
