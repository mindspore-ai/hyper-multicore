// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <random>

#include "common/mega_moe/contracts/mx_slot_order.h"

using MulticoreMx::MX_SORTED_SLOTS;
using Rows = std::array<int32_t, MX_SORTED_SLOTS>;
using Order = std::array<uint8_t, MX_SORTED_SLOTS>;

void Check(const Rows &rows, int home, int count) {
  Order dispatch{}, combine{}, expected{};
  MulticoreMx::OrderDispatchSlots(rows.data(), home, count, dispatch.data());
  MulticoreMx::OrderCombineSlots(rows.data(), count, combine.data());
  std::iota(expected.begin(), expected.end(), 0);
  const auto larger = [&](int a, int b) { return rows[a] > rows[b]; };
  std::stable_sort(expected.begin(), expected.begin() + count, larger);
  assert(std::equal(combine.begin(), combine.begin() + count, expected.begin()));

  std::iota(expected.begin(), expected.end(), 0);
  auto end = expected.begin() + count;
  auto first = std::stable_partition(expected.begin(), end, [&](int slot) { return rows[slot] == 0; });
  auto guests = std::stable_partition(first, end, [&](int slot) { return slot < home; });
  const int64_t total = std::accumulate(rows.begin(), rows.begin() + count, int64_t{0});
  const auto active = end - first;
  int64_t need = active ? (total + active - 1) / active : 0;
  if (first != guests) {
    const int largest = *std::max_element(first, guests, [&](int a, int b) { return larger(b, a); });
    while (need > 0 && guests - first > 1) {
      auto next = std::min_element(first, guests, [&](int a, int b) {
        if (a == largest || b == largest) return a != largest;
        return rows[a] < rows[b];
      });
      need -= rows[*next];
      std::rotate(first, next, next + 1);
      ++first;
    }
  }
  std::stable_sort(first, guests, larger);
  std::stable_sort(guests, end, larger);
  assert(std::equal(dispatch.begin(), dispatch.begin() + count, expected.begin()));
}

int main() {
  std::mt19937 rng(77);
  for (int count = 2; count <= MX_SORTED_SLOTS; ++count) {
    for (int home = 1; home < count; ++home) {
      Rows rows{};
      Check(rows, home, count);
      rows[count - 1] = INT32_MAX;
      Check(rows, home, count);
      rows.fill(INT32_MAX);
      Check(rows, home, count);
      for (int trial = 0; trial < 200; ++trial) {
        for (int i = 0; i < count; ++i) rows[i] = rng() % 7;
        Check(rows, home, count);
      }
    }
  }
}
