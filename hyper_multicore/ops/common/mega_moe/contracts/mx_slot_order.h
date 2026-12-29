// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "moe_inline.h"

namespace MulticoreMx {
// Callers check the slot count against the ready mask before indexing.
constexpr int MX_SORTED_SLOTS = sizeof(uint16_t) * 8;

// The wire uses int32_t counts on Vector. Cube reads int64_t group ends.
// Keep the original slot order for equal counts on both engines.
template <typename Count>
HMC_MOE_INLINE void OrderSlotsByRows(uint8_t *slots, int count, const Count *rows, bool ascending) {
  for (int i = 1; i < count; ++i) {
    const uint8_t cur = slots[i];
    const Count size = rows[cur];
    int j = i - 1;
    while (j >= 0 && (ascending ? rows[slots[j]] > size : rows[slots[j]] < size)) {
      slots[j + 1] = slots[j];
      --j;
    }
    slots[j + 1] = cur;
  }
}

// Combine drains large ready transfers first. Empty slots complete last.
HMC_MOE_INLINE void OrderCombineSlots(const int32_t *rows, int count, uint8_t *order) {
  for (int i = 0; i < count; ++i) order[i] = static_cast<uint8_t>(i);
  OrderSlotsByRows(order, count, rows, false);
}

// Release empty credits first. Start enough short home slots to supply one
// average nonempty slot of work while the largest home transfer is in flight.
HMC_MOE_INLINE int DispatchPrimer(const int32_t *rows, int home, int count, bool *used, uint8_t *order) {
  int size = 0, largest = -1;
  int64_t total = 0;
  for (int i = 0; i < count; ++i) {
    total += rows[i];
    if (rows[i] == 0) {
      order[size++] = static_cast<uint8_t>(i);
      used[i] = true;
    } else if (i < home && (largest < 0 || rows[i] > rows[largest])) {
      largest = i;
    }
  }
  uint8_t candidates[MX_SORTED_SLOTS];
  int length = 0;
  for (int i = 0; i < home; ++i) {
    if (!used[i] && i != largest) candidates[length++] = static_cast<uint8_t>(i);
  }
  OrderSlotsByRows(candidates, length, rows, true);
  const int active = count - size;
  int64_t issued = 0;
  for (int i = 0; i < length && issued * active < total; ++i) {
    const uint8_t slot = candidates[i];
    order[size++] = slot;
    used[slot] = true;
    issued += rows[slot];
  }
  return size;
}

HMC_MOE_INLINE void OrderDispatchSlots(const int32_t *rows, int home, int count, uint8_t *order) {
  bool used[MX_SORTED_SLOTS] = {};
  int size = DispatchPrimer(rows, home, count, used, order);
  // Keep the remaining home transfers ahead of guests awaiting weights.
  for (int group = 0; group < 2; ++group) {
    const int begin = group == 0 ? 0 : home;
    const int end = group == 0 ? home : count;
    const int start = size;
    for (int i = begin; i < end; ++i) {
      if (!used[i]) order[size++] = static_cast<uint8_t>(i);
    }
    OrderSlotsByRows(order + start, size - start, rows, false);
  }
}
}  // namespace MulticoreMx
