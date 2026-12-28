// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

struct HmcEngramGate {
  uint8_t *hidden;
  uint8_t *kv;
  uint8_t *weight;
  uint8_t *mask;
  uint8_t *stats;
  int64_t stats_stride_bytes;
  uint32_t rows;
  uint32_t width;
  float eps;
  float clamp;
};

extern "C" void HmcEngramForward2201(unsigned blocks, void *stream, const HmcEngramGate &gate, uint8_t *out);
extern "C" void HmcEngramBackward2201(unsigned blocks, void *stream, const HmcEngramGate &gate, uint8_t *dy,
                                      uint8_t *dx, uint8_t *dkv, uint8_t *dw);
