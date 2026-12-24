// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace MulticoreMx::Restore {
namespace Reg = AscendC::Reg;
using Data = bfloat16_t;
constexpr Reg::CastTrait kWiden = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                   Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr Reg::CastTrait kRound = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                   Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// Match the PermuteGrad provider. Accumulate in routing order in FP32.
// Even when shared dX is fused the routed contribution is rounded to
// BF16 first. Reassociation or adding shared dX before rounding changes it.
template <bool shared>
__aicore__ inline void OrderedDx(__ubuf__ Data *out, __ubuf__ Data *in, uint32_t width, uint16_t choices) {
  const uint16_t columns = width / 64;
  __VEC_SCOPE__ {
    Reg::MaskReg valid = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t col = 0; col < columns; ++col) {
      Reg::RegTensor<Data> x;
      Reg::RegTensor<float> sum, value;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + col * 64);
      Reg::Cast<float, Data, kWiden>(sum, x, valid);
      for (uint16_t j = 1; j < choices; ++j) {
        Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + j * width + col * 64);
        Reg::Cast<float, Data, kWiden>(value, x, valid);
        Reg::Add(sum, sum, value, valid);
      }
      Reg::Cast<Data, float, kRound>(x, sum, valid);
      if constexpr (shared) {
        Reg::Cast<float, Data, kWiden>(sum, x, valid);
        Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + choices * width + col * 64);
        Reg::Cast<float, Data, kWiden>(value, x, valid);
        Reg::Add(sum, sum, value, valid);
        Reg::Cast<Data, float, kRound>(x, sum, valid);
      }
      Reg::StoreAlign<Data, Reg::StoreDist::DIST_PACK_B32>(out + col * 64, x, valid);
    }
  }
}

// Match the full-load PermuteGrad provider. Keep one vector of H live
// when summing adjacent pairs so both gather banks fit the worker's UB.
__aicore__ inline void GroupedDx(__ubuf__ Data *out, __ubuf__ Data *in, uint32_t width, uint16_t choices) {
  const uint16_t columns = width / 64;
  const uint16_t quartets = choices / 4;
  __VEC_SCOPE__ {
    Reg::MaskReg valid = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t col = 0; col < columns; ++col) {
      Reg::RegTensor<Data> x;
      Reg::RegTensor<float> sum, a, b, c, d;
      Reg::Duplicate(sum, 0.0f);
      for (uint16_t group = 0; group < quartets; ++group) {
        const uint32_t offset = group * 4 * width + col * 64;
        Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + offset);
        Reg::Cast<float, Data, kWiden>(a, x, valid);
        Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + offset + width);
        Reg::Cast<float, Data, kWiden>(b, x, valid);
        Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + offset + 2 * width);
        Reg::Cast<float, Data, kWiden>(c, x, valid);
        Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + offset + 3 * width);
        Reg::Cast<float, Data, kWiden>(d, x, valid);
        Reg::Add(a, a, b, valid);
        Reg::Add(c, c, d, valid);
        Reg::Add(a, a, c, valid);
        Reg::Add(sum, sum, a, valid);
      }
      for (uint16_t j = quartets * 4; j < choices; ++j) {
        Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + j * width + col * 64);
        Reg::Cast<float, Data, kWiden>(a, x, valid);
        Reg::Add(sum, sum, a, valid);
      }
      Reg::Cast<Data, float, kRound>(x, sum, valid);
      Reg::StoreAlign<Data, Reg::StoreDist::DIST_PACK_B32>(out + col * 64, x, valid);
    }
  }
}

struct TokenRange {
  uint32_t hidden, choices, routes, begin, length;
};

// One worker owns all choices for its tokens. The previous store can overlap
// the next gather. Keep the output at a fixed offset, even on a short tile.
template <bool shared, bool fullLoad = false>
__aicore__ inline void Gather(GM_ADDR rows, GM_ADDR map, GM_ADDR other, GM_ADDR output, TokenRange range) {
  using AscendC::DataCopy;
  using AscendC::DataCopyExtParams;
  using AscendC::DataCopyPad;
  using AscendC::DataCopyPadExtParams;
  using AscendC::GlobalTensor;
  using AscendC::HardEvent;
  using AscendC::PipeBarrier;
  using AscendC::SetFlag;
  using AscendC::TBuf;
  using AscendC::TPipe;
  using AscendC::TPosition;
  using AscendC::WaitFlag;
  const auto hidden = range.hidden, choices = range.choices;
  const auto begin = range.begin, length = range.length;
  // Two 90 KiB banks plus at most 4 KiB of INT32 map entries.
  constexpr uint32_t map_rows = 64, bank_size = 90 * 1024 / sizeof(Data);
  TPipe pipe;
  TBuf<TPosition::VECCALC> scratch;
  pipe.InitBuffer(scratch, 2 * bank_size * sizeof(Data) + map_rows * 16 * sizeof(int32_t));
  auto buffer = scratch.Get<Data>();
  auto ids = buffer[2 * bank_size].ReinterpretCast<int32_t>();
  GlobalTensor<Data> src, dst, aux;
  GlobalTensor<int32_t> indices;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ Data *>(rows));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ Data *>(output));
  if constexpr (shared) aux.SetGlobalBuffer(reinterpret_cast<__gm__ Data *>(other));
  indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(map));
  const uint32_t tile = bank_size / (choices + shared + 1) / 64 * 64;
  const uint32_t parts = (hidden + tile - 1) / tile;
  const uint32_t chunk = ((hidden / 64 + parts - 1) / parts) * 64;
  for (uint32_t start = 0; start < length; start += map_rows) {
    uint32_t count = (length - start < map_rows) ? length - start : map_rows;
    DataCopyExtParams read{1, static_cast<uint32_t>(count * choices * sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(ids, indices[(begin + start) * choices], read, DataCopyPadExtParams<int32_t>{});
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    const uint32_t steps = count * parts;
    for (uint32_t t = 0; t < steps; ++t) {
      const uint32_t bank = t % 2;
      const uint32_t i = t / parts, offset = t % parts * chunk;
      const uint32_t width = chunk < hidden - offset ? chunk : hidden - offset;
      const uint64_t dest = static_cast<uint64_t>(begin + start + i) * hidden + offset;
      auto data = buffer[bank * bank_size];
      auto acc = data[bank_size - chunk];
      if (t >= 2) WaitFlag<HardEvent::V_MTE2>(bank);
      for (uint32_t j = 0; j < choices; ++j) {
        const uint32_t row = ids.GetValue(i * choices + j);
        if (row >= range.routes) AscendC::Trap();
        DataCopy(data[j * width], src[static_cast<uint64_t>(row) * hidden + offset], width);
      }
      if constexpr (shared) DataCopy(data[choices * width], aux[dest], width);
      SetFlag<HardEvent::MTE2_V>(bank);
      if (t >= 2) WaitFlag<HardEvent::MTE3_V>(bank);
      WaitFlag<HardEvent::MTE2_V>(bank);
      auto values = reinterpret_cast<__ubuf__ Data *>(data.GetPhyAddr());
      auto reduced = reinterpret_cast<__ubuf__ Data *>(acc.GetPhyAddr());
      if constexpr (fullLoad) {
        // Match aclnnMoeTokenPermuteGrad's four-way FP32 sums. Shared dX
        // is added by the caller after rounding the routed result to BF16.
        static_assert(!shared);
        GroupedDx(reduced, values, width, choices);
      } else {
        OrderedDx<shared>(reduced, values, width, choices);
      }
      if (t + 2 < steps) SetFlag<HardEvent::V_MTE2>(bank);
      SetFlag<HardEvent::V_MTE3>(bank);
      WaitFlag<HardEvent::V_MTE3>(bank);
      DataCopy(dst[dest], acc, width);
      if (t + 2 < steps) SetFlag<HardEvent::MTE3_V>(bank);
    }
    PipeBarrier<PIPE_ALL>();
  }
}
// Gather requires a live, one-to-one source map. Its input excludes any
// padding in the symmetric allocation on the Pull path.
__aicore__ inline bool Supports(uint64_t hidden, uint64_t choices, uint64_t routes) {
  return hidden > 0 && hidden <= INT32_MAX && hidden % 64 == 0 && choices <= 16 && routes <= INT32_MAX;
}
}  // namespace MulticoreMx::Restore
