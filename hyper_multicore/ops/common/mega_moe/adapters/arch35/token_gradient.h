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
template <bool shared, bool expertOrder = false>
__aicore__ inline void OrderedDx(__ubuf__ Data *out, __ubuf__ Data *in, uint32_t width, uint16_t choices) {
  const uint16_t columns = width / 64;
  __VEC_SCOPE__ {
    Reg::MaskReg valid = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t col = 0; col < columns; ++col) {
      Reg::RegTensor<Data> x;
      Reg::RegTensor<float> sum, value;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + col * 64);
      if constexpr (expertOrder) {
        // The ordered full-load provider starts from +0 even when all inputs are -0.
        Reg::Duplicate(sum, 0.0f);
        Reg::Cast<float, Data, kWiden>(value, x, valid);
        Reg::Add(sum, sum, value, valid);
      } else {
        Reg::Cast<float, Data, kWiden>(sum, x, valid);
      }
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

// Adjacent column groups are independent. Each starts at +0 and retains
// the existing expert order and both BF16 rounding points of OrderedDx.
__aicore__ inline void OrderedPairs(__ubuf__ Data *out, __ubuf__ Data *in, uint32_t width, uint16_t choices) {
  __VEC_SCOPE__ {
    Reg::MaskReg valid = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t col = 0; col < width; col += 128) {
      Reg::RegTensor<Data> lo, hi;
      Reg::RegTensor<float> sum_lo, sum_hi, x, y;
      Reg::Duplicate(sum_lo, 0.0f);
      Reg::Duplicate(sum_hi, 0.0f);
      for (uint16_t j = 0; j < choices; ++j) {
        const uint32_t offset = j * width + col;
        Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(lo, in + offset);
        Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(hi, in + offset + 64);
        Reg::Cast<float, Data, kWiden>(x, lo, valid);
        Reg::Cast<float, Data, kWiden>(y, hi, valid);
        Reg::Add(sum_lo, sum_lo, x, valid);
        Reg::Add(sum_hi, sum_hi, y, valid);
      }
      Reg::Cast<Data, float, kRound>(lo, sum_lo, valid);
      Reg::Cast<Data, float, kRound>(hi, sum_hi, valid);
      Reg::Cast<float, Data, kWiden>(sum_lo, lo, valid);
      Reg::Cast<float, Data, kWiden>(sum_hi, hi, valid);
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(lo, in + choices * width + col);
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(hi, in + choices * width + col + 64);
      Reg::Cast<float, Data, kWiden>(x, lo, valid);
      Reg::Cast<float, Data, kWiden>(y, hi, valid);
      Reg::Add(sum_lo, sum_lo, x, valid);
      Reg::Add(sum_hi, sum_hi, y, valid);
      Reg::Cast<Data, float, kRound>(lo, sum_lo, valid);
      Reg::Cast<Data, float, kRound>(hi, sum_hi, valid);
      Reg::StoreAlign<Data, Reg::StoreDist::DIST_PACK_B32>(out + col, lo, valid);
      Reg::StoreAlign<Data, Reg::StoreDist::DIST_PACK_B32>(out + col + 64, hi, valid);
    }
  }
}

struct TokenRange {
  uint32_t hidden, choices, routes, begin, length;
};

// The shared ordered restore has no output alias. Its two input banks
// alternate independently of the two stores, even for a partial map tile.
constexpr uint32_t kBankElements = 90 * 1024 / sizeof(Data);

template <bool shared>
__aicore__ inline void ReadRoutes(const AscendC::GlobalTensor<Data> &src, const AscendC::GlobalTensor<Data> &aux,
                                  AscendC::LocalTensor<Data> buffer, AscendC::LocalTensor<int32_t> ids,
                                  const TokenRange &range, uint32_t start, uint32_t step,
                                  uint32_t parts, uint32_t chunk) {
  using AscendC::HardEvent;
  const uint32_t bank = step % 2;
  const uint32_t i = step / parts, offset = step % parts * chunk;
  const uint32_t width = chunk < range.hidden - offset ? chunk : range.hidden - offset;
  auto data = buffer[bank * kBankElements];
  if (step >= 2) AscendC::WaitFlag<HardEvent::V_MTE2>(bank);
  for (uint32_t j = 0; j < range.choices; ++j) {
    const uint32_t row = ids.GetValue(i * range.choices + j);
    if (row >= range.routes) AscendC::Trap();
    AscendC::DataCopy(data[j * width], src[static_cast<uint64_t>(row) * range.hidden + offset], width);
  }
  if constexpr (shared) {
    const uint64_t dest = static_cast<uint64_t>(range.begin + start + i) * range.hidden + offset;
    AscendC::DataCopy(data[range.choices * width], aux[dest], width);
  }
  AscendC::SetFlag<HardEvent::MTE2_V>(bank);
}

template <bool shared, bool expertOrder>
__aicore__ inline void ReduceRoutes(__ubuf__ Data *out, __ubuf__ Data *in, uint32_t width, uint16_t choices) {
  if constexpr (shared && expertOrder) {
    if (width % 128 == 0) {
      OrderedPairs(out, in, width, choices);
      return;
    }
  }
  OrderedDx<shared, expertOrder>(out, in, width, choices);
}

// One worker owns all choices for its tokens. The previous store can overlap
// the next gather. Keep the output at a fixed offset, even on a short tile.
template <bool shared, bool expertOrder = false>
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
  constexpr bool prefetch = shared && expertOrder;
  constexpr uint32_t map_words = 64 * 16, bank_size = kBankElements;
  const uint32_t map_rows = prefetch ? map_words / choices : 64;
  TPipe pipe;
  TBuf<TPosition::VECCALC> scratch;
  pipe.InitBuffer(scratch, 2 * bank_size * sizeof(Data) + map_words * sizeof(int32_t));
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
    if constexpr (prefetch) ReadRoutes<shared>(src, aux, buffer, ids, range, start, 0, parts, chunk);
    for (uint32_t t = 0; t < steps; ++t) {
      const uint32_t bank = t % 2;
      const uint32_t i = t / parts, offset = t % parts * chunk;
      const uint32_t width = chunk < hidden - offset ? chunk : hidden - offset;
      const uint64_t dest = static_cast<uint64_t>(begin + start + i) * hidden + offset;
      auto data = buffer[bank * bank_size];
      auto acc = data[bank_size - chunk];
      const uint32_t next = t + static_cast<uint32_t>(prefetch);
      if (next < steps) ReadRoutes<shared>(src, aux, buffer, ids, range, start, next, parts, chunk);
      if (t >= 2) WaitFlag<HardEvent::MTE3_V>(bank);
      WaitFlag<HardEvent::MTE2_V>(bank);
      ReduceRoutes<shared, expertOrder>(reinterpret_cast<__ubuf__ Data *>(acc.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ Data *>(data.GetPhyAddr()), width, choices);
      if (t + 2 < steps) SetFlag<HardEvent::V_MTE2>(bank);
      SetFlag<HardEvent::V_MTE3>(bank);
      WaitFlag<HardEvent::V_MTE3>(bank);
      DataCopy(dst[dest], acc, width);
      if (t + 2 < steps) SetFlag<HardEvent::MTE3_V>(bank);
    }
    PipeBarrier<PIPE_ALL>();
  }
}
// Indexed Push validates a one-to-one map of all local routes. Other
// transports may carry padding sentinels and keep the original provider.
__aicore__ inline bool Supports(uint64_t hidden, uint64_t choices, uint64_t routes) {
  return hidden > 0 && hidden <= INT32_MAX && hidden % 64 == 0 && choices <= 16 && routes <= INT32_MAX;
}

#ifdef HMC_MX_ORDERED_SHARED_GATHER
__aicore__ inline bool SeparateOutput(GM_ADDR src, uint64_t bytes, GM_ADDR dst, uint64_t output_bytes) {
  const auto a = reinterpret_cast<uint64_t>(src);
  const auto b = reinterpret_cast<uint64_t>(dst);
  return a && b && (a | b) % 32 == 0 && (a < b ? b - a >= bytes : a - b >= output_bytes);
}

// The CANN segmented reduction equals one serial sum only for complete token groups.
// Check the actual route count and operands, regardless of the reserved receive capacity.
__aicore__ inline bool FitsOrderedSharedTile(const __gm__ MxLaunchDescriptor *launch, uint64_t rows, uint64_t top_k) {
  constexpr uint32_t required_ub = 2 * 90 * 1024 + 64 * 16 * sizeof(int32_t);
  // The segment must never cut a top-k reduction, including a short final segment.
  if (!rows || !top_k || top_k > 16 || rows > INT32_MAX / top_k) return false;
  return launch->replica_operands && Supports(launch->hidden, top_k, rows * top_k) &&
         launch->local_tokens == static_cast<int64_t>(rows) && launch->reduction_span &&
         launch->reduction_span % top_k == 0 && launch->unpermute_ub_bytes >= required_ub;
}

__aicore__ inline bool CanGatherOrderedShared(const __gm__ MxLaunchDescriptor *launch, GM_ADDR *buffers,
                                            uint64_t rows, uint64_t top_k, uint32_t input, uint32_t order,
                                            uint32_t other, uint32_t output) {
  if (!FitsOrderedSharedTile(launch, rows, top_k) ||
      input >= launch->buffer_count || order >= launch->buffer_count ||
      other >= launch->buffer_count || output >= launch->buffer_count) return false;
  const uint64_t bytes = rows * launch->hidden * sizeof(Data);
  const uint64_t ids = rows * top_k * sizeof(int32_t);
  return launch->buffer_bytes[order] == ids && launch->buffer_bytes[input] >= bytes * top_k &&
         launch->buffer_bytes[other] == bytes && launch->buffer_bytes[output] == bytes &&
         SeparateOutput(buffers[input], bytes * top_k, buffers[output], bytes) &&
         SeparateOutput(buffers[order], ids, buffers[output], bytes) &&
         SeparateOutput(buffers[other], bytes, buffers[output], bytes);
}
#endif
}  // namespace MulticoreMx::Restore
