// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace MulticoreMx::TopEight {
namespace Reg = AscendC::Reg;
using AscendC::DataCopy;
using AscendC::GetBlockIdx;
using AscendC::GetBlockNum;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::PipeBarrier;
using AscendC::RoundMode;
using AscendC::SetFlag;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TPosition;
using AscendC::Trap;
using AscendC::WaitFlag;
using Data = bfloat16_t;
constexpr uint32_t kChoices = 8;
constexpr uint32_t kMaxWidth = 5120;
constexpr uint32_t kMapRows = 64;
constexpr uint32_t kBank = (kChoices + 1) * kMaxWidth;
constexpr Reg::CastTrait kWiden = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr Reg::CastTrait kRound = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// The standard permute gradient uses adjacent pairs. The physical-route
// combine accumulates choices in TopK order, which changes BF16 rounding.
template <bool ordered>
__aicore__ inline void Reduce(__ubuf__ Data* out, __ubuf__ Data* in, uint32_t width) {
  const uint16_t columns = width / 64;
  __VEC_SCOPE__ {
    Reg::MaskReg valid = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t col = 0; col < columns; ++col) {
      Reg::RegTensor<Data> x;
      Reg::RegTensor<float> v0;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + 0 * width + col * 64);
      Reg::Cast<float, Data, kWiden>(v0, x, valid);
      Reg::RegTensor<float> v1;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + 1 * width + col * 64);
      Reg::Cast<float, Data, kWiden>(v1, x, valid);
      Reg::RegTensor<float> v2;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + 2 * width + col * 64);
      Reg::Cast<float, Data, kWiden>(v2, x, valid);
      Reg::RegTensor<float> v3;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + 3 * width + col * 64);
      Reg::Cast<float, Data, kWiden>(v3, x, valid);
      Reg::RegTensor<float> v4;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + 4 * width + col * 64);
      Reg::Cast<float, Data, kWiden>(v4, x, valid);
      Reg::RegTensor<float> v5;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + 5 * width + col * 64);
      Reg::Cast<float, Data, kWiden>(v5, x, valid);
      Reg::RegTensor<float> v6;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + 6 * width + col * 64);
      Reg::Cast<float, Data, kWiden>(v6, x, valid);
      Reg::RegTensor<float> v7;
      Reg::LoadAlign<Data, Reg::LoadDist::DIST_UNPACK_B16>(x, in + 7 * width + col * 64);
      Reg::Cast<float, Data, kWiden>(v7, x, valid);
      Reg::Add(v0, v0, v1, valid);
      if constexpr (ordered) {
        Reg::Add(v0, v0, v2, valid);
        Reg::Add(v0, v0, v3, valid);
        Reg::Add(v0, v0, v4, valid);
        Reg::Add(v0, v0, v5, valid);
        Reg::Add(v0, v0, v6, valid);
        Reg::Add(v0, v0, v7, valid);
      } else {
        Reg::Add(v2, v2, v3, valid);
        Reg::Add(v4, v4, v5, valid);
        Reg::Add(v6, v6, v7, valid);
        Reg::Add(v0, v0, v2, valid);
        Reg::Add(v4, v4, v6, valid);
        Reg::Add(v0, v0, v4, valid);
      }
      Reg::RegTensor<float> zero;
      Reg::Duplicate(zero, 0.0f);
      Reg::Add(v0, v0, zero, valid);
      Reg::Cast<Data, float, kRound>(x, v0, valid);
      Reg::StoreAlign<Data, Reg::StoreDist::DIST_PACK_B32>(out + col * 64, x, valid);
    }
  }
}

__aicore__ inline uint32_t CheckedRow(LocalTensor<int32_t> ids, uint32_t i, uint32_t tokens) {
  const uint32_t row = ids.GetValue(i);
  if (row >= tokens * kChoices) {
    Trap();
    return 0;
  }
  return row;
}

// Each worker consumes a contiguous part of the validated forward map. The
// two data banks are independent of the index tile. Each map covers all
// rows of its token, so no partial pair or cross-worker accumulation occurs.
template <bool expand, bool ordered = false>
__global__ __aicore__ void TokenRows(GM_ADDR result, GM_ADDR rows, GM_ADDR map, uint32_t tokens,
                                       uint32_t width, uint32_t stride) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  TBuf<TPosition::VECCALC> work;
  pipe.InitBuffer(work, 2 * kBank * sizeof(Data) + kChoices * kMapRows * sizeof(int32_t));
  auto ids = work.Get<int32_t>();
  auto buffer = work.Get<Data>()[kMapRows * kChoices * 2];
  GlobalTensor<int32_t> indices;
  GlobalTensor<Data> src, dst;
  indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(map));
  src.SetGlobalBuffer(reinterpret_cast<__gm__ Data*>(rows));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ Data*>(result));
  const uint32_t workers = GetBlockNum();
  const uint32_t id = GetBlockIdx();
  const uint32_t end = static_cast<uint64_t>(id + 1) * tokens / workers;
  for (uint32_t base = static_cast<uint64_t>(id) * tokens / workers; base < end; base += kMapRows) {
    const uint32_t count = end - base > kMapRows ? kMapRows : end - base;
    DataCopy(ids, indices[base * kChoices], count * kChoices);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    if constexpr (expand) {
      // Copy each token just once, then replicate to eight disjoint rows.
      // Forward packets use the same word copies without any conversion.
      constexpr uint32_t batch = 8;
      for (uint32_t i = 0; i < count; i += batch) {
        const uint32_t n = count - i > batch ? batch : count - i;
        const uint32_t bank = i / batch % 2;
        auto data = buffer[bank * kBank];
        if (i >= 2 * batch) WaitFlag<HardEvent::MTE3_MTE2>(bank);
        DataCopy(data, src[(base + i) * width], n * width);
        SetFlag<HardEvent::MTE2_MTE3>(bank);
        WaitFlag<HardEvent::MTE2_MTE3>(bank);
        for (uint32_t j = 0; j < n * kChoices; ++j) {
          const uint32_t target = CheckedRow(ids, i * kChoices + j, tokens);
          DataCopy(dst[target * width], data[(j / kChoices) * width], width);
        }
        if (i + 2 * batch < count) SetFlag<HardEvent::MTE3_MTE2>(bank);
      }
    } else {
      for (uint32_t i = 0; i < count; ++i) {
        const uint32_t bank = i % 2;
        auto data = buffer[bank * kBank];
        auto acc = data[kChoices * width];
        if (i >= 2) WaitFlag<HardEvent::V_MTE2>(bank);
#pragma unroll
        for (uint32_t j = 0; j < kChoices; ++j) {
          const uint32_t row = CheckedRow(ids, i * kChoices + j, tokens);
          DataCopy(data[j * width], src[row * stride], width);
        }
        SetFlag<HardEvent::MTE2_V>(bank);
        if (i >= 2) WaitFlag<HardEvent::MTE3_V>(bank);
        WaitFlag<HardEvent::MTE2_V>(bank);
        Reduce<ordered>(reinterpret_cast<__ubuf__ Data*>(acc.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ Data*>(data.GetPhyAddr()), width);
        if (i + 2 < count) SetFlag<HardEvent::V_MTE2>(bank);
        SetFlag<HardEvent::V_MTE3>(bank);
        WaitFlag<HardEvent::V_MTE3>(bank);
        DataCopy(dst[(base + i) * stride], acc, width);
        if (i + 2 < count) SetFlag<HardEvent::MTE3_V>(bank);
      }
    }
    PipeBarrier<PIPE_ALL>();
  }
}
}  // namespace MulticoreMx::TopEight
