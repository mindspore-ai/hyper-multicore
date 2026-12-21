// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_KDA950_CHUNK_SCORES_H_
#define HYPER_MULTICORE_KDA950_CHUNK_SCORES_H_

// Embedded A1 adapter. All four 16-row bands use the first row as the
// exponent origin. This leaves the live prefix independent of future gates.
namespace KdaPrepare::Arch35::ChannelScore {
constexpr uint32_t kBand = 16;
constexpr uint32_t kWidth = 128;
constexpr uint32_t kStackRows = 2 * kBand;
constexpr uint32_t kBandElems = kBand * kWidth;
constexpr uint32_t kScoreElems = (3 + 4 + 5 + 6) * kBandElems;
static_assert(kBand == Shape::kSubChunkRows && kWidth == Shape::kHeadDim);
static_assert((kStackRows + 64) * kWidth * sizeof(float) <=
              Arch35Ub::kComputeSlotBytes - Arch35Ub::kKMinus);
static_assert((kStackRows + 64) * kWidth * sizeof(float) <= L1::kHeadLaneBytes);

// Score payload is transient. Keep the original workspace offsets for the
// following inverse and W/U tasks. Python also accounts for this FP32 tail.
__aicore__ inline AscendC::GlobalTensor<float> Payload(const PrepareKernelArgs &args,
                                                     uint32_t group, uint32_t head) {
  const uint64_t base = static_cast<uint64_t>(args.tiling.usedCoreNum) * Workspace::kArch35WorkgroupStride;
  const uint64_t slot = static_cast<uint64_t>(group) * Workspace::kArch35SlotCount + head;
  AscendC::GlobalTensor<float> out;
  out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args.workspace + base) + slot * kScoreElems);
  return out;
}

#ifndef __DAV_CUBE__
using namespace AscendC::MicroAPI;

// Prepared G is a natural-log prefix. Q/K inputs have the requested BF16 rounding point.
// Write [Q+, K+, K-] as one contiguous block per band without rounding
// decay-scaled values before the Cube computes both causal score matrices.
__simd_vf__ inline void ScaleBand(__ubuf__ bfloat16_t *q, __ubuf__ bfloat16_t *k, __ubuf__ float *g,
                                 __ubuf__ float *dst, uint16_t start, uint16_t valid) {
  MaskReg mask = CreateMask<float, MaskPattern::ALL>();
  MaskReg packedMask = CreateMask<bfloat16_t, MaskPattern::ALL>();
  RegTensor<float> ref0, ref1, zero;
  LoadAlign<float, LoadDist::DIST_DINTLV_B32>(ref0, ref1, g + start * kWidth);
  Duplicate(zero, 0.0F, mask);
  const uint16_t rows = start + kBand;
  const uint16_t live = valid < rows ? valid : rows;
  for (uint16_t row = 0; row < live; ++row) {
    RegTensor<float> e0, e1, x0, x1, d0, d1;
    RegTensor<bfloat16_t> raw;
    const uint32_t off = row * kWidth;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(e0, e1, g + off);
    Sub(d0, ref0, e0, mask);
    Sub(d1, ref1, e1, mask);
    LoadIn<bfloat16_t, false>(raw, k + off);
    CastHalf2Float<bfloat16_t>(x0, x1, raw, packedMask);
    // exp(ref - g) for K-. A 16-row band and the safe -5 gate
    // keep the increasing exponent below 76 in the normal path.
    Maxs(e0, d0, ExpDomainTraits<false>::StoredBound(-126.0F), mask);
    Maxs(e1, d1, ExpDomainTraits<false>::StoredBound(-126.0F), mask);
    Mins(e0, e0, ExpDomainTraits<false>::StoredBound(120.0F), mask);
    Mins(e1, e1, ExpDomainTraits<false>::StoredBound(120.0F), mask);
    Exp(e0, e0, mask);
    Exp(e1, e1, mask);
    RegTensor<float> y0, y1;
    Mul(y0, x0, e0, mask);
    Mul(y1, x1, e1, mask);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + 2 * kBandElems + off, y0, y1, mask);
  }
  for (uint16_t i = 0; i < live - start; ++i) {
    RegTensor<float> e0, e1, x0, x1;
    RegTensor<bfloat16_t> raw;
    const uint32_t off = (start + i) * kWidth;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(e0, e1, g + off);
    Sub(e0, e0, ref0, mask);
    Sub(e1, e1, ref1, mask);
    Maxs(e0, e0, ExpDomainTraits<false>::StoredBound(-126.0F), mask);
    Maxs(e1, e1, ExpDomainTraits<false>::StoredBound(-126.0F), mask);
    Mins(e0, e0, ExpDomainTraits<false>::StoredBound(120.0F), mask);
    Mins(e1, e1, ExpDomainTraits<false>::StoredBound(120.0F), mask);
    Exp(e0, e0, mask);
    Exp(e1, e1, mask);
    LoadIn<bfloat16_t, false>(raw, q + off);
    CastHalf2Float<bfloat16_t>(x0, x1, raw, packedMask);
    Mul(x0, x0, e0, mask);
    Mul(x1, x1, e1, mask);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + i * kWidth, x0, x1, mask);
    LoadIn<bfloat16_t, false>(raw, k + off);
    CastHalf2Float<bfloat16_t>(x0, x1, raw, packedMask);
    Mul(x0, x0, e0, mask);
    Mul(x1, x1, e1, mask);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + kBandElems + i * kWidth, x0, x1, mask);
  }
  for (uint16_t row = live; row < rows; ++row) {
    const uint32_t off = (row - start) * kWidth;
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + off, zero, zero, mask);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + kBandElems + off, zero, zero, mask);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + 2 * kBandElems + row * kWidth, zero, zero, mask);
  }
}

template <typename Resource>
__aicore__ inline void Prepare(Resource &resource, const PrepareKernelArgs &args, uint32_t group,
                              uint32_t head, uint32_t slot, uint32_t rows) {
  const uint32_t base = Arch35Ub::kComputeSlotBase[slot];
  auto q = resource.ubBuf.template GetBufferByByte<bfloat16_t>(base + Arch35Ub::kQ);
  auto k = resource.ubBuf.template GetBufferByByte<bfloat16_t>(base + Arch35Ub::kK);
  auto g = resource.ubBuf.template GetBufferByByte<float>(base + Arch35Ub::kG);
  auto tmp = resource.ubBuf.template GetBufferByByte<float>(base + Arch35Ub::kKMinus);
  auto payload = Payload(args, group, head);
  uint32_t offset = 0;
  for (uint32_t start = 0; start < rows; start += kBand) {
    AscendC::Mutex::Lock<PIPE_V>(slot);
    asc_vf_call<ScaleBand>(reinterpret_cast<__ubuf__ bfloat16_t *>(q.GetPhyAddr()),
                           reinterpret_cast<__ubuf__ bfloat16_t *>(k.GetPhyAddr()),
                           reinterpret_cast<__ubuf__ float *>(g.GetPhyAddr()),
                           reinterpret_cast<__ubuf__ float *>(tmp.GetPhyAddr()),
                           static_cast<uint16_t>(start), static_cast<uint16_t>(rows));
    AscendC::Mutex::Unlock<PIPE_V>(slot);
    AscendC::Mutex::Lock<PIPE_MTE3>(slot);
    const uint32_t count = (kStackRows + start + kBand) * kWidth;
    AscendC::DataCopy(payload[offset], tmp, count);
    AscendC::Mutex::Unlock<PIPE_MTE3>(slot);
    offset += count;
  }
}
#else
constexpr AscendC::FixpipeConfig toUb = {AscendC::CO2Layout::ROW_MAJOR, true};
template <typename Resource>
__aicore__ inline void Scores(Resource &resource, const PrepareKernelArgs &args, uint32_t group,
                             uint32_t head, uint32_t rows) {
  const uint8_t lane = static_cast<uint8_t>(head);
  constexpr uint8_t operands = 4;
  const uint8_t accum = static_cast<uint8_t>(5 + head);
  auto payload = Payload(args, group, head);
  auto qk = resource.l1Buf.template GetBufferByByte<float>(L1::kHeadLane[head]);
  auto minus = resource.l1Buf.template GetBufferByByte<float>(L1::kHeadLane[head] + kStackRows * kWidth * sizeof(float));
  auto a = resource.l0ABuf.template GetBufferByByte<float>(0);
  auto b = resource.l0BBuf.template GetBufferByByte<float>(0);
  auto c = resource.l0CBuf.template GetBufferByByte<float>(head * 64 * 1024);
  uint32_t offset = 0;
  uint32_t stacked = 0;
  AscendC::SetHF32Mode(false);
  for (uint32_t start = 0; start < rows; start += kBand) {
    const uint32_t n = start + kBand;
    AscendC::Mutex::Lock<PIPE_MTE2>(lane);
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = kStackRows;
    copy.dValue = kWidth;
    copy.srcDValue = kWidth;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = kStackRows;
    AscendC::DataCopy(qk, payload[offset], copy);
    copy.nValue = n;
    copy.dstNzC0Stride = n;
    AscendC::DataCopy(minus, payload[offset + kStackRows * kWidth], copy);
    AscendC::Mutex::Unlock<PIPE_MTE2>(lane);
    AscendC::Mutex::Lock<PIPE_MTE1>(lane);
    AscendC::Mutex::Lock<PIPE_MTE1>(operands);
    AscendC::LoadData2DParamsV2 load{};
    load.kStep = kWidth / 8;
    load.mStep = kStackRows / 16;
    load.srcStride = load.mStep;
    load.dstStride = load.mStep;
    AscendC::LoadData(a, qk, load);
    load.mStep = n / 16;
    load.srcStride = load.mStep;
    load.dstStride = load.mStep;
    AscendC::LoadData(b, minus, load);
    AscendC::Mutex::Unlock<PIPE_MTE1>(operands);
    AscendC::Mutex::Unlock<PIPE_MTE1>(lane);
    AscendC::Mutex::Lock<PIPE_M>(operands);
    AscendC::Mutex::Lock<PIPE_M>(accum);
    AscendC::MmadParams mm{};
    mm.m = kStackRows;
    mm.n = n;
    mm.k = kWidth;
    mm.cmatrixInitVal = true;
    mm.cmatrixSource = false;
    mm.unitFlag = 0;
    AscendC::Mmad(c, a, b, mm);
    AscendC::Mutex::Unlock<PIPE_M>(accum);
    AscendC::Mutex::Unlock<PIPE_M>(operands);
    AscendC::Mutex::Lock<PIPE_FIX>(accum);
    auto dst = resource.ubBuf.template GetBufferByByte<float>(
        Arch35Ub::kComputeSlotBase[head % 2] + Arch35Ub::kRawScore + stacked * sizeof(float));
    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fix{};
    fix.nSize = n;
    fix.mSize = kStackRows;
    fix.srcStride = kStackRows;
    fix.dstStride = n;
    fix.quantPre = QuantMode_t::NoQuant;
    fix.subBlockId = static_cast<uint8_t>(head / 2);
    AscendC::Fixpipe<float, float, toUb>(dst, c, fix);
    AscendC::Mutex::Unlock<PIPE_FIX>(accum);
    offset += (kStackRows + n) * kWidth;
    stacked += kStackRows * n;
  }
}
#endif
} // namespace KdaPrepare::Arch35::ChannelScore
#endif
