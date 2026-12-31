// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_WEIGHTED_SWIGLU_FP32_H_
#define HYPER_MULTICORE_WEIGHTED_SWIGLU_FP32_H_

#include "swiglu_group_quant_with_dual_axis/arch35/swiglu_group_quant_mx_kernel.h"

// The locked GroupQuant worker stores both intermediates as its input dtype.
// Reuse its E8M0 encoder and saturating casts until it accepts FP32
// intermediates with BF16 inputs on both axes.
namespace MulticoreMx::weighted {
using AscendC::DataCopy;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPad;
using AscendC::DataCopyPadExtParams;
using AscendC::GetUBSizeInBytes;
using AscendC::GlobalTensor;
using AscendC::QuePosition;
using AscendC::SetCtrlSpr;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TPosition;
using AscendC::TQue;
using AscendC::VF_CALL;

using AscendC::Reg::Abs;
using AscendC::Reg::Adds;
using AscendC::Reg::Arange;
using AscendC::Reg::Cast;
using AscendC::Reg::CreateMask;
using AscendC::Reg::DeInterleave;
using AscendC::Reg::Div;
using AscendC::Reg::Duplicate;
using AscendC::Reg::Exp;
using AscendC::Reg::Gather;
using AscendC::Reg::Interleave;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Max;
using AscendC::Reg::Maxs;
using AscendC::Reg::Mins;
using AscendC::Reg::Mul;
using AscendC::Reg::Muls;
using AscendC::Reg::Pack;
using AscendC::Reg::PostLiteral;
using AscendC::Reg::ReduceDataBlock;
using AscendC::Reg::ReduceType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::ShiftRights;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::StoreUnAlign;
using AscendC::Reg::StoreUnAlignPost;
using AscendC::Reg::UnalignReg;
using AscendC::Reg::UpdateMask;

constexpr uint32_t kSide = 64;  // One FP32 vector, two independent MX groups.
constexpr uint32_t kReplayColumns = 2 * kSide;
constexpr uint32_t kScaleStride = 32;  // UB bytes per row for strided DMA.

__simd_callee__ inline void RowQuant(RegTensor<float>& value, __ubuf__ fp8_e4m3fn_t* output,
                                     MaskReg& all,
                                     RegTensor<uint32_t>& encoded) {
  RegTensor<float> absolute, blocks, even, odd, pairs, maximum;
  Abs(absolute, value, all);
  ReduceDataBlock<ReduceType::MAX>(blocks, absolute, all);
  // Eight maxima of eight lanes -> two maxima of 32 adjacent lanes.
  DeInterleave(even, odd, blocks, blocks);
  Max(pairs, even, odd, all);
  DeInterleave(even, odd, pairs, pairs);
  Max(maximum, even, odd, all);
  RegTensor<uint32_t> inverse, coefficient, indices, expanded;
  Duplicate(coefficient, SwigluGroupQuantMx::FP8_E4M3_MAX);
  uint32_t groups = 2;
  MaskReg two = UpdateMask<uint32_t>(groups);
  SwigluGroupQuantAxis1::EncodeMxScale(encoded, inverse, maximum, coefficient, two);

  Arange((RegTensor<int32_t>&)indices, static_cast<int32_t>(0));
  ShiftRights(indices, indices, static_cast<int16_t>(5), all);
  Gather(expanded, inverse, indices);
  SwigluGroupQuantAxis1::QuantizeAndStore(value, (RegTensor<float>&)expanded, output, all, 0);
}

template <bool Clamp>
__simd_callee__ inline void ActivateLane(RegTensor<float>& gate, RegTensor<float>& up,
                                          RegTensor<float>& value, MaskReg& all, float limit) {
  RegTensor<float> tmp;
  if constexpr (Clamp) {
    Mins(gate, gate, limit, all);
    Mins(up, up, limit, all);
    Maxs(up, up, -limit, all);
  }
  // Match FP32 SwiGLU: gate * sigmoid(gate) and gate / denominator round differently.
  Muls(tmp, gate, -1.0F, all);
  Exp(tmp, tmp, all);
  Adds(tmp, tmp, 1.0F, all);
  Duplicate(value, 1.0F);
  Div(tmp, value, tmp, all);
  Mul(value, gate, tmp, all);
  Mul(value, value, up, all);
}

template <bool Clamp>
__simd_callee__ inline void SwiGLU(__ubuf__ bfloat16_t* gateAddr, __ubuf__ bfloat16_t* upAddr,
                                   RegTensor<float>& value, MaskReg& all, float limit) {
  RegTensor<bfloat16_t> packed;
  RegTensor<float> gate, up;
  LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, gateAddr);
  Cast<float, bfloat16_t, SwigluGroupQuantAxis1::CAST_B16_TO_B32_LAYOUT0>(gate, packed, all);
  LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, upAddr);
  Cast<float, bfloat16_t, SwigluGroupQuantAxis1::CAST_B16_TO_B32_LAYOUT0>(up, packed, all);
  ActivateLane<Clamp>(gate, up, value, all, limit);
}

// Activation replay reconstructs both the unweighted value and the columns.
// Stream complete rows through UB and emit only the two FC2 operands.
template <bool Clamp>
__simd_vf__ inline void Rows(__ubuf__ bfloat16_t* input, __ubuf__ float* probability,
                             __ubuf__ fp8_e4m3fn_t* row, __ubuf__ uint8_t* scales,
                             uint16_t rows, uint16_t width, float limit) {
  MaskReg all = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> value, p;
  RegTensor<uint32_t> encoded;
  RegTensor<uint16_t> halfCodes;
  RegTensor<uint8_t> codes;
  UnalignReg stream;
  for (uint16_t i = 0; i < rows; ++i) {
    LoadAlign<float, LoadDist::DIST_BRC_B32>(p, probability + i);
    for (uint16_t j = 0; j < width / kSide; ++j) {
      auto gate = input + 2 * i * width + j * kSide;
      SwiGLU<Clamp>(gate, gate + width, value, all, limit);
      Mul(value, value, p, all);
      RowQuant(value, row + i * width + j * kSide, all, encoded);
      Pack(halfCodes, encoded);
      Pack(codes, halfCodes);
      StoreUnAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(scales, codes, stream, 2);
    }
  }
  StoreUnAlignPost(scales, stream, 0);
}

template <bool Clamp, uint32_t Columns>
__simd_callee__ inline void ActivateStrip(__ubuf__ bfloat16_t* input, __ubuf__ float* probability,
                                          __ubuf__ float* origin, __ubuf__ float* weighted,
                                          __ubuf__ fp8_e4m3fn_t* row, __ubuf__ uint8_t* scales,
                                          uint16_t rows, float limit, bool save, bool writeRow, bool applyWeight) {
  MaskReg all = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> value, p, absolute, maximum;
  Duplicate(maximum, 0.0F, all);
  for (uint16_t i = 0; i < rows; ++i) {
    uint32_t offset = i * Columns;
    SwiGLU<Clamp>(input + offset, input + kSide * Columns + offset, value, all, limit);
    if (Columns != kSide || save) StoreAlign(origin + offset, value, all);
    if (Columns != kSide || applyWeight) {
      LoadAlign<float, LoadDist::DIST_BRC_B32>(p, probability + i);
      Mul(value, value, p, all);
    }
    StoreAlign(weighted + offset, value, all);
    // Reduce while the weighted FP32 value is still in registers.
    Abs(absolute, value, all);
    Max(maximum, maximum, absolute, all);
    if (i == 31) {
      StoreAlign(weighted + kSide * Columns, maximum, all);
      Duplicate(maximum, 0.0F, all);
    }
    if (Columns == kSide && writeRow) {
      RegTensor<uint32_t> encoded;
      RowQuant(value, row + offset, all, encoded);
      uint32_t groups = 2;
      auto two = UpdateMask<uint32_t>(groups);
      StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(scales + i * kScaleStride, (RegTensor<uint8_t>&)encoded, two);
    }
  }
  if (rows < 32) {
    StoreAlign(weighted + kSide * Columns, maximum, all);
    Duplicate(maximum, 0.0F, all);
  }
  StoreAlign(weighted + kSide * Columns + Columns, maximum, all);
}

template <bool Clamp, uint32_t Columns>
__simd_vf__ inline void Activate(__ubuf__ bfloat16_t* input, __ubuf__ float* probability,
                                 __ubuf__ float* origin, __ubuf__ float* weighted,
                                 __ubuf__ fp8_e4m3fn_t* row, __ubuf__ uint8_t* scales,
                                 uint16_t rows, float limit, bool save, bool writeRow, bool applyWeight) {
  // Each 64-column strip keeps the original row order and its own two maxima.
  for (uint16_t j = 0; j < Columns; j += kSide) {
    ActivateStrip<Clamp, Columns>(input + j, probability, origin + j, weighted + j, row, scales,
                                  rows, limit, save, writeRow, applyWeight);
  }
}

template <uint32_t Columns>
__simd_callee__ inline void QuantizeStrip(__ubuf__ float* weighted, __ubuf__ fp8_e4m3fn_t* output,
                                          __ubuf__ uint8_t* scales, uint16_t rows) {
  MaskReg all = CreateMask<float, MaskPattern::ALL>();
  RegTensor<float> maximum, value;
  RegTensor<uint32_t> coefficient, encoded, inverse, first, low, high;
  Duplicate(coefficient, SwigluGroupQuantMx::FP8_E4M3_MAX);
  for (uint16_t group = 0; group < 2; ++group) {
    uint16_t begin = group * 32;
    uint16_t end = rows < begin + 32 ? rows : begin + 32;
    LoadAlign(maximum, weighted + kSide * Columns + group * Columns);
    SwigluGroupQuantAxis1::EncodeMxScale(encoded, inverse, maximum, coefficient, all);
    if (group == 0) {
      first = encoded;
    } else {
      // [ceil(rows/64), width, 2], including a zero code for a missing second group.
      Interleave(low, high, first, encoded);
      StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(scales, (RegTensor<uint8_t>&)low, all);
      StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(scales + kSide, (RegTensor<uint8_t>&)high, all);
    }
    for (uint16_t i = begin; i < end; ++i) {
      LoadAlign(value, weighted + i * Columns);
      SwigluGroupQuantAxis1::QuantizeAndStore(value, (RegTensor<float>&)inverse, output, all, i * Columns);
    }
  }
}

template <uint32_t Columns>
__simd_vf__ inline void ColumnQuant(__ubuf__ float* weighted, __ubuf__ fp8_e4m3fn_t* output,
                                    __ubuf__ uint8_t* scales, uint16_t rows) {
  for (uint16_t j = 0; j < Columns; j += kSide) {
    QuantizeStrip<Columns>(weighted + j, output + j, scales + 2 * j, rows);
  }
}

template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR address) {
  GlobalTensor<T> tensor;
  tensor.SetGlobalBuffer((__gm__ T*)address);
  return tensor;
}

constexpr uint32_t kRowElements = 8192;

#ifdef HMC_MX_INDEXED_FORWARD
constexpr uint32_t kRowUbBytes = 2 * (2 * kRowElements * sizeof(bfloat16_t) +
    kRowElements / kSide * sizeof(float) + kRowElements + kRowElements / 32);
__simd_callee__ inline void LoadWeightedPair(RegTensor<float>& x, RegTensor<float>& y, __ubuf__ bfloat16_t* input,
                                             uint16_t width, RegTensor<float>& p, MaskReg& all, float limit) {
  RegTensor<bfloat16_t> packed;
  RegTensor<float> gate0, gate1, up0, up1, even, odd;
  // Layout ONE needs the odd B16 mask bits. A B32 mask zeroes those lanes.
  MaskReg both = CreateMask<bfloat16_t, MaskPattern::ALL>();
  SwigluGroupQuantAxis1::LoadInput(packed, gate0, gate1, input, both);
  SwigluGroupQuantAxis1::LoadInput(packed, up0, up1, input + width, both);
  ActivateLane<true>(gate0, up0, even, all, limit);
  Mul(even, even, p, all);
  ActivateLane<true>(gate1, up1, odd, all, limit);
  Mul(odd, odd, p, all);
  // Return to the original contiguous lanes before the 8 -> 16 -> 32 reduction.
  Interleave(x, y, even, odd);
}

__simd_callee__ inline void PairIndices(RegTensor<uint32_t>& compact, RegTensor<uint32_t>& lower,
                                        RegTensor<uint32_t>& upper, MaskReg& all) {
  RegTensor<uint32_t> index, bits, base, lane;
  Arange(reinterpret_cast<RegTensor<int32_t>&>(index), static_cast<int32_t>(0));
  Duplicate(bits, static_cast<uint32_t>(2));
  AscendC::Reg::And(base, index, bits, all);
  AscendC::Reg::ShiftLefts(base, base, static_cast<int16_t>(3), all);
  Duplicate(bits, static_cast<uint32_t>(1));
  AscendC::Reg::And(lane, index, bits, all);
  AscendC::Reg::Add(compact, base, lane, all);
  ShiftRights(lower, index, static_cast<int16_t>(5), all);
  Adds(upper, lower, static_cast<uint32_t>(2), all);
}

__simd_callee__ inline void PairMaxima(RegTensor<float>& maximum, RegTensor<float>& x, RegTensor<float>& y,
                                       RegTensor<uint32_t>& compact, MaskReg& all) {
  RegTensor<float> ax, ay, xBlocks, yBlocks, even, odd, pairs, sparse;
  Abs(ax, x, all);
  Abs(ay, y, all);
  ReduceDataBlock<ReduceType::MAX>(xBlocks, ax, all);
  ReduceDataBlock<ReduceType::MAX>(yBlocks, ay, all);
  DeInterleave(even, odd, xBlocks, yBlocks);
  Max(pairs, even, odd, all);
  DeInterleave(even, odd, pairs, pairs);
  Max(sparse, even, odd, all);
  // The four valid maxima are at lanes 0, 1, 16, 17 after the two shuffles.
  Gather(reinterpret_cast<RegTensor<uint32_t>&>(maximum),
         reinterpret_cast<RegTensor<uint32_t>&>(sparse), compact);
}

__simd_vf__ inline void PairedRows(__ubuf__ bfloat16_t* input, __ubuf__ float* probability,
                                   __ubuf__ fp8_e4m3fn_t* row, __ubuf__ uint8_t* scales,
                                   uint16_t rows, uint16_t width, float limit) {
  MaskReg all = CreateMask<float, MaskPattern::ALL>();
  uint32_t groups = 4;
  MaskReg four = UpdateMask<uint32_t>(groups);
  RegTensor<uint32_t> compact, lower, upper;
  PairIndices(compact, lower, upper, all);
  UnalignReg stream;
  for (uint16_t i = 0; i < rows; ++i) {
    RegTensor<float> p;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(p, probability + i);
    for (uint16_t j = 0; j < width / (2 * kSide); ++j) {
      const uint32_t start = j * 2 * kSide;
      RegTensor<float> x, y, maximum;
      LoadWeightedPair(x, y, input + 2 * i * width + start, width, p, all, limit);
      PairMaxima(maximum, x, y, compact, all);
      RegTensor<uint32_t> encoded, inverse, expanded;
      RegTensor<uint32_t> coefficient;
      Duplicate(coefficient, SwigluGroupQuantMx::FP8_E4M3_MAX);
      SwigluGroupQuantAxis1::EncodeMxScale(encoded, inverse, maximum, coefficient, four);
      auto dest = row + i * width + start;
      auto& scale = reinterpret_cast<RegTensor<float>&>(expanded);
      Gather(expanded, inverse, lower);
      SwigluGroupQuantAxis1::QuantizeAndStore(x, scale, dest, all, 0);
      Gather(expanded, inverse, upper);
      SwigluGroupQuantAxis1::QuantizeAndStore(y, scale, dest + kSide, all, 0);
      RegTensor<uint16_t> halves;
      RegTensor<uint8_t> codes;
      Pack(halves, encoded);
      Pack(codes, halves);
      StoreUnAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(scales, codes, stream, 4);
    }
  }
  StoreUnAlignPost(scales, stream, 0);
}
#endif

__aicore__ inline void RunRowVector(__ubuf__ bfloat16_t* x, __ubuf__ float* p, __ubuf__ fp8_e4m3fn_t* y,
                                   __ubuf__ uint8_t* scales, uint16_t rows, uint16_t width, float limit,
                                   bool pairRows) {
#ifdef HMC_MX_INDEXED_FORWARD
  if (pairRows && limit > 0.0F && width % kReplayColumns == 0 && GetUBSizeInBytes() >= kRowUbBytes) {
    VF_CALL<PairedRows>(x, p, y, scales, rows, width, limit);
    return;
  }
#else
  (void)pairRows;
#endif
  if (limit > 0.0F) {
    VF_CALL<Rows<true>>(x, p, y, scales, rows, width, limit);
  } else {
    VF_CALL<Rows<false>>(x, p, y, scales, rows, width, limit);
  }
}

__aicore__ inline void RunRows(TPipe& pipe, int64_t count, uint32_t width, uint32_t worker, uint32_t workers,
                               float limit, GM_ADDR source, GM_ADDR probability, GM_ADDR row, GM_ADDR rowScale,
                               bool pairRows) {
  constexpr uint32_t inputBytes = 2 * kRowElements * sizeof(bfloat16_t);
  TQue<QuePosition::VECIN, 1> inputs;
  TQue<QuePosition::VECOUT, 1> outputs;
  pipe.InitBuffer(inputs, 2, inputBytes + kRowElements / kSide * sizeof(float));
  pipe.InitBuffer(outputs, 2, kRowElements + kRowElements / 32);
  const uint32_t step = kRowElements / width;
  for (int64_t m = worker * step; m < count; m += workers * step) {
    const uint16_t rows = count - m < step ? count - m : step;
    const uint32_t elements = rows * width;
    auto in = inputs.AllocTensor<uint8_t>();
    DataCopy(in.ReinterpretCast<bfloat16_t>(), Global<bfloat16_t>(source)[2 * m * width], 2 * elements);
    DataCopyExtParams prob{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> noPad{false, 0, 0, 0};
    DataCopyPad(in[inputBytes].ReinterpretCast<float>(), Global<float>(probability)[m], prob, noPad);
    inputs.EnQue(in);
    in = inputs.DeQue<uint8_t>();
    auto out = outputs.AllocTensor<uint8_t>();
    auto data = (__ubuf__ uint8_t*)in.GetPhyAddr();
    auto dest = (__ubuf__ uint8_t*)out.GetPhyAddr();
    auto x = (__ubuf__ bfloat16_t*)data;
    auto p = (__ubuf__ float*)(data + inputBytes);
    auto y = (__ubuf__ fp8_e4m3fn_t*)dest;
    RunRowVector(x, p, y, dest + kRowElements, rows, static_cast<uint16_t>(width), limit, pairRows);
    inputs.FreeTensor(in);
    outputs.EnQue(out);
    out = outputs.DeQue<uint8_t>();
    DataCopy(Global<uint8_t>(row)[m * width], out, elements);
    DataCopyExtParams scales{1, elements / 32, 0, 0, 0};
    DataCopyPad(Global<uint8_t>(rowScale)[m * (width / 32)], out[kRowElements], scales);
    outputs.FreeTensor(out);
  }
}

constexpr uint32_t kReplayUbBytes = 178 * 1024;

template <uint32_t Columns>
__aicore__ inline void RunTiles(TPipe& pipe, int64_t count, int64_t width, uint32_t worker, uint32_t workers,
                                float limit, GM_ADDR source, GM_ADDR probability, GM_ADDR origin,
                                GM_ADDR row, GM_ADDR rowScale, GM_ADDR column, GM_ADDR columnScale) {
  constexpr uint32_t kTile = kSide * Columns;
  constexpr uint32_t inputBytes = 2 * kTile * sizeof(bfloat16_t);
  // Column replay has no row output or per-row scales.
  constexpr uint32_t columnOffset = Columns == kSide ? kTile : 0;
  constexpr uint32_t rowScaleOffset = columnOffset + kTile;
  constexpr uint32_t columnScaleOffset = rowScaleOffset + (Columns == kSide ? kSide * kScaleStride : 0);
  constexpr uint32_t originOffset = columnScaleOffset + 2 * Columns;
  TQue<QuePosition::VECIN, 1> inputs;
  TQue<QuePosition::VECOUT, 1> outputs;
  TBuf<TPosition::VECCALC> scratch;
  constexpr uint32_t inBytes = inputBytes + kSide * sizeof(float);
  constexpr uint32_t outBytes = originOffset + kTile * sizeof(float);
  constexpr uint32_t scratchBytes = (kTile + 2 * Columns) * sizeof(float);
  static_assert(Columns == kSide || 2 * (inBytes + outBytes) + scratchBytes == kReplayUbBytes);
  pipe.InitBuffer(inputs, 2, inBytes);
  pipe.InitBuffer(outputs, 2, outBytes);
  pipe.InitBuffer(scratch, scratchBytes);
  auto weighted = (__ubuf__ float*)scratch.Get<float>().GetPhyAddr();
  auto x = Global<bfloat16_t>(source);
  const int64_t cols = width / Columns;
  const int64_t tiles = (count + kSide - 1) / kSide * cols;
  for (int64_t tile = worker; tile < tiles; tile += workers) {
    const int64_t m = tile / cols * kSide, n = tile % cols * Columns;
    const uint16_t rows = count - m < kSide ? count - m : kSide;
    auto in = inputs.AllocTensor<uint8_t>();
    auto halves = in.ReinterpretCast<bfloat16_t>();
    DataCopyExtParams src{rows, Columns * sizeof(bfloat16_t),
                          static_cast<uint32_t>((2 * width - Columns) * 2), 0, 0};
    DataCopyPadExtParams<bfloat16_t> noPad{false, 0, 0, 0};
    DataCopyPad(halves, x[2 * m * width + n], src, noPad);
    DataCopyPad(halves[kTile], x[(2 * m + 1) * width + n], src, noPad);
    DataCopyExtParams prob{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> noPadP{false, 0, 0, 0};
    if (probability) {
      DataCopyPad(in[inputBytes].ReinterpretCast<float>(), Global<float>(probability)[m], prob, noPadP);
    }
    inputs.EnQue(in);
    in = inputs.DeQue<uint8_t>();
    auto out = outputs.AllocTensor<uint8_t>();
    auto data = (__ubuf__ uint8_t*)in.GetPhyAddr();
    auto dest = (__ubuf__ uint8_t*)out.GetPhyAddr();
    auto a = (__ubuf__ float*)(dest + originOffset);
    auto probAddr = (__ubuf__ float*)(data + inputBytes);
    auto rowAddr = (__ubuf__ fp8_e4m3fn_t*)dest;
    if (limit > 0.0F) {
      VF_CALL<Activate<true, Columns>>((__ubuf__ bfloat16_t*)data, probAddr, a, weighted, rowAddr,
                                       dest + rowScaleOffset, rows, limit, origin != nullptr, row != nullptr,
                                       probability != nullptr);
    } else {
      VF_CALL<Activate<false, Columns>>((__ubuf__ bfloat16_t*)data, probAddr, a, weighted, rowAddr,
                                        dest + rowScaleOffset, rows, limit, origin != nullptr, row != nullptr,
                                        probability != nullptr);
    }
    inputs.FreeTensor(in);
    if (column) {
      VF_CALL<ColumnQuant<Columns>>(weighted, (__ubuf__ fp8_e4m3fn_t*)(dest + columnOffset),
                                    dest + columnScaleOffset, rows);
    }
    outputs.EnQue(out);
    out = outputs.DeQue<uint8_t>();
    DataCopyExtParams q{rows, Columns, 0, static_cast<uint32_t>(width - Columns), 0};
    if (Columns == kSide && row) {
      DataCopyPad(Global<uint8_t>(row)[m * width + n], out, q);
      DataCopyExtParams s{rows, 2, 0, static_cast<uint32_t>(width / 32 - 2), 0};
      DataCopyPad(Global<uint8_t>(rowScale)[m * (width / 32) + n / 32], out[rowScaleOffset], s);
    }
    if (column) {
      DataCopyPad(Global<uint8_t>(column)[m * width + n], out[columnOffset], q);
      DataCopy(Global<uint8_t>(columnScale)[(tile / cols * width + n) * 2], out[columnScaleOffset], 2 * Columns);
    }
    if (origin) {
      DataCopyExtParams y{rows, Columns * sizeof(float), 0,
                            static_cast<uint32_t>((width - Columns) * 4), 0};
      DataCopyPad(Global<float>(origin)[m * width + n], out[originOffset].ReinterpretCast<float>(), y);
    }
    outputs.FreeTensor(out);
  }
}

__aicore__ inline bool SupportsWeightedRows(int64_t width, GM_ADDR probability, GM_ADDR row, GM_ADDR column,
                                           GM_ADDR origin) {
  return probability && row && !column && !origin && width > 0 && width <= kRowElements && width % kSide == 0;
}

__aicore__ inline void Run(TPipe& pipe, int64_t count, int64_t width, uint32_t worker, uint32_t workers,
                           float limit, GM_ADDR source, GM_ADDR probability, GM_ADDR origin,
                           GM_ADDR row, GM_ADDR rowScale, GM_ADDR column, GM_ADDR columnScale,
                           bool pairRows = false) {
#if (__NPU_ARCH__ == 3510)
  SetCtrlSpr<60, 60>(0);
#endif
  if (SupportsWeightedRows(width, probability, row, column, origin)) {
    RunRows(pipe, count, width, worker, workers, limit, source, probability, row, rowScale, pairRows);
    return;
  }
#ifdef HMC_MX_INDEXED_BACKWARD
  if (width > 0 && width <= UINT32_MAX / sizeof(float) && width % kReplayColumns == 0 &&
      worker < workers && probability && origin && !row && column && columnScale &&
      GetUBSizeInBytes() >= kReplayUbBytes) {
    RunTiles<kReplayColumns>(pipe, count, width, worker, workers, limit, source, probability, origin,
                             row, rowScale, column, columnScale);
    return;
  }
#endif
  RunTiles<kSide>(pipe, count, width, worker, workers, limit, source, probability, origin,
                  row, rowScale, column, columnScale);
}
}  // namespace MulticoreMx::weighted
#endif
