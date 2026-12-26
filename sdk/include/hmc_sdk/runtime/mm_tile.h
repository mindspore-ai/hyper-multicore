// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"

namespace HmcSdk {
// One FP16 fractal per operand. The caller owns the tile and completion event.
// lhs and rhs_transposed are contiguous 16x16 rows. Store an FP32 ND result.
__aicore__ inline void MatmulTile16(AscendC::TPipe &pipe, AscendC::GlobalTensor<half> lhs,
                                   AscendC::GlobalTensor<half> rhs_transposed, AscendC::GlobalTensor<float> dst) {
  constexpr uint32_t count = 16 * 16;
  AscendC::TBuf<AscendC::TPosition::A1> l1;
  AscendC::TBuf<AscendC::TPosition::A2> l0a;
  AscendC::TBuf<AscendC::TPosition::B2> l0b;
  AscendC::TBuf<AscendC::TPosition::CO1> l0c;
  pipe.InitBuffer(l1, 2 * count * sizeof(half));
  pipe.InitBuffer(l0a, count * sizeof(half));
  pipe.InitBuffer(l0b, count * sizeof(half));
  pipe.InitBuffer(l0c, count * sizeof(float));
  auto operands = l1.Get<half>();
  auto a = l0a.Get<half>();
  auto b = l0b.Get<half>();
  auto c = l0c.Get<float>();
  AscendC::DataCopy(operands, lhs, count);
  AscendC::DataCopy(operands[count], rhs_transposed, count);
  AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
  AscendC::LoadData2DParams load;
  load.repeatTimes = 1;
  load.srcStride = 1;
  AscendC::LoadData(a, operands, load);
  AscendC::LoadData(b, operands[count], load);
  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
  AscendC::MmadParams mm;
  mm.m = mm.n = mm.k = 16;
  mm.cmatrixInitVal = true;
  AscendC::Mmad(c, a, b, mm);
  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
  AscendC::FixpipeParamsV220 store;
  store.mSize = store.nSize = store.srcStride = store.dstStride = 16;
  AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(dst, c, store);
}
}  // namespace HmcSdk
