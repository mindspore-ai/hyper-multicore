// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/indexed_route_record.h"

namespace MulticoreMx {

// One local indexed tile. Collect scattered MX data and its scales in the
// same bank, then write both streams in route order before recycling the bank.
__aicore__ inline void GatherLocalMx3584(GM_ADDR data, GM_ADDR source, GM_ADDR scale, GM_ADDR source_scale,
                                        AscendC::LocalTensor<uint32_t> records, uint32_t rows,
                                        AscendC::TPipe &pipe) {
  using AscendC::DataCopy;
  using AscendC::DataCopyPad;
  using AscendC::HardEvent;
  using AscendC::SetFlag;
  using AscendC::WaitFlag;
  constexpr uint32_t width = 3584, scales = width / 32, padded = (scales + 31) / 32 * 32;
  constexpr uint32_t batch = 6, bank = batch * (width + padded);
  static_assert(2 * bank + kDispatchTileRows * (kIndexedRecordWords + 1) * sizeof(uint32_t) <= MX_ROUTE_UB_BYTES);
  AscendC::TBuf<AscendC::TPosition::VECCALC> staging;
  pipe.InitBuffer(staging, 2 * bank);
  auto buf = staging.Get<uint8_t>();
  AscendC::GlobalTensor<uint8_t> x, xs, y, ys;
  x.SetGlobalBuffer(source);
  xs.SetGlobalBuffer(source_scale);
  y.SetGlobalBuffer(data);
  ys.SetGlobalBuffer(scale);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
  const uint32_t batches = (rows + batch - 1) / batch;
  for (uint32_t step = 0; step <= batches; ++step) {
    if (step < batches) {
      const uint32_t offset = step * batch, base = (step & 1) * bank;
      const auto event = static_cast<AscendC::TEventID>(step & 1);
      WaitFlag<HardEvent::MTE3_MTE2>(event);
      for (uint32_t i = 0; i < batch && offset + i < rows; ++i) {
        const uint64_t token = records.GetValue((offset + i) * kIndexedRecordWords);
        DataCopy(buf[base + i * width], x[token * width], width);
        DataCopyPad(buf[base + batch * width + i * padded], xs[token * scales],
                    {1, scales, 0, 0, 0}, {false, 0, 0, 0});
      }
      SetFlag<HardEvent::MTE2_MTE3>(event);
    }
    if (step != 0) {
      const uint32_t offset = (step - 1) * batch, base = ((step - 1) & 1) * bank;
      const uint32_t count = rows - offset < batch ? rows - offset : batch;
      const auto event = static_cast<AscendC::TEventID>((step - 1) & 1);
      WaitFlag<HardEvent::MTE2_MTE3>(event);
      DataCopy(y[offset * width], buf[base], count * width);
      // MTE3 advances by ceil(112 / 32) blocks in UB and exactly 112 bytes in GM.
      DataCopyPad(ys[offset * scales], buf[base + batch * width],
                  {static_cast<uint16_t>(count), scales, 0, 0, 0});
      SetFlag<HardEvent::MTE3_MTE2>(event);
    }
  }
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}
}  // namespace MulticoreMx
