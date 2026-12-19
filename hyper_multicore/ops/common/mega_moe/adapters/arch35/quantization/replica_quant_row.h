// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "dynamic_mx_quant/inc/kernel_utils.h"
#include "mxfp8_quant_x_row.h"

namespace MulticoreMx::replica {
__aicore__ inline int64_t MxSourcePacketWidth(int64_t hidden) {
  return (hidden + hidden / 32 + 31) / 32 * 32;
}

__aicore__ inline void UnpackMxInputRows(GM_ADDR source, GM_ADDR output, GM_ADDR scale, int64_t rows,
                                         uint32_t width, uint32_t lane, uint32_t workers) {
  const int64_t rows_per_worker = (rows + workers - 1) / workers;
  const int64_t first = lane * rows_per_worker;
  if (first >= rows) return;
  const int64_t end = first + rows_per_worker < rows ? first + rows_per_worker : rows;
  const uint32_t scale_width = width / 32;
  const uint32_t packet_width = MxSourcePacketWidth(width);
  constexpr uint32_t kUbBytes = 128 * 1024;
  if (packet_width > kUbBytes) {
    AscendC::Trap();
    return;
  }
  const uint32_t rows_in_ub = kUbBytes / packet_width;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, rows_in_ub * packet_width);
  const auto data_tile = buffer.Get<uint8_t>();
  const auto scale_tile = data_tile[rows_in_ub * width];
  AscendC::GlobalTensor<uint8_t> packets, data_output, scale_output;
  packets.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(source));
  data_output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(output));
  scale_output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(scale));
  const AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
  for (int64_t row = first; row < end; row += rows_in_ub) {
    const uint16_t block_rows = end - row < rows_in_ub ? end - row : rows_in_ub;
    AscendC::DataCopyPad(data_tile, packets[row * packet_width],
                AscendC::DataCopyExtParams{block_rows, width, packet_width - width, 0, 0}, pad);
    AscendC::DataCopyPad(scale_tile, packets[row * packet_width + width],
                AscendC::DataCopyExtParams{block_rows, scale_width, packet_width - scale_width, 0, 0}, pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    AscendC::DataCopyPad(data_output[row * width], data_tile, AscendC::DataCopyExtParams{block_rows, width, 0, 0, 0});
    AscendC::DataCopyPad(scale_output[row * scale_width], scale_tile,
                         AscendC::DataCopyExtParams{block_rows, scale_width, 0, 0, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
  }
  AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
  AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}
}  // namespace MulticoreMx::replica
