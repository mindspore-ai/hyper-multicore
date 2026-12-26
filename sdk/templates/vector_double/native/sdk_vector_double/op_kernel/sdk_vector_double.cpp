// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <kernel_operator.h>

extern "C" __global__ __aicore__ void sdk_vector_double(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  AscendC::TPipe pipe;
  AscendC::TQue<AscendC::TPosition::VECIN, 1> in;
  AscendC::TQue<AscendC::TPosition::VECOUT, 1> out;
  pipe.InitBuffer(in, 1, 32 * sizeof(float));
  pipe.InitBuffer(out, 1, 32 * sizeof(float));
  AscendC::GlobalTensor<float> input, output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x), data.count);
  output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y), data.count);
  auto src = in.AllocTensor<float>();
  AscendC::DataCopy(src, input, data.count);
  in.EnQue(src);
  src = in.DeQue<float>();
  auto dst = out.AllocTensor<float>();
  AscendC::Muls(dst, src, 2.0f, data.count);
  in.FreeTensor(src);
  out.EnQue(dst);
  dst = out.DeQue<float>();
  AscendC::DataCopy(output, dst, data.count);
  out.FreeTensor(dst);
}
