/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "../../hyper_mega_engram/op_host/hyper_mega_engram_tiling.h"
#include "kernel_operator.h"

namespace {
using namespace AscendC;
constexpr uint32_t CHUNK = 4096;

template <typename T>
class HyperMegaEngramGradKernel {
 public:
  __aicore__ inline void Init(GM_ADDR hidden, GM_ADDR kv, GM_ADDR weight, GM_ADDR upstream, GM_ADDR rawDot,
                              GM_ADDR dot, GM_ADDR gate, GM_ADDR rstdX, GM_ADDR rstdK, GM_ADDR gradHidden,
                              GM_ADDR gradKv, GM_ADDR gradWeight, const HyperMegaEngramTilingData *data) {
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(hidden));
    kvGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(kv));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weight));
    upstreamGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(upstream));
    rawDotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rawDot));
    dotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dot));
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gate));
    rstdXGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rstdX));
    rstdKGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rstdK));
    gradHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(gradHidden));
    gradKvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradKv));
    gradWeightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradWeight));
    this->data = data;
    pipe.InitBuffer(half, CHUNK * sizeof(T));
    pipe.InitBuffer(halfOther, CHUNK * sizeof(T));
    pipe.InitBuffer(halfThird, CHUNK * sizeof(T));
    pipe.InitBuffer(firstBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(secondBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(thirdBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(productBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(weightBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(reductionBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(scalarBuffer, 8 * sizeof(float));
    this->hidden = half.Get<T>();
    key = halfOther.Get<T>();
    value = halfOther.Get<T>();
    this->upstream = halfThird.Get<T>();
    first = firstBuffer.Get<float>();
    second = secondBuffer.Get<float>();
    upstream32 = thirdBuffer.Get<float>();
    product = productBuffer.Get<float>();
    this->weight = weightBuffer.Get<float>();
    reduction = reductionBuffer.Get<float>();
    scalar = scalarBuffer.Get<float>();
  }

  __aicore__ inline void Process() {
    for (uint64_t row = GetBlockIdx(); row < data->rows; row += data->usedCores) {
      const uint64_t token = row / data->hcMult;
      const uint32_t channel = row % data->hcMult;
      const float raw = rawDotGm.GetValue(row);
      const float dot = dotGm.GetValue(row);
      const float gate = gateGm.GetValue(row);
      const float rstdX = rstdXGm.GetValue(row);
      const float rstdK = rstdKGm.GetValue(row);
      const float root = sqrt(max(abs(dot), data->clampValue));
      const float scale = rstdX * rstdK / sqrt(data->hiddenSize * 1.0f);
      const uint64_t valueBase = (token * (data->hcMult + 1) + data->hcMult) * data->hiddenSize;
      float gradGate = 0.0f;
      for (uint32_t start = 0; start < data->hiddenSize; start += CHUNK) {
        const uint32_t count = data->hiddenSize - start < CHUNK ? data->hiddenSize - start : CHUNK;
        const DataCopyExtParams copyParams(1, count * sizeof(T), 0, 0, 0);
        const DataCopyPadExtParams<T> padParams;
        DataCopyPad(upstream, upstreamGm[row * data->hiddenSize + start], copyParams, padParams);
        DataCopyPad(value, kvGm[valueBase + start], copyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        Cast(first, upstream, AscendC::RoundMode::CAST_NONE, count);
        Cast(second, value, AscendC::RoundMode::CAST_NONE, count);
        Mul(product, first, second, count);
        gradGate += Reduce(product, count);
      }
      const float gradDot = dot == 0.0f ? 0.0f : gradGate * gate * (1.0f - gate) *
        (abs(dot) > data->clampValue ? 0.5f / root : 0.0f);
      const float gradRaw = gradDot * scale;
      const float gradRstdX = gradDot * raw * rstdK / sqrt(data->hiddenSize * 1.0f);
      const float gradRstdK = gradDot * raw * rstdX / sqrt(data->hiddenSize * 1.0f);
      for (uint32_t start = 0; start < data->hiddenSize; start += CHUNK) {
        const uint32_t count = data->hiddenSize - start < CHUNK ? data->hiddenSize - start : CHUNK;
        const uint64_t hOffset = row * data->hiddenSize + start;
        const uint64_t kOffset = (token * (data->hcMult + 1) + channel) * data->hiddenSize + start;
        const DataCopyExtParams copyParams(1, count * sizeof(T), 0, 0, 0);
        const DataCopyExtParams floatParams(1, count * sizeof(float), 0, 0, 0);
        const DataCopyPadExtParams<T> padParams;
        const DataCopyPadExtParams<float> floatPadParams;
        DataCopyPad(hidden, hiddenGm[hOffset], copyParams, padParams);
        DataCopyPad(key, kvGm[kOffset], copyParams, padParams);
        DataCopyPad(upstream, upstreamGm[hOffset], copyParams, padParams);
        DataCopyPad(weight, weightGm[channel * data->hiddenSize + start], floatParams, floatPadParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        Cast(first, hidden, AscendC::RoundMode::CAST_NONE, count);
        Cast(second, key, AscendC::RoundMode::CAST_NONE, count);
        Cast(upstream32, upstream, AscendC::RoundMode::CAST_NONE, count);
        Mul(product, first, second, count);
        Muls(product, product, gradRaw, count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::SetAtomicAdd<float>();
        DataCopyPad(gradWeightGm[channel * data->hiddenSize + start], product, floatParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetAtomicNone();
        Mul(product, weight, second, count);
        Muls(product, product, gradRaw, count);
        Add(product, product, upstream32, count);
        Muls(reduction, first, gradRstdX * rstdX * rstdX * rstdX / data->hiddenSize, count);
        Add(product, product, reduction, count);
        Cast(hidden, product, AscendC::RoundMode::CAST_RINT, count);
        Store(gradHiddenGm[hOffset], hidden, count);
        Mul(product, weight, first, count);
        Muls(product, product, gradRaw, count);
        Muls(reduction, second, gradRstdK * rstdK * rstdK * rstdK / data->hiddenSize, count);
        Add(product, product, reduction, count);
        Store(gradKvGm[kOffset], product, count);
        Muls(upstream32, upstream32, gate, count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::SetAtomicAdd<float>();
        DataCopyPad(gradKvGm[valueBase + start], upstream32, floatParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetAtomicNone();
      }
    }
  }

 private:
  __aicore__ inline float Reduce(AscendC::LocalTensor<float> source, uint32_t count) {
    ReduceSum(scalar, source, reduction, count);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    return scalar.GetValue(0);
  }

  __aicore__ inline void Store(const AscendC::GlobalTensor<T> &target, AscendC::LocalTensor<T> source, uint32_t count) {
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    const DataCopyExtParams params(1, count * sizeof(T), 0, 0, 0);
    DataCopyPad(target, source, params);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
  }

  __aicore__ inline void Store(const AscendC::GlobalTensor<float> &target, AscendC::LocalTensor<float> source,
                               uint32_t count) {
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    const DataCopyExtParams params(1, count * sizeof(float), 0, 0, 0);
    DataCopyPad(target, source, params);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
  }

  const HyperMegaEngramTilingData *data;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> half, halfOther, halfThird, firstBuffer, secondBuffer, thirdBuffer,
    productBuffer, weightBuffer, reductionBuffer, scalarBuffer;
  AscendC::LocalTensor<T> hidden, key, value, upstream;
  AscendC::LocalTensor<float> first, second, upstream32, product, weight, reduction, scalar;
  AscendC::GlobalTensor<T> hiddenGm, kvGm, upstreamGm, gradHiddenGm;
  AscendC::GlobalTensor<float> weightGm, rawDotGm, dotGm, gateGm, rstdXGm, rstdKGm, gradKvGm, gradWeightGm;
};
}  // namespace

extern "C" __global__ __aicore__ void hyper_mega_engram_grad(
  GM_ADDR hidden, GM_ADDR kv, GM_ADDR weight, GM_ADDR upstream, GM_ADDR rawDot, GM_ADDR dot, GM_ADDR gate,
  GM_ADDR rstdX, GM_ADDR rstdK, GM_ADDR gradHidden, GM_ADDR gradKv, GM_ADDR gradWeight,
  GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  if (data.rows == 0) {
    return;
  }
  HyperMegaEngramGradKernel<DTYPE_HIDDEN> op;
  op.Init(hidden, kv, weight, upstream, rawDot, dot, gate, rstdX, rstdK, gradHidden, gradKv, gradWeight, &data);
  op.Process();
}
