/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "../op_host/hyper_mega_engram_tiling.h"
#include "kernel_operator.h"

namespace {
using namespace AscendC;
constexpr uint32_t CHUNK = 4096;
constexpr uint32_t STATS_WINDOW = 8;

template <typename T>
class HyperMegaEngramKernel {
 public:
  __aicore__ inline void Init(GM_ADDR hidden, GM_ADDR kv, GM_ADDR weight, GM_ADDR output, GM_ADDR rawDot,
                              GM_ADDR dot, GM_ADDR gate, GM_ADDR rstdX, GM_ADDR rstdK,
                              const HyperMegaEngramTilingData *data) {
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(hidden));
    kvGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(kv));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weight));
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output));
    rawDotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rawDot));
    dotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dot));
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gate));
    rstdXGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rstdX));
    rstdKGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rstdK));
    this->data = data;
    pipe.InitBuffer(half, CHUNK * sizeof(T));
    pipe.InitBuffer(halfOther, CHUNK * sizeof(T));
    pipe.InitBuffer(firstBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(secondBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(productBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(weightBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(reductionBuffer, CHUNK * sizeof(float));
    pipe.InitBuffer(scalarBuffer, (8 + 5 * STATS_WINDOW) * sizeof(float));
    this->hidden = half.Get<T>();
    key = halfOther.Get<T>();
    value = halfOther.Get<T>();
    first = firstBuffer.Get<float>();
    second = secondBuffer.Get<float>();
    product = productBuffer.Get<float>();
    this->weight = weightBuffer.Get<float>();
    reduction = reductionBuffer.Get<float>();
    scalar = scalarBuffer.Get<float>();
    rawStats = scalarBuffer.Get<float>()[8];
    dotStats = scalarBuffer.Get<float>()[8 + STATS_WINDOW];
    gateStats = scalarBuffer.Get<float>()[8 + 2 * STATS_WINDOW];
    rstdXStats = scalarBuffer.Get<float>()[8 + 3 * STATS_WINDOW];
    rstdKStats = scalarBuffer.Get<float>()[8 + 4 * STATS_WINDOW];
  }

  __aicore__ inline void Process() {
    const uint64_t rowsPerCore = (data->rows + data->usedCores - 1) / data->usedCores;
    const uint64_t rowBegin = GetBlockIdx() * rowsPerCore;
    const uint64_t rowEnd = rowBegin + rowsPerCore < data->rows ? rowBegin + rowsPerCore : data->rows;
    uint64_t firstRow = rowBegin;
    uint32_t statsCount = 0;
    for (uint64_t row = rowBegin; row < rowEnd; ++row) {
      const uint64_t token = row / data->hcMult;
      const uint32_t channel = row % data->hcMult;
      float hiddenSquare = 0.0f;
      float keySquare = 0.0f;
      float raw = 0.0f;
      for (uint32_t start = 0; start < data->hiddenSize; start += CHUNK) {
        const uint32_t count = data->hiddenSize - start < CHUNK ? data->hiddenSize - start : CHUNK;
        const uint64_t hOffset = row * data->hiddenSize + start;
        const uint64_t kOffset = (token * (data->hcMult + 1) + channel) * data->hiddenSize + start;
        Load(hidden, hiddenGm[hOffset], count);
        Load(key, kvGm[kOffset], count);
        Load(weight, weightGm[channel * data->hiddenSize + start], count);
        Cast(first, hidden, AscendC::RoundMode::CAST_NONE, count);
        Cast(second, key, AscendC::RoundMode::CAST_NONE, count);
        Mul(product, first, first, count);
        hiddenSquare += Reduce(product, count);
        Mul(product, second, second, count);
        keySquare += Reduce(product, count);
        Mul(product, first, second, count);
        Mul(product, product, weight, count);
        raw += Reduce(product, count);
      }
      const float rstdX = 1.0f / sqrt(hiddenSquare / data->hiddenSize + data->eps);
      const float rstdK = 1.0f / sqrt(keySquare / data->hiddenSize + data->eps);
      const float dot = raw * rstdX * rstdK / sqrt(data->hiddenSize * 1.0f);
      const float root = sqrt(max(abs(dot), data->clampValue));
      scalar.SetValue(0, dot < 0.0f ? root : -root);
      Exp(scalar, scalar, 1);
      AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
      AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
      const float gate = 1.0f / (1.0f + scalar.GetValue(0));
      rawStats.SetValue(statsCount, raw);
      dotStats.SetValue(statsCount, dot);
      gateStats.SetValue(statsCount, gate);
      rstdXStats.SetValue(statsCount, rstdX);
      rstdKStats.SetValue(statsCount, rstdK);
      ++statsCount;
      if (statsCount == STATS_WINDOW) {
        FlushStats(firstRow, statsCount);
        firstRow = row + 1;
        statsCount = 0;
      }
      for (uint32_t start = 0; start < data->hiddenSize; start += CHUNK) {
        const uint32_t count = data->hiddenSize - start < CHUNK ? data->hiddenSize - start : CHUNK;
        const uint64_t hOffset = row * data->hiddenSize + start;
        const uint64_t vOffset = (token * (data->hcMult + 1) + data->hcMult) * data->hiddenSize + start;
        Load(hidden, hiddenGm[hOffset], count);
        Load(value, kvGm[vOffset], count);
        Cast(first, hidden, AscendC::RoundMode::CAST_NONE, count);
        Cast(second, value, AscendC::RoundMode::CAST_NONE, count);
        Muls(second, second, gate, count);
        Add(first, first, second, count);
        Cast(hidden, first, AscendC::RoundMode::CAST_RINT, count);
        Store(outputGm[hOffset], hidden, count);
      }
    }
    if (statsCount > 0) {
      FlushStats(firstRow, statsCount);
    }
  }

 private:
  __aicore__ inline void FlushStats(uint64_t firstRow, uint32_t count) {
    const DataCopyExtParams params(1, count * sizeof(float), 0, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(rawDotGm[firstRow], rawStats, params);
    DataCopyPad(dotGm[firstRow], dotStats, params);
    DataCopyPad(gateGm[firstRow], gateStats, params);
    DataCopyPad(rstdXGm[firstRow], rstdXStats, params);
    DataCopyPad(rstdKGm[firstRow], rstdKStats, params);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
  }

  __aicore__ inline float Reduce(AscendC::LocalTensor<float> source, uint32_t count) {
    ReduceSum(scalar, source, reduction, count);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    return scalar.GetValue(0);
  }

  __aicore__ inline void Load(AscendC::LocalTensor<T> target, const AscendC::GlobalTensor<T> &source, uint32_t count) {
    const DataCopyExtParams params(1, count * sizeof(T), 0, 0, 0);
    const DataCopyPadExtParams<T> padParams;
    DataCopyPad(target, source, params, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
  }

  __aicore__ inline void Load(AscendC::LocalTensor<float> target, const AscendC::GlobalTensor<float> &source,
                              uint32_t count) {
    const DataCopyExtParams params(1, count * sizeof(float), 0, 0, 0);
    const DataCopyPadExtParams<float> padParams;
    DataCopyPad(target, source, params, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
  }

  __aicore__ inline void Store(const AscendC::GlobalTensor<T> &target, AscendC::LocalTensor<T> source, uint32_t count) {
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    const DataCopyExtParams params(1, count * sizeof(T), 0, 0, 0);
    DataCopyPad(target, source, params);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
  }

  const HyperMegaEngramTilingData *data;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> half, halfOther, firstBuffer, secondBuffer, productBuffer, weightBuffer,
    reductionBuffer, scalarBuffer;
  AscendC::LocalTensor<T> hidden, key, value;
  AscendC::LocalTensor<float> first, second, product, weight, reduction, scalar;
  AscendC::LocalTensor<float> rawStats, dotStats, gateStats, rstdXStats, rstdKStats;
  AscendC::GlobalTensor<T> hiddenGm, kvGm, outputGm;
  AscendC::GlobalTensor<float> weightGm, rawDotGm, dotGm, gateGm, rstdXGm, rstdKGm;
};
}  // namespace

extern "C" __global__ __aicore__ void hyper_mega_engram(
  GM_ADDR hidden, GM_ADDR kv, GM_ADDR weight, GM_ADDR output, GM_ADDR rawDot, GM_ADDR dot, GM_ADDR gate,
  GM_ADDR rstdX, GM_ADDR rstdK, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  if (data.rows == 0) {
    return;
  }
  HyperMegaEngramKernel<DTYPE_HIDDEN> op;
  op.Init(hidden, kv, weight, output, rawDot, dot, gate, rstdX, rstdK, &data);
  op.Process();
}
