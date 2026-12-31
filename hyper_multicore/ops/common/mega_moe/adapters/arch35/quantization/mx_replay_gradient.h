// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_REPLAY_GRADIENT_H_
#define HYPER_MULTICORE_MX_REPLAY_GRADIENT_H_

// Included by the indexed backward quantization worker, after the locked group-quant headers.
namespace MulticoreMx::weighted {
constexpr uint32_t kReplayGradient = 1U << 24;
// The producer also writes the routed gradient ports owned by the task paired with it.
// These ports belong to the preweighted indexed backward ABI (graph._declare_backward_experts).
enum ReplayPort : uint32_t {
  ACTIVATION_COLUMN = 5, DA = 8, UP = 9, DZ_ROW = 10, GROUPS = 19, ACTIVATION_SCALE = 24,
  DZ_ROW_SCALE = 26, DZ_COLUMN = 27, DZ_COLUMN_SCALE = 28, DESCRIPTORS = 32
};
constexpr uint32_t kReplayGradientUb = 208 * 1024;
constexpr uint32_t kTile = kSide * kReplayColumns;
// Keep the weighted tile above the low 8 KiB through the indexed worker fence.
constexpr uint32_t kReplayHeadroom = 8192;
constexpr uint32_t kProductBytes = kTile * sizeof(float);
constexpr uint32_t kScaleOffset = kProductBytes + kTile;

__simd_vf__ inline void ScanReplayColumns(__ubuf__ float* weighted, uint16_t rows) {
  MaskReg all = CreateMask<float, MaskPattern::ALL>();
  for (uint16_t j = 0; j < kReplayColumns; j += kSide) {
    RegTensor<float> value, maximum;
    Duplicate(maximum, 0.0F, all);
    for (uint16_t i = 0; i < rows; ++i) {
      LoadAlign(value, weighted + i * kReplayColumns + j);
      Abs(value, value, all);
      Max(maximum, maximum, value, all);
      if (i == 31) {
        StoreAlign(weighted + kTile + j, maximum, all);
        Duplicate(maximum, 0.0F, all);
      }
    }
    if (rows < 32) {
      StoreAlign(weighted + kTile + j, maximum, all);
      Duplicate(maximum, 0.0F, all);
    }
    StoreAlign(weighted + kTile + kReplayColumns + j, maximum, all);
  }
}

struct ReplayOutput {
  TBuf<TPosition::VECCALC> scratch;
  TQue<QuePosition::VECOUT, 1> outputs;
  AscendC::LocalTensor<uint8_t> tile;
  GM_ADDR column = nullptr;
  GM_ADDR scales = nullptr;
  GM_ADDR products = nullptr;
  uint32_t width = 0;

  __aicore__ inline void Init(TPipe& pipe, GM_ADDR values, GM_ADDR codes, GM_ADDR terms, uint32_t columns) {
    width = columns;
    column = values;
    scales = codes;
    products = terms;
    pipe.InitBuffer(scratch, kReplayHeadroom + (kTile + 2 * kReplayColumns) * sizeof(float));
    pipe.InitBuffer(outputs, 1, kScaleOffset + 2 * kReplayColumns);
  }

  __aicore__ inline void Begin(__ubuf__ float*& weighted, __ubuf__ float*& product) {
    tile = outputs.AllocTensor<uint8_t>();
    product = (__ubuf__ float*)tile.GetPhyAddr();
    weighted = (__ubuf__ float*)scratch.Get<uint8_t>()[kReplayHeadroom].GetPhyAddr();
  }

  __aicore__ inline void Publish(int64_t m, int64_t n, uint16_t rows) {
    auto weighted = (__ubuf__ float*)scratch.Get<uint8_t>()[kReplayHeadroom].GetPhyAddr();
    auto dest = (__ubuf__ uint8_t*)tile.GetPhyAddr();
    VF_CALL<ScanReplayColumns>(weighted, rows);
    VF_CALL<ColumnQuant<kReplayColumns>>(weighted, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(dest + kProductBytes),
                                         dest + kScaleOffset, rows);
    outputs.EnQue(tile);
    auto out = outputs.DeQue<uint8_t>();
    DataCopyExtParams q{rows, kReplayColumns, 0, width - kReplayColumns, 0};
    DataCopyPad(Global<uint8_t>(column)[m * width + n], out[kProductBytes], q);
    DataCopy(Global<uint8_t>(scales)[(m / kSide * width + n) * 2], out[kScaleOffset], 2 * kReplayColumns);
    DataCopyExtParams p{rows, kReplayColumns * sizeof(float), 0,
                        static_cast<uint32_t>((width - kReplayColumns) * sizeof(float)), 0};
    DataCopyPad(Global<float>(products)[m * width + n], out.ReinterpretCast<float>(), p);
    outputs.FreeTensor(out);
  }
};

// Match ProcessGradWeightReuseUb: identical worker split, batch size and full-row AR tree.
__aicore__ inline __attribute__((noinline)) void ReduceReplay(TPipe& pipe, GM_ADDR products, GM_ADDR dp,
                                                              int64_t count, const MxQuantDescriptor& r) {
  const uint32_t width = r.columns / 2;
  const uint32_t batch = kTile / width;
  const int64_t id = r.worker_index, workers = r.worker_count;
  const int64_t rem = count % workers;
  const int64_t first = id * (count / workers) + (id < rem ? id : rem);
  const int64_t last = first + count / workers + (id < rem ? 1 : 0);
  if (first == last) return;
  TQue<QuePosition::VECIN, 1> inputs;
  TQue<QuePosition::VECOUT, 1> outputs;
  pipe.InitBuffer(inputs, 2, batch * width * sizeof(float));
  pipe.InitBuffer(outputs, 2, kSide * sizeof(float));
  for (int64_t m = first; m < last; m += batch) {
    uint32_t rows = last - m < batch ? static_cast<uint32_t>(last - m) : batch;
    auto in = inputs.AllocTensor<float>();
    DataCopy(in, Global<float>(products)[m * width], rows * width);
    inputs.EnQue(in);
    auto values = inputs.DeQue<float>();
    auto sums = outputs.AllocTensor<float>();
    const uint32_t shape[] = {rows, width};
    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
        sums, values, values.ReinterpretCast<uint8_t>(), shape, true);
    inputs.FreeTensor(values);
    outputs.EnQue(sums);
    auto out = outputs.DeQue<float>();
    DataCopyExtParams cp{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPad(Global<float>(dp)[m], out, cp);
    outputs.FreeTensor(out);
  }
}

__aicore__ inline __attribute__((noinline)) void ProduceReplay(
    TPipe& pipe, const MxQuantDescriptor& r, GM_ADDR* ports, GM_ADDR p, GM_ADDR terms, GM_ADDR dp,
    int64_t start, int64_t count) {
  SwigluBackwardGroupQuantWithDualAxisMxTilingData tiling{};
  MxSwiGLUGradTiling(tiling, r, count);
  const int64_t width = r.columns;
  tiling.dimN = width;
  tiling.tileN = kReplayColumns;
  tiling.nTiles = width / kReplayColumns;
  tiling.gradWeightTileH = width;
  tiling.gradWeightTileTokens = kTile / width;
  const int64_t index = start * width;
  const int64_t scale = (start / kSide + r.expert_index) * width * 2;
  ReplayOutput output;
  output.Init(pipe, ports[ACTIVATION_COLUMN] + index, ports[ACTIVATION_SCALE] + scale, terms, r.columns);
  SwigluBackwardGroupQuantWithDualAxisMx::SwigluBackwardGroupQuantWithDualAxisMxBase<
      bfloat16_t, fp8_e4m3fn_t, float, TPL_MODE_ROTATE, false, true, true, float> op(&tiling, &pipe, r.worker_index);
  op.Init(ports[UP] + 2 * index * sizeof(bfloat16_t), ports[DA] + index * sizeof(bfloat16_t), p, terms,
          nullptr, nullptr, dp, ports[DZ_ROW] + index * 2, ports[DZ_ROW_SCALE] + index * 2 / 32,
          ports[DZ_COLUMN] + index * 2, ports[DZ_COLUMN_SCALE] + scale * 2, true);
  op.Process<true>(&output);
}

__aicore__ inline bool RoutedPorts(const MulticoreRuntime::TaskDesc& task, bool reduce) {
  const uint32_t groups = reduce ? 2 : 1;
  if (task.num_inputs != groups + 2 || task.inputs[0].input_position != UP ||
      task.inputs[groups].input_position != GROUPS || task.inputs[groups + 1].input_position != DESCRIPTORS) {
    return false;
  }
  if (reduce) {
    return task.num_outputs == 4 && task.inputs[1].input_position == DA &&
        task.outputs[0].input_position == DZ_ROW && task.outputs[1].input_position == DZ_ROW_SCALE &&
        task.outputs[2].input_position == DZ_COLUMN && task.outputs[3].input_position == DZ_COLUMN_SCALE;
  }
  return task.num_outputs == 2 && task.outputs[0].input_position == ACTIVATION_COLUMN &&
      task.outputs[1].input_position == ACTIVATION_SCALE;
}

__aicore__ inline bool ValidReplayTask(const MulticoreRuntime::TaskDesc& task, const MxQuantDescriptor& r,
                                       const __gm__ MxLaunchDescriptor* launch) {
  const bool reduce = r.task_type == MX_SWIGLU_GRAD_TASK;
  const uint32_t width = reduce ? r.columns / 2 : r.columns;
  const auto axes = reduce ? MxQuantAxes::DUAL : MxQuantAxes::COLUMN;
  if (task.extra_value_1 != (kReplayGradient | static_cast<uint32_t>(axes)) || task.task_split_value != 1 ||
      (!reduce && r.task_type != MX_SWIGLU_TASK) || !RoutedPorts(task, reduce)) {
    return false;
  }
  return r.fp32_swiglu && r.clamp_limit > 0.0F && r.probability_position &&
      width <= kTile && width % kReplayColumns == 0 && launch->buffer_count >= MX_PREWEIGHTED_BACKWARD_OPERANDS &&
      r.worker_count == 2 * launch->cube_count && r.expert_index < launch->buffer_bytes[GROUPS] / sizeof(int64_t);
}

__aicore__ inline bool ReplayBounds(const MxQuantDescriptor& r, const __gm__ MxLaunchDescriptor* launch,
                                    int64_t start, int64_t end, uint32_t width) {
  if (start < 0 || end < start || static_cast<uint64_t>(end) > r.probability_stride) return false;
  const uint64_t rows = static_cast<uint64_t>(end);
  const uint64_t scale_rows = start / kSide + r.expert_index + (end - start + kSide - 1) / kSide;
  const auto bytes = launch->buffer_bytes;
  return rows <= bytes[r.origin_position] / (width * sizeof(float)) &&
         rows <= bytes[UP] / (2 * width * sizeof(bfloat16_t)) && rows <= bytes[DA] / (width * sizeof(bfloat16_t)) &&
         rows <= bytes[ACTIVATION_COLUMN] / width && scale_rows <= bytes[ACTIVATION_SCALE] / (width * 2) &&
         rows <= bytes[DZ_ROW] / (width * 2) && rows <= bytes[DZ_ROW_SCALE] / (width * 2 / 32) &&
         rows <= bytes[DZ_COLUMN] / (width * 2) && scale_rows <= bytes[DZ_COLUMN_SCALE] / (width * 4);
}

__aicore__ inline __attribute__((noinline)) void RunReplay(
    const MxQuantDescriptor& r, GM_ADDR* ports, const __gm__ MxLaunchDescriptor* launch,
    GM_ADDR p, GM_ADDR origin, GM_ADDR dp) {
  const bool reduce = r.task_type == MX_SWIGLU_GRAD_TASK;
  const uint32_t width = reduce ? r.columns / 2 : r.columns;
  auto groups = Global<int64_t>(ports[GROUPS]);
  groups.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  const int64_t start = r.expert_index == 0 ? 0 : groups.GetValue(r.expert_index - 1);
  const int64_t end = groups.GetValue(r.expert_index);
  if (!p || !origin || !dp || !ReplayBounds(r, launch, start, end, width)) {
    AscendC::Trap();
    return;
  }
  if (end == start) return;
  const int64_t mode = AscendC::GetCtrlSpr<60, 60>();
  TPipe pipe;
  // The scratch plane normally containing unweighted activations now stores their dA products.
  GM_ADDR terms = origin + start * width * sizeof(float);
  dp += start * sizeof(float);
  if (reduce) {
    AscendC::SetCtrlSpr<60, 60>(0);
    ReduceReplay(pipe, terms, dp, end - start, r);
  } else {
    ProduceReplay(pipe, r, ports, p + start * sizeof(float), terms, dp, start, end - start);
  }
  AscendC::SetCtrlSpr<60, 60>(mode);
}
}  // namespace MulticoreMx::weighted
#endif
