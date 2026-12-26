// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include "hmc_sdk/runtime/cycle_trace_recorder.h"
#include "hmc_sdk/runtime/runtime_config.hpp"

namespace MulticoreMx {

constexpr uint32_t CYCLE_TRACE_WAVE_SUBMIT = 0x10020;
constexpr uint32_t CYCLE_TRACE_TILE_FIX = 0x10021;
constexpr uint32_t CYCLE_TRACE_EXPERT_TASK_COMPLETE = 0x10024;
constexpr uint32_t CYCLE_TRACE_TILE_QUANT = 0x10025;
constexpr uint32_t CYCLE_TRACE_TILE_READY_WAIT = 0x10026;
constexpr uint32_t CYCLE_TRACE_TILE_TRIGGER = 0x10027;
constexpr uint32_t CYCLE_TRACE_TILE_FIX_TRIGGER = 0x10028;
// Column-block records store the logical N block in ownerId. The task supplies the expert.
constexpr uint32_t CYCLE_TRACE_TILE_COLUMN_BLOCK = 0x10029;

class TokenWaveTrace {
 public:
  __aicore__ inline void Bind(MulticoreRuntime::CycleTraceRecorder &recorder, GM_ADDR runtime, bool sparse) {
    recorder_ = &recorder;
    runtime_ = runtime;
    sparse_ = sparse;
  }

  __aicore__ inline MulticoreRuntime::CycleTraceRecorder *Recorder() const { return recorder_; }
  __aicore__ inline bool Sparse() const { return sparse_; }
  __aicore__ inline bool RecordsTasks() const { return recorder_ != nullptr && !sparse_; }

  __aicore__ inline uint64_t Start() const {
    return recorder_ == nullptr ? 0 : (sparse_ ? recorder_->Stamp() : recorder_->Now());
  }

  __aicore__ inline void Interval(uint32_t task, uint32_t index, uint64_t start, uint64_t end,
                                   uint32_t stage) const {
    using MulticoreRuntime::PROFILE_DESC_INVALID_ID;
    using MulticoreRuntime::getTaskProfileDescId;
    using MulticoreRuntime::getTaskProfileOwnerId;
    if (stage == PROFILE_DESC_INVALID_ID) stage = getTaskProfileDescId(runtime_, task);
    const uint32_t owner = getTaskProfileOwnerId(runtime_, task);
    if (sparse_) recorder_->RecordSparse(stage, task, index, owner, start, end);
    else recorder_->Record(stage, task, index, owner, start, end);
  }

  __aicore__ inline void FinishTask(uint32_t task, uint32_t index, uint64_t start,
                                    uint32_t stage = MulticoreRuntime::PROFILE_DESC_INVALID_ID) const {
    if (recorder_ == nullptr) return;
    const uint64_t end = sparse_ ? recorder_->Stamp() : recorder_->Now();
    Interval(task, index, start, end, stage);
  }

 private:
  MulticoreRuntime::CycleTraceRecorder *recorder_ = nullptr;
  GM_ADDR runtime_ = nullptr;
  bool sparse_ = false;
};

}  // namespace MulticoreMx
