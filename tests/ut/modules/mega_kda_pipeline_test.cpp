/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#define __aicore__
#define __gm__
#define __DAV_CUBE__
#define ASCEND_IS_AIV (vectorLane)
using GM_ADDR = uint8_t *;
static bool vectorLane = false;
namespace AscendC {
enum class HardEvent {};
template <HardEvent event> void SetFlag(uint32_t);
template <HardEvent event> void WaitFlag(uint32_t);
struct Pipe {
  uint32_t FetchEventID(HardEvent);
};
struct InvalidPlan {};
[[noreturn]] inline void Trap() { throw InvalidPlan{}; }
}  // namespace AscendC
AscendC::Pipe *GetTPipePtr();

#include "hyper_multicore/ops/common/mega_kda/state_stripe.h"
#include "hyper_multicore/ops/runtime/mixed_pipeline_worker.h"

namespace {
namespace Runtime = MulticoreRuntime;
using Stage = Runtime::TaskType;

void CheckQueue(std::vector<uint8_t> &wire, uint32_t cores, const Runtime::MixedPipelinePlan &plan) {
  auto data = wire.data();
  auto *tasks = reinterpret_cast<Runtime::TaskDesc *>(data + Runtime::getAllTasksOffset(data));
  uint32_t calls = 0;
  auto dispatch = [&](Stage, uint32_t) { ++calls; };
  for (uint32_t i = 0; i < 3 * cores; ++i) {
    vectorLane = i >= cores;
    Runtime::RunMixedPipeline(data, wire.size(), cores, vectorLane ? i - cores : i, plan, dispatch);
  }
  assert(calls == Runtime::getTaskNum(data));
  auto rejects = [&](Runtime::MixedPipelinePlan expected) {
    calls = 0;
    try {
      Runtime::RunMixedPipeline(data, wire.size(), cores, 0, expected, dispatch);
    } catch (const AscendC::InvalidPlan &) {
      return calls == 0;
    }
    return false;
  };
  assert(rejects({plan.stages, plan.stageCount, plan.jobs + 1U}));
  if (plan.stageCount > 2U) {
    assert(rejects({plan.stages + 1, plan.stageCount - 2U, plan.jobs}));
  }
  for (bool vec : {false, true}) {
    vectorLane = vec;
    const auto offset = vec ? Runtime::getVectorTaskIndexsOffset(data) : Runtime::getCubeTaskIndexsOffset(data);
    auto *ids = reinterpret_cast<uint32_t *>(data + offset);
    auto &later = tasks[ids[vec ? 2U * cores : cores]];
    const auto saved = later;
    later.task_index += 1U;
    assert(rejects(plan));
    later = saved;
    later.task_type = Stage::TASK_KDA_HALO;
    assert(rejects(plan));
    later = saved;
  }
}
}  // namespace

int main(int argc, char **argv) {
  assert(argc == 3);
  const uint32_t cores = std::stoul(argv[1]);
  const std::string direction(argv[2]);
  std::vector<uint8_t> wire(std::istreambuf_iterator<char>(std::cin), {});
  assert(!wire.empty());
  const Stage forward[] = {Stage::TASK_KDA_HALO, Stage::TASK_KDA_CONV, Stage::TASK_KDA_PREPARE,
                           Stage::TASK_KDA_STATE, Stage::TASK_KDA_FINISH};
  const Stage backward[] = {Stage::TASK_KDA_GRAD_NORM, Stage::TASK_KDA_GRAD_STATE,
                            Stage::TASK_KDA_GRAD_PREPARE, Stage::TASK_KDA_GRAD_CONV};
  const Stage decode[] = {Stage::TASK_KDA_DECODE};
  if (direction == "forward") {
    CheckQueue(wire, cores, {forward, 5, cores});
  } else if (direction == "backward") {
    CheckQueue(wire, cores, {backward, 4, cores});
  } else {
    CheckQueue(wire, cores, {decode, 1, 53});
  }
  for (uint32_t cp : {8U, 16U, 64U}) {
    const uint64_t bytes = (384U + 7U * cp) * 64ULL;
    assert(MegaKdaStateStripe::Count(32, cp, 2 * cores, false, 0, bytes) == 4);
  }
  return 0;
}
