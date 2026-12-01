/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details of the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "runtime/config.h"

namespace {

using hyper_multicore::shmem::runtime::DataEngine;
using hyper_multicore::shmem::runtime::ErrorCode;
using hyper_multicore::shmem::runtime::LoadConfigFromEnvironment;

void check(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

void test_data_engine_configuration() {
#ifdef HP_SHMEM_ASCEND950
  constexpr auto default_engine = DataEngine::MteUdma;
#else
  constexpr auto default_engine = DataEngine::Mte;
#endif
  const struct {
    const char *engine;
    DataEngine expected;
  } cases[] = {{nullptr, default_engine}, {"mte", DataEngine::Mte}, {"mte_udma", DataEngine::MteUdma}};
  for (const auto &entry : cases) {
    unsetenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE");
    if (entry.engine != nullptr) setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", entry.engine, 1);
    const auto config = LoadConfigFromEnvironment();
    check(config.ok(), "valid configuration was rejected");
    check(config.value().data_engine == entry.expected, "wrong data engine");
#ifdef HP_SHMEM_ASCEND950
    const uint32_t expected_qps = entry.expected == DataEngine::MteUdma ? 4U : 1U;
#else
    const uint32_t expected_qps = 1U;
#endif
    check(config.value().udma_qp_count == expected_qps, "wrong engine-dependent QP default");
  }
  setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "udma", 1);
  const auto invalid_engine = LoadConfigFromEnvironment();
  check(!invalid_engine.ok(), "invalid data engine was accepted");
  check(invalid_engine.error().error_code == ErrorCode::InvalidConfig, "wrong engine error category");
}

void test_udma_qp_configuration() {
  setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma", 1);
  unsetenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM");
#ifdef HP_SHMEM_ASCEND950
  constexpr uint32_t default_qps = 4;
#else
  constexpr uint32_t default_qps = 1;
#endif
  check(LoadConfigFromEnvironment().value().udma_qp_count == default_qps, "wrong default QP count");
  for (const auto *value : {"1", "2", "4"}) {
    setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", value, 1);
    const auto config = LoadConfigFromEnvironment();
    check(config.ok(), "valid QP count rejected");
    check(config.value().udma_qp_count == static_cast<uint32_t>(std::atoi(value)), "wrong QP count");
  }
  for (const auto *value : {"", "0", "3", "-1", "2x", "4294967296"}) {
    setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", value, 1);
    const auto config = LoadConfigFromEnvironment();
    check(!config.ok() && config.error().error_code == ErrorCode::InvalidConfig, "invalid QP count accepted");
  }
  setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "2", 1);
  setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte", 1);
  check(!LoadConfigFromEnvironment().ok(), "multi-QP accepted on MTE-only runtime");
  unsetenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM");
  check(LoadConfigFromEnvironment().value().udma_qp_count == 1, "MTE default must use one QP");
}

}  // namespace

int main() {
  unsetenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM");
  unsetenv("HYPER_MULTICORE_SHMEM_HEAP_SIZE");
  unsetenv("HYPER_MULTICORE_SHMEM_TIMEOUT_SEC");
  unsetenv("HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT");
  try {
    test_data_engine_configuration();
    test_udma_qp_configuration();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
