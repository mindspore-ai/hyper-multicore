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

void test_exception_report_configuration() {
  using hyper_multicore::shmem::runtime::ExceptionReport;
  constexpr auto *key = "SHMEM_EXCEPTION_REPORT";
  const struct {
    const char *level;
    ExceptionReport expected;
  } cases[] = {{nullptr, ExceptionReport::Debug}, {"OFF", ExceptionReport::Off},
               {"INFO", ExceptionReport::Info}, {"DEBUG", ExceptionReport::Debug}};
  setenv("SHMEM_LOG_LEVEL", "ERROR", 1);
  for (const auto &entry : cases) {
    unsetenv(key);
    if (entry.level != nullptr) setenv(key, entry.level, 1);
    const auto config = LoadConfigFromEnvironment();
    check(config.ok() && config.value().exception_report == entry.expected, "wrong exception report level");
  }
  for (const auto *invalid : {"", "debug", "WARN"}) {
    setenv(key, invalid, 1);
    const auto result = LoadConfigFromEnvironment();
    check(!result.ok() && result.error().error_code == ErrorCode::InvalidConfig &&
          result.error().message.find(key) != std::string::npos, "invalid exception report level accepted");
  }
  unsetenv(key);
  unsetenv("SHMEM_LOG_LEVEL");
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
    const uint32_t expected_qps = entry.expected == DataEngine::MteUdma ? 2U : 1U;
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
#ifdef HP_SHMEM_ASCEND950
  constexpr uint32_t default_qps = 2;
#else
  constexpr uint32_t default_qps = 1;
#endif
  check(LoadConfigFromEnvironment().value().udma_qp_count == default_qps, "wrong default QP count");
#ifdef HP_SHMEM_ASCEND950
  check(LoadConfigFromEnvironment(8).value().udma_qp_count == 8, "ignored managed QP default");
  check(!LoadConfigFromEnvironment(3).ok(), "invalid managed QP count accepted");
  setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "2", 1);
  check(LoadConfigFromEnvironment(8).value().udma_qp_count == 2, "explicit QP count must win");
  unsetenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM");
#else
  check(LoadConfigFromEnvironment(8).value().udma_qp_count == 1, "managed default requires Ascend 950");
#endif
  setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte", 1);
  check(LoadConfigFromEnvironment().value().udma_qp_count == 1, "MTE default must use one QP");
  check(LoadConfigFromEnvironment(8).value().udma_qp_count == 1, "MTE must ignore managed UDMA defaults");
}

void test_udma_local_route() {
  constexpr auto route = "HYPER_MULTICORE_SHMEM_UDMA_LOCAL_ROUTE";
  setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma", 1);
  check(!LoadConfigFromEnvironment().value().udma_local_mesh, "default must keep SDK routing");
  setenv(route, "auto", 1);
  check(!LoadConfigFromEnvironment().value().udma_local_mesh, "auto must keep SDK routing");
  setenv(route, "unknown", 1);
  check(!LoadConfigFromEnvironment().ok(), "invalid local route was accepted");
  setenv(route, "mesh", 1);
#ifdef HP_SHMEM_ASCEND950
  setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "8", 1);
  const auto config = LoadConfigFromEnvironment();
  check(config.ok() && config.value().udma_local_mesh && config.value().udma_qp_count == 8,
        "mesh must preserve the configured QP count");
  unsetenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM");
#else
  check(!LoadConfigFromEnvironment().ok(), "mesh requires Ascend 950");
#endif
  setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte", 1);
  check(!LoadConfigFromEnvironment().ok(), "MTE must reject the UDMA mesh policy");
  unsetenv(route);
}

}  // namespace

int main() {
  unsetenv("HYPER_MULTICORE_SHMEM_UDMA_LOCAL_ROUTE");
  unsetenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM");
  unsetenv("HYPER_MULTICORE_SHMEM_HEAP_SIZE");
  unsetenv("HYPER_MULTICORE_SHMEM_TIMEOUT_SEC");
  unsetenv("HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT");
  try {
    unsetenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE");
    test_exception_report_configuration();
    test_data_engine_configuration();
    test_udma_qp_configuration();
    test_udma_local_route();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
