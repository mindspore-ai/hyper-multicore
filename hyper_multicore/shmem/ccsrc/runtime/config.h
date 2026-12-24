/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "runtime/types.h"

namespace hyper_multicore::shmem::runtime {

inline constexpr std::string_view kHeapSizeEnv = "HYPER_MULTICORE_SHMEM_HEAP_SIZE";
inline constexpr std::string_view kExceptionReportEnv = "SHMEM_EXCEPTION_REPORT";
inline constexpr std::string_view kTimeoutEnv = "HYPER_MULTICORE_SHMEM_TIMEOUT_SEC";
inline constexpr std::string_view kDataEngineEnv = "HYPER_MULTICORE_SHMEM_DATA_ENGINE";
inline constexpr std::string_view kUdmaLocalRouteEnv = "HYPER_MULTICORE_SHMEM_UDMA_LOCAL_ROUTE";
inline constexpr std::string_view kUdmaQpNumEnv = "HYPER_MULTICORE_SHMEM_UDMA_QP_NUM";
inline constexpr std::string_view kBootstrapEndpointEnv = "HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT";

inline constexpr uint64_t kDefaultHeapSizeBytes = 1073741824ULL;
inline constexpr uint32_t kDefaultTimeoutSeconds = 120U;
inline constexpr std::string_view kDefaultBootstrapEndpoint = "tcp://127.0.0.1:8662";
inline constexpr std::size_t kMaxBootstrapEndpointBytes = 63U;

/** @brief Data engines accepted by the first Runtime release. */
enum class DataEngine : uint8_t {
  Mte,
  MteUdma,
};

inline bool IsValidUdmaQpCount(uint32_t count) {
  return count == 1 || count == 2 || count == 4 || count == 5 || count == 8 || count == 16 || count == 32;
}

/** @brief How much to collect on a fault, independent of SHMEM log filtering. */
enum class ExceptionReport : uint8_t { Off, Info, Debug };

/** @brief Validated, framework-independent Runtime configuration. */
struct Config {
  uint64_t heap_size_bytes;
  uint32_t timeout_seconds;
  DataEngine data_engine;
  std::string bootstrap_endpoint_base;
  uint32_t udma_qp_count{1U};
  bool udma_local_mesh{false};
  ExceptionReport exception_report{ExceptionReport::Debug};
};

/**
 * @brief Load HYPER_MULTICORE_SHMEM_* and SHMEM_EXCEPTION_REPORT for one Runtime lifecycle.
 *
 * @param default_udma_qp_count Per-root fallback for arch35 mte_udma when no QP count is configured.
 * @return A normalized Config, or ErrorCode::InvalidConfig for an invalid environment value.
 */
Result<Config> LoadConfigFromEnvironment(std::optional<uint32_t> default_udma_qp_count = std::nullopt);

}  // namespace hyper_multicore::shmem::runtime
