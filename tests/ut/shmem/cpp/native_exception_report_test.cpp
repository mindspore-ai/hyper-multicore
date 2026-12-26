/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details of the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <stdexcept>
#include <string>

#include "cann/host.h"
#include "cann/log.h"
#include "runtime/runtime.h"

namespace {

using hyper_multicore::shmem::runtime::Config;
using hyper_multicore::shmem::runtime::DataEngine;
using hyper_multicore::shmem::runtime::ErrorCode;
using hyper_multicore::shmem::runtime::ExceptionReport;
using hyper_multicore::shmem::runtime::Runtime;

struct FakeHost {
  int32_t device{0};
  bool active{false};
  bool reconnect_fails{false};
  bool report_after_finalize{false};
  bool supports_callback{true};
  bool dump_succeeds{true};
  ExceptionReport registered{ExceptionReport::Off};
  int device_queries{0};
  int reports{0};
};

FakeHost fake_host;

void check(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

void start(ExceptionReport mode, DataEngine engine = DataEngine::MteUdma) {
  const Config config{1024, 120, engine, "tcp://127.0.0.1:8662", 1, false, mode};
  auto &runtime = Runtime::Instance();
  const auto status = runtime.Initialize({0, 2}, config, config.bootstrap_endpoint_base);
  check(status.error_code == ErrorCode::Ok, "diagnostics prevented initialization");
  const auto expected = engine == DataEngine::MteUdma ? mode : ExceptionReport::Off;
  check(fake_host.registered == expected, "unexpected callback registration");
  const auto effective = fake_host.supports_callback ? expected : ExceptionReport::Off;
  check(runtime.DebugState().config.value().exception_report == effective, "wrong effective mode");
}

void stop(int expected_reports) {
  auto &runtime = Runtime::Instance();
  check(runtime.Shutdown().error_code == ErrorCode::Ok, "diagnostics prevented shutdown");
  runtime.ReportException();
  check(!fake_host.report_after_finalize, "reported outside an active lifecycle");
  check(fake_host.reports == expected_reports, "unexpected report count after shutdown");
  fake_host = {};
}

void test_reporting() {
  auto &runtime = Runtime::Instance();
  runtime.ReportException();
  start(ExceptionReport::Debug);
  check(runtime.Barrier({1, 0}).error_code == ErrorCode::Ok, "barrier failed");
  check(fake_host.device_queries == 0 && fake_host.reports == 0, "healthy barrier polled for faults");
  fake_host.device = 1;
  runtime.ReportException();
  check(fake_host.reports == 0, "dumped on a different device");
  fake_host.device = 0;
  runtime.ReportException();
  check(fake_host.reports == 1, "missed local device failure");
  stop(2);

  start(ExceptionReport::Info);
  runtime.ReportException();
  check(fake_host.device_queries == 0, "INFO queried the device");
  stop(2);

  start(ExceptionReport::Off);
  stop(0);
  start(ExceptionReport::Debug, DataEngine::Mte);
  stop(0);
}

void test_failure_and_restart() {
  fake_host.supports_callback = false;
  start(ExceptionReport::Debug);
  stop(0);

  fake_host.dump_succeeds = false;
  start(ExceptionReport::Debug);
  auto &runtime = Runtime::Instance();
  runtime.ReportException();
  check(runtime.DebugState().config.value().exception_report == ExceptionReport::Off, "failed dump still enabled");
  runtime.ReportException();
  stop(1);

  start(ExceptionReport::Debug);
  stop(1);
}

}  // namespace

// Replace the CANN boundary only. Exercise the same Runtime as the Python binding.
namespace hyper_multicore::shmem::cann::host {

runtime::Status initialize(const InitOptions &) {
  fake_host.active = true;
  return {};
}

runtime::Status reconnect() {
  if (fake_host.reconnect_fails) return {ErrorCode::CannError, -4, "transport retired"};
  return {};
}

runtime::Status abort_local(uintptr_t) {
  fake_host.active = false;
  return {};
}

runtime::Status finalize() {
  fake_host.active = false;
  return {};
}

runtime::Result<DeviceIdentity> query_device_identity() {
  return runtime::Result<DeviceIdentity>::Success({0, kBackendNpuArch, kBackendSocType});
}

runtime::Result<int32_t> query_current_device_index() {
  ++fake_host.device_queries;
  return runtime::Result<int32_t>::Success(fake_host.device);
}

bool enable_exception_report(runtime::ExceptionReport level) noexcept {
  if (fake_host.active) fake_host.registered = level;
  return fake_host.supports_callback;
}

bool report_exception() {
  ++fake_host.reports;
  if (!fake_host.active) fake_host.report_after_finalize = true;
  return fake_host.dump_succeeds;
}

void barrier_on_stream(const runtime::StreamView &) {}
runtime::Result<uintptr_t> allocate(uint64_t) { return runtime::Result<uintptr_t>::Success(0x1000); }
runtime::Result<uintptr_t> aligned_allocate(uint64_t, uint64_t) { throw std::logic_error("unexpected allocation"); }
void free_memory(uintptr_t) { throw std::logic_error("unexpected free"); }

}  // namespace hyper_multicore::shmem::cann::host

namespace hyper_multicore::shmem::cann::log {
int32_t emit(int32_t, const char *) noexcept { return 0; }
}  // namespace hyper_multicore::shmem::cann::log

int main() {
  try {
    test_reporting();
    test_failure_and_restart();
    start(ExceptionReport::Debug);
    auto &runtime = Runtime::Instance();
    const auto first = runtime.Allocate({64, 0}).value();
    check(runtime.AbortLocal({}).error_code != ErrorCode::Ok, "retired incomplete ownership");
    check(fake_host.active, "called abort on incomplete manifest");
    check(runtime.AbortLocal({{first.allocation_id, 0x1000, 64, 0}}).error_code == ErrorCode::Ok, "abort failed");
    check(!fake_host.active, "abort did not retire instance");
    start(ExceptionReport::Debug);
    const auto second = runtime.Allocate({64, 0}).value();
    check(first.allocation_id < second.allocation_id, "allocation identity reused");
    check(runtime.AbortLocal({{first.allocation_id, 0x1000, 64, 0}}).error_code != ErrorCode::Ok,
          "retired a new allocation through a stale handle");
    fake_host.device = 1;
    check(runtime.ValidateReconnect().error_code != ErrorCode::Ok, "accepted mismatched device");
    fake_host.device = 0;
    check(runtime.ValidateReconnect().error_code == ErrorCode::Ok, "rejected restored device");
    check(runtime.Reconnect().error_code == ErrorCode::Ok, "reconnect failed");
    fake_host.reconnect_fails = true;
    check(runtime.Reconnect().error_code == ErrorCode::CannError, "lost reconnect failure");
    check(runtime.Reconnect().error_code == ErrorCode::InvalidState, "retried retired transport");
    runtime.ReportException();
    check(fake_host.reports == 0, "read invalid transport during reporting");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
