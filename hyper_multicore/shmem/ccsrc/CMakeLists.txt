# -----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in
# compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the
# License.
# -----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.18)
project(hyper_multicore_shmem_torch LANGUAGES CXX)
set(HP_SHMEM_SOC_TYPE "Ascend910B" CACHE STRING "SHMEM backend device generation")
if(NOT HP_SHMEM_SOC_TYPE MATCHES "^(Ascend910B|Ascend950)$")
    message(FATAL_ERROR "Unsupported SHMEM device generation: ${HP_SHMEM_SOC_TYPE}")
endif()

# Build the new SHMEM stack host side: the runtime static library
# (runtime + CANN host adapter) and the pybind11 Torch binding module
# (hyper_multicore_shmem_torch.so). The ops kernel library built by the
# ccsrc/ops project is linked into the binding module.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/hardening.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/torch_compat.cmake)
include(CTest)

# Generate position-independent code.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Read the CANN environment.
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "Cannot find ASCEND_HOME_PATH, please run set_env.sh.")
else()
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()

# Read the aclshmem environment.
if(NOT DEFINED ENV{SHMEM_HOME_PATH})
    message(FATAL_ERROR
        "Cannot find SHMEM_HOME_PATH. Run the explicit native "
        "dependency/build workflow first.")
endif()
set(SHMEM_HOME_PATH $ENV{SHMEM_HOME_PATH})

if(NOT SHMEM_OPS_LIB OR
  NOT EXISTS "${SHMEM_OPS_LIB}")
    message(FATAL_ERROR
        "SHMEM_OPS_LIB must name the ops kernel library "
        "installed by the ccsrc/ops build. Got: "
        "'${SHMEM_OPS_LIB}'")
endif()

add_compile_options(
    -O2
    -Wno-macro-redefined -Wno-ignored-attributes
)

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
hp_detect_torch_build_contract("${Python3_EXECUTABLE}" TORCH)

set(TORCH_INCLUDE_ROOT "${TORCH_PACKAGE_ROOT}/include")
set(TORCH_NPU_INCLUDE_ROOT "${TORCH_NPU_PACKAGE_ROOT}/include")
set(TORCH_LINK_LIBRARIES
    "${TORCH_PACKAGE_ROOT}/lib/libc10.so"
    "${TORCH_PACKAGE_ROOT}/lib/libtorch.so"
    "${TORCH_PACKAGE_ROOT}/lib/libtorch_cpu.so"
    "${TORCH_PACKAGE_ROOT}/lib/libtorch_python.so"
    "${TORCH_NPU_PACKAGE_ROOT}/lib/libtorch_npu.so")

foreach(required_path IN ITEMS
    ${Python3_INCLUDE_DIRS}
    "${TORCH_INCLUDE_ROOT}"
    "${TORCH_INCLUDE_ROOT}/torch/csrc/api/include"
    "${TORCH_NPU_INCLUDE_ROOT}/torch_npu/csrc/core/npu/NPUStream.h"
    ${TORCH_LINK_LIBRARIES})
    if(NOT EXISTS "${required_path}")
        message(FATAL_ERROR
            "The active Torch environment is missing a build input: "
            "${required_path}")
    endif()
endforeach()

# Runtime and binding are compiled into one module, so they share the active
# Torch C++ ABI.
add_compile_definitions(
    _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})

# Runtime static library: allocation ledger, config, log, runtime state
# machine and the CANN host adapter. Internal to the binding module.
add_library(hyper_multicore_shmem_runtime STATIC
    runtime/allocation.cpp
    runtime/config.cpp
    runtime/log.cpp
    runtime/runtime.cpp
    cann/host.cpp
    cann/log.cpp
)
if(HP_SHMEM_SOC_TYPE STREQUAL "Ascend950")
    target_compile_definitions(hyper_multicore_shmem_runtime PUBLIC HP_SHMEM_ASCEND950)
endif()
target_include_directories(hyper_multicore_shmem_runtime PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME_PATH}/include
    ${SHMEM_HOME_PATH}/shmem/include
)
hp_enable_compile_hardening(hyper_multicore_shmem_runtime)

if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    set(multicore_test_root
        "${CMAKE_CURRENT_LIST_DIR}/../../../tests/ut")
    add_executable(hyper_multicore_shmem_native_config_test
        ${multicore_test_root}/shmem/cpp/native_config_test.cpp)
    target_include_directories(hyper_multicore_shmem_native_config_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(hyper_multicore_shmem_native_config_test PRIVATE
        hyper_multicore_shmem_runtime)
    hp_enable_compile_hardening(hyper_multicore_shmem_native_config_test)
    add_test(NAME shmem_config
        COMMAND hyper_multicore_shmem_native_config_test)

    if(HP_SHMEM_SOC_TYPE STREQUAL "Ascend950")
        add_executable(hyper_multicore_shmem_native_exception_report_test
            ${multicore_test_root}/shmem/cpp/native_exception_report_test.cpp)
        target_include_directories(hyper_multicore_shmem_native_exception_report_test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(hyper_multicore_shmem_native_exception_report_test PRIVATE
            hyper_multicore_shmem_runtime)
        hp_enable_compile_hardening(hyper_multicore_shmem_native_exception_report_test)
        add_test(NAME shmem_exception_report
            COMMAND hyper_multicore_shmem_native_exception_report_test)
        set_tests_properties(shmem_exception_report PROPERTIES TIMEOUT 10)
    endif()

    add_executable(hyper_multicore_shmem_native_log_test
        ${multicore_test_root}/shmem/cpp/native_log_test.cpp
        runtime/log.cpp
        cann/log.cpp
    )
    target_include_directories(hyper_multicore_shmem_native_log_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${ASCEND_HOME_PATH}/include
        ${SHMEM_HOME_PATH}/shmem/include
    )
    target_link_libraries(hyper_multicore_shmem_native_log_test PRIVATE
        Threads::Threads)
    hp_enable_compile_hardening(hyper_multicore_shmem_native_log_test)
    add_test(NAME shmem_log_capture
        COMMAND hyper_multicore_shmem_native_log_test capture)
    set_tests_properties(shmem_log_capture PROPERTIES TIMEOUT 10)
    foreach(log_level IN ITEMS DEBUG INFO WARN ERROR FATAL INVALID)
        string(TOLOWER ${log_level} log_level_name)
        add_test(NAME shmem_log_level_${log_level_name}
            COMMAND hyper_multicore_shmem_native_log_test ${log_level})
        set_tests_properties(shmem_log_level_${log_level_name} PROPERTIES
            ENVIRONMENT "SHMEM_LOG_LEVEL=${log_level}")
    endforeach()

    add_executable(hyper_multicore_shmem_native_device_identity_test
        ${multicore_test_root}/shmem/cpp/native_device_identity_test.cpp)
    target_include_directories(hyper_multicore_shmem_native_device_identity_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${ASCEND_HOME_PATH}/include)
    target_link_libraries(hyper_multicore_shmem_native_device_identity_test PRIVATE
        hyper_multicore_shmem_runtime
        "${SHMEM_HOME_PATH}/shmem/lib/libhyper_multicore_shmem_utils.so"
        "${SHMEM_HOME_PATH}/shmem/lib/libhyper_multicore_shmem.so"
        "${ASCEND_HOME_PATH}/lib64/libascendcl.so")
    hp_enable_compile_hardening(hyper_multicore_shmem_native_device_identity_test)
    add_test(NAME shmem_device_identity
        COMMAND hyper_multicore_shmem_native_device_identity_test)
endif()

# pybind11 Torch binding module, imported by name from Python.
add_library(hyper_multicore_shmem_torch MODULE
    bindings/torch_bindings.cpp
)
hp_apply_torch_cxx_standard(
    hyper_multicore_shmem_torch "${TORCH_CXX_STANDARD}")
set_target_properties(hyper_multicore_shmem_torch PROPERTIES
    PREFIX ""
    SUFFIX ".so"
)
target_include_directories(hyper_multicore_shmem_torch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${Python3_INCLUDE_DIRS}
    ${TORCH_INCLUDE_ROOT}
    ${TORCH_INCLUDE_ROOT}/torch/csrc/api/include
    ${TORCH_NPU_INCLUDE_ROOT}
    ${ASCEND_HOME_PATH}/include
    ${SHMEM_HOME_PATH}/shmem/include
)
target_link_libraries(hyper_multicore_shmem_torch PRIVATE
    hyper_multicore_shmem_runtime
    ${TORCH_LINK_LIBRARIES}
    "${SHMEM_HOME_PATH}/shmem/lib/libhyper_multicore_shmem_utils.so"
    "${SHMEM_HOME_PATH}/shmem/lib/libhyper_multicore_shmem.so"
    "${SHMEM_OPS_LIB}"
)
hp_enable_elf_hardening(hyper_multicore_shmem_torch)

install(TARGETS hyper_multicore_shmem_torch LIBRARY DESTINATION .)
install(CODE [[
    file(RPATH_REMOVE
        FILE "${CMAKE_INSTALL_PREFIX}/hyper_multicore_shmem_torch.so")
]])
