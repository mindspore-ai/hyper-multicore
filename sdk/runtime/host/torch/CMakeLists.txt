# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
cmake_minimum_required(VERSION 3.18)
project(hyper_multicore_multicore_torch LANGUAGES CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include(${CMAKE_CURRENT_LIST_DIR}/../../../cmake/hardening.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../../../cmake/torch_compat.cmake)

if(NOT HP_MULTICORE_VENDOR_ROOT OR
    NOT EXISTS "${HP_MULTICORE_VENDOR_ROOT}/op_api/include")
    message(FATAL_ERROR
        "HP_MULTICORE_VENDOR_ROOT must identify a complete "
        "hyper_multicore_nn vendor")
endif()

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

hp_detect_torch_build_contract("${Python3_EXECUTABLE}" TORCH)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/torch_cxx_standard.txt" "${TORCH_CXX_STANDARD}")
hp_detect_op_plugin_version("${TORCH_PACKAGE_ROOT}" "${TORCH_NPU_PACKAGE_ROOT}" TORCH_OP_PLUGIN_VERSION)

set(TORCH_INCLUDE_ROOT "${TORCH_PACKAGE_ROOT}/include")
set(TORCH_NPU_INCLUDE_ROOT "${TORCH_NPU_PACKAGE_ROOT}/include")
set(OP_PLUGIN_ROOT "${TORCH_NPU_INCLUDE_ROOT}/third_party/op-plugin")
set(TORCH_LINK_LIBRARIES
    "${TORCH_PACKAGE_ROOT}/lib/libc10.so"
    "${TORCH_PACKAGE_ROOT}/lib/libtorch.so"
    "${TORCH_PACKAGE_ROOT}/lib/libtorch_cpu.so"
    "${TORCH_NPU_PACKAGE_ROOT}/lib/libtorch_npu.so")

foreach(required_path IN ITEMS
    ${Python3_INCLUDE_DIRS}
    "${TORCH_INCLUDE_ROOT}"
    "${TORCH_INCLUDE_ROOT}/torch/csrc/api/include"
    "${TORCH_NPU_INCLUDE_ROOT}"
    "${OP_PLUGIN_ROOT}/op_plugin/include/npu_cpp_extension.h"
    ${TORCH_LINK_LIBRARIES})
    if(NOT EXISTS "${required_path}")
        message(FATAL_ERROR
            "The active Torch environment is missing a build input: "
            "${required_path}")
    endif()
endforeach()

set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
include("${HP_SELECTED_SOURCES}")
add_library(hyper_multicore_torch SHARED)

function(hp_enable_ascendc_extension)
    find_program(hmc_bisheng bisheng HINTS "${CANN_ROOT}/tools/bisheng_compiler/bin" REQUIRED)
    find_library(hmc_ascendc_runtime ascendc_runtime
        PATHS "${CANN_ROOT}/lib64" "${CANN_ROOT}/aarch64-linux/lib64" REQUIRED NO_DEFAULT_PATH)
    # CMake 3.18 has no NO_CACHE option for find_program/find_library.
    set(HP_BISHENG "${hmc_bisheng}" PARENT_SCOPE)
    set(HP_CANN_ROOT "${CANN_ROOT}" PARENT_SCOPE)
    target_link_libraries(hyper_multicore_torch PRIVATE "${hmc_ascendc_runtime}")
    unset(hmc_ascendc_runtime CACHE)
    unset(hmc_bisheng CACHE)
endfunction()

function(hp_add_torch_objects)
    target_sources(hyper_multicore_torch PRIVATE ${ARGN})
endfunction()

function(hp_torch_component owner)
    set(HP_COMPONENT_DIR "${HP_COMPONENT_DIR_${owner}}")
    set(HP_TORCH_TARGET "hp_torch_${owner}")
    add_library(${HP_TORCH_TARGET} OBJECT ${HP_TORCH_SOURCES_${owner}})
    hp_apply_torch_cxx_standard(${HP_TORCH_TARGET} "${TORCH_CXX_STANDARD}")
    target_compile_definitions(${HP_TORCH_TARGET} PRIVATE
        _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}
        CURRENT_VERSION=${TORCH_OP_PLUGIN_VERSION})
    target_include_directories(${HP_TORCH_TARGET} PRIVATE
        "${CANN_ROOT}/include"
        "${HP_COMPONENT_DIR}/torch"
        "${HP_COMPONENT_DIR}/ops"
        ${Python3_INCLUDE_DIRS}
        ${TORCH_INCLUDE_ROOT}
        ${TORCH_INCLUDE_ROOT}/torch/csrc/api/include
        ${TORCH_NPU_INCLUDE_ROOT}
        ${TORCH_NPU_INCLUDE_ROOT}/third_party/acl/inc
        ${OP_PLUGIN_ROOT}
        ${OP_PLUGIN_ROOT}/op_plugin/include)
    foreach(header IN LISTS HP_ACLNN_HEADERS_${owner})
        get_filename_component(filename "${header}" NAME)
        configure_file("${HP_MULTICORE_VENDOR_ROOT}/op_api/include/${filename}"
            "${CMAKE_CURRENT_BINARY_DIR}/${owner}/${filename}" COPYONLY)
    endforeach()
    target_include_directories(${HP_TORCH_TARGET} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/${owner}")
    if(HP_TORCH_EXTENSION_${owner})
        hp_apply_torch_extension("${owner}" "${HP_TORCH_EXTENSION_${owner}}")
    endif()
    target_sources(hyper_multicore_torch PRIVATE $<TARGET_OBJECTS:${HP_TORCH_TARGET}>)
    hp_enable_compile_hardening(${HP_TORCH_TARGET})
endfunction()

foreach(owner IN LISTS HP_COMPONENTS)
    hp_torch_component("${owner}")
endforeach()
target_link_directories(hyper_multicore_torch PRIVATE "${CANN_ROOT}/lib64")
target_link_libraries(hyper_multicore_torch PRIVATE
    ${TORCH_LINK_LIBRARIES}
    profapi mmpa c_sec unified_dlog ascendcl runtime)
hp_enable_elf_hardening(hyper_multicore_torch)

install(TARGETS hyper_multicore_torch DESTINATION .)
install(CODE [[
    file(RPATH_REMOVE
        FILE "${CMAKE_INSTALL_PREFIX}/libhyper_multicore_torch.so")
]])
