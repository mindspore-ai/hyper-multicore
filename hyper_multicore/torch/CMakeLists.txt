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
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/hardening.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/torch_compat.cmake)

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

# Framework bindings link architecture-specific MoE utility providers.
# Source and numerical implementation are shared; device objects are not.
set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
find_program(ASCEND_BISHENG bisheng HINTS "${CANN_ROOT}/tools/bisheng_compiler/bin" REQUIRED)
find_library(ASCENDC_HOST_RUNTIME ascendc_runtime
    PATHS "${CANN_ROOT}/lib64" "${CANN_ROOT}/aarch64-linux/lib64" REQUIRED NO_DEFAULT_PATH)
if(NOT HP_MULTICORE_NPU_ARCHS)
    message(FATAL_ERROR "HP_MULTICORE_NPU_ARCHS must come from the build SoC selection")
endif()
set(UTILITY_SOURCE "${CMAKE_CURRENT_LIST_DIR}/../ops/common/mega_moe/utilities.asc")
set(MEGA_NEWTON_SCHULZ_SOURCE "${CMAKE_CURRENT_LIST_DIR}/../ops/hyper_mega_newton_schulz")
set(UTILITY_OBJECTS)
set(MEGA_NEWTON_SCHULZ_OBJECTS)
foreach(utility_arch IN LISTS HP_MULTICORE_NPU_ARCHS)
    if(NOT utility_arch MATCHES "^(2201|3510)$")
        message(FATAL_ERROR "Unsupported MoE utility architecture ${utility_arch}")
    endif()
    set(utility_object "${CMAKE_CURRENT_BINARY_DIR}/mega_moe_utilities_${utility_arch}.o")
    set(route_sort_options)
    set(route_sort_dependencies)
    if(utility_arch STREQUAL "3510")
        if(NOT EXISTS "${HP_ROUTE_SORT_HEADERS}/moe_init_routing_v2")
            message(FATAL_ERROR "Missing assembled Ascend950 route sort headers")
        endif()
        list(APPEND route_sort_options -DHMC_MX_INDEXED_ROUTE=1
            "-I${HP_ROUTE_SORT_HEADERS}" "-I${HP_ROUTE_SORT_HEADERS}/shared/common/include")
        file(GLOB_RECURSE route_sort_dependencies CONFIGURE_DEPENDS "${HP_ROUTE_SORT_HEADERS}/*.h")
        list(APPEND route_sort_dependencies
            "${CMAKE_CURRENT_LIST_DIR}/../ops/common/mega_moe/adapters/arch35/route_indices.h"
            "${CMAKE_CURRENT_LIST_DIR}/../ops/common/mega_moe/indexed_route_record.h")
    endif()
    add_custom_command(OUTPUT "${utility_object}"
        COMMAND "${ASCEND_BISHENG}" -x asc "--npu-arch=dav-${utility_arch}" --cce-auto-sync=off
            "-DHMC_UTILITY_SUFFIX=_arch${utility_arch}" -std=c++17 -O2 -fPIC -c "${UTILITY_SOURCE}"
            -o "${utility_object}"
            "-I${CANN_ROOT}/asc" "-I${CANN_ROOT}/asc/include"
            "-I${CANN_ROOT}/asc/include/interface" "-I${CANN_ROOT}/asc/include/utils"
            "-I${CANN_ROOT}/asc/impl" "-I${CANN_ROOT}/include"
            "-I${CANN_ROOT}/include/runtime" "-I${CANN_ROOT}/pkg_inc" "-I${CANN_ROOT}/pkg_inc/runtime"
            ${route_sort_options}
        DEPENDS "${UTILITY_SOURCE}" ${route_sort_dependencies}
            "${CMAKE_CURRENT_LIST_DIR}/../ops/common/mega_moe/contracts/mx_token_wave.h"
            "${CMAKE_CURRENT_LIST_DIR}/../ops/common/mega_moe/route_metadata.h"
            "${CMAKE_CURRENT_LIST_DIR}/../ops/common/mega_moe/route_validation.h" VERBATIM)
    set_source_files_properties("${utility_object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    list(APPEND UTILITY_OBJECTS "${utility_object}")

    set(mega_newton_schulz_flags "-DHMC_NEWTON_SCHULZ_SUFFIX=_arch${utility_arch}")
    if(utility_arch STREQUAL "3510")
        list(APPEND mega_newton_schulz_flags "-DHMC_ASCEND_950")
    endif()
    foreach(kernel IN ITEMS fused fused_newton_schulz)
        set(source "${MEGA_NEWTON_SCHULZ_SOURCE}/op_kernel/${kernel}.cpp")
        set(object
            "${CMAKE_CURRENT_BINARY_DIR}/mega_newton_schulz_${kernel}_${utility_arch}.o")
        add_custom_command(OUTPUT "${object}"
            COMMAND "${ASCEND_BISHENG}" -x asc "--npu-arch=dav-${utility_arch}"
                ${mega_newton_schulz_flags} -std=c++17 -O2 -fPIC
                -c "${source}" -o "${object}"
                "-I${CANN_ROOT}/asc" "-I${CANN_ROOT}/asc/include"
                "-I${CANN_ROOT}/asc/include/interface"
                "-I${CANN_ROOT}/asc/include/utils"
                "-I${CANN_ROOT}/asc/impl" "-I${CANN_ROOT}/include"
                "-I${CANN_ROOT}/include/runtime" "-I${CANN_ROOT}/pkg_inc"
                "-I${CANN_ROOT}/pkg_inc/runtime"
            DEPENDS "${source}" "${MEGA_NEWTON_SCHULZ_SOURCE}/params.h"
                "${MEGA_NEWTON_SCHULZ_SOURCE}/op_kernel/product.h"
                "${MEGA_NEWTON_SCHULZ_SOURCE}/op_kernel/mirror.h"
                "${MEGA_NEWTON_SCHULZ_SOURCE}/op_kernel/split_k.h"
                "${MEGA_NEWTON_SCHULZ_SOURCE}/op_kernel/schedule.h"
            VERBATIM)
        set_source_files_properties("${object}" PROPERTIES
            GENERATED TRUE EXTERNAL_OBJECT TRUE)
        list(APPEND MEGA_NEWTON_SCHULZ_OBJECTS "${object}")
    endforeach()
endforeach()

add_library(hyper_multicore_torch SHARED
    csrc/mega_moe_utilities.cpp
    ${UTILITY_OBJECTS}
    csrc/registration.cpp
    csrc/registration_mhc.cpp
    csrc/mega_mhc.cpp
    csrc/mega_moe.cpp
    csrc/mega_moe_grad.cpp
    csrc/moe_token_permute_grad.cpp
    csrc/moe_token_permute_out.cpp
    csrc/mega_moe_unpermute.cpp
    csrc/mega_gate_registration.cpp
    csrc/mega_gate.cpp
    csrc/mega_moe_mxfp8.cpp
    csrc/mega_newton_schulz.cpp
    "${MEGA_NEWTON_SCHULZ_SOURCE}/op_host/plan.cpp"
    ${MEGA_NEWTON_SCHULZ_OBJECTS})
foreach(utility_arch IN LISTS HP_MULTICORE_NPU_ARCHS)
    target_compile_definitions(hyper_multicore_torch PRIVATE
        "HMC_UTILITY_ARCH${utility_arch}=1" "HMC_NPU_ARCH${utility_arch}=1")
endforeach()
hp_apply_torch_cxx_standard(
    hyper_multicore_torch "${TORCH_CXX_STANDARD}")
# Match the active op-plugin compatibility headers.
target_compile_definitions(hyper_multicore_torch PRIVATE
    _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}
    CURRENT_VERSION=${TORCH_OP_PLUGIN_VERSION})
target_include_directories(hyper_multicore_torch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../ops
    ${Python3_INCLUDE_DIRS}
    ${TORCH_INCLUDE_ROOT}
    ${TORCH_INCLUDE_ROOT}/torch/csrc/api/include
    ${TORCH_NPU_INCLUDE_ROOT}
    ${TORCH_NPU_INCLUDE_ROOT}/third_party/acl/inc
    ${OP_PLUGIN_ROOT}
    ${OP_PLUGIN_ROOT}/op_plugin/include
    ${HP_MULTICORE_VENDOR_ROOT}/op_api/include
    "${CMAKE_CURRENT_LIST_DIR}/../ops"
    "${CANN_ROOT}/include/experiment"
    "${CANN_ROOT}/asc/include")
target_link_directories(hyper_multicore_torch PRIVATE "${CANN_ROOT}/lib64")
target_include_directories(hyper_multicore_torch BEFORE PRIVATE "${CANN_ROOT}/include")
target_link_libraries(hyper_multicore_torch PRIVATE
    ${TORCH_LINK_LIBRARIES}
    "${ASCENDC_HOST_RUNTIME}" profapi mmpa c_sec unified_dlog ascendcl runtime
    tiling_api platform)
hp_enable_elf_hardening(hyper_multicore_torch)

install(TARGETS hyper_multicore_torch DESTINATION .)
install(CODE [[
    file(RPATH_REMOVE
        FILE "${CMAKE_INSTALL_PREFIX}/libhyper_multicore_torch.so")
]])
