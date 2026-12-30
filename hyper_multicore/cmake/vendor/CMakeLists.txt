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

cmake_minimum_required(VERSION 3.16)
project(hyper_multicore_multicore_vendor LANGUAGES C CXX)

if(NOT DEFINED CMAKE_C_COMPILER_LAUNCHER OR NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(HP_VENDOR_CCACHE NAMES ccache)
    if(HP_VENDOR_CCACHE)
        foreach(language IN ITEMS C CXX)
            if(NOT DEFINED CMAKE_${language}_COMPILER_LAUNCHER)
                set(CMAKE_${language}_COMPILER_LAUNCHER "${HP_VENDOR_CCACHE}")
            endif()
        endforeach()
        message(STATUS "Vendor ccache found: ${HP_VENDOR_CCACHE}")
    endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(${CMAKE_CURRENT_LIST_DIR}/../hardening.cmake)

set(HP_MULTICORE_SOURCE_ROOT "" CACHE PATH "Assembled Multicore source root")
set(HP_SHMEM_SDK_ROOT "" CACHE PATH "Installed SHMEM SDK root")
set(HP_MULTICORE_REGISTERED_SOCS "" CACHE STRING "Series registered for this architecture")
set(HP_VENDOR_STAGE_ROOT "${CMAKE_BINARY_DIR}/stage" CACHE PATH "CANN vendor stage root")

if(NOT HP_OPERATORS)
    message(FATAL_ERROR "HP_OPERATORS must come from the build operator selection")
endif()
# Forward and gradient share a selection. MegaGate's directory omits the Route suffix.
set(hyper_mega_moe_TYPE HyperMegaMoe)
set(hyper_mega_moe_mxfp8_TYPE HyperMegaMoeMxfp8)
set(hyper_mega_mhc_TYPE HyperMegaMhc)
set(hyper_mega_gate_route_TYPE HyperMegaGateRoute)
foreach(base IN LISTS HP_OPERATORS)
    string(REPLACE "_route" "" folder "${base}")
    foreach(suffix IN ITEMS "" "_grad")
        set(op "${base}${suffix}")
        set(${op}_DIR "${folder}${suffix}")
        set(definition "${HP_MULTICORE_SOURCE_ROOT}/${${op}_DIR}/op_host/${op}_def.cpp")
        if(NOT DEFINED ${base}_TYPE OR NOT EXISTS "${definition}")
            message(FATAL_ERROR "Missing or unsupported operator definition: ${definition}")
        endif()
        list(APPEND HP_VENDOR_OPS "${op}")
    endforeach()
    set(${base}_grad_TYPE "${${base}_TYPE}Grad")
endforeach()
if(NOT HP_SHMEM_SDK_ROOT OR NOT EXISTS "${HP_SHMEM_SDK_ROOT}/include/shmem.h")
    message(FATAL_ERROR "HP_SHMEM_SDK_ROOT must identify an installed SHMEM SDK")
endif()

find_package(ASC REQUIRED)

set(package_name hyper_multicore_nn)
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${HP_VENDOR_STAGE_ROOT}
        VENDOR_NAME hyper_multicore_nn
        ENABLE_CPACK False
        ENABLE_SOURCE_PACKAGE False
        ENABLE_BINARY_PACKAGE True
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

# Conda compiler drivers may inject the active environment into every linked
# library's RPATH.  CANN's packaging targets install outside CMAKE_INSTALL_PREFIX,
# so target-level install-RPATH properties cannot remove it.  Sanitize the
# staged vendor payload after those generated install rules have run.
install(CODE "
    file(GLOB_RECURSE hp_vendor_shared_libraries
        \"${HP_VENDOR_STAGE_ROOT}/packages/vendors/hyper_multicore_nn/*.so\")
    foreach(hp_vendor_library IN LISTS hp_vendor_shared_libraries)
        file(RPATH_REMOVE FILE \"\${hp_vendor_library}\")
    endforeach()
")
