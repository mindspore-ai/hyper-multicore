# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
project(HmcSdk VERSION 0.1.0 LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(sdk_include "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_library(core INTERFACE)
add_library(HmcSdk::core ALIAS core)
target_compile_features(core INTERFACE cxx_std_17)
target_include_directories(core INTERFACE
    "$<BUILD_INTERFACE:${sdk_include}>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

add_library(device INTERFACE)
add_library(HmcSdk::device ALIAS device)
target_link_libraries(device INTERFACE core)

install(TARGETS core device EXPORT HmcSdkTargets)
install(DIRECTORY "${sdk_include}/hmc_sdk" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")
set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/HmcSdk")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/HmcSdkConfigVersion.cmake"
                                COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
install(EXPORT HmcSdkTargets NAMESPACE HmcSdk:: FILE HmcSdkConfig.cmake DESTINATION "${config_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/HmcSdkConfigVersion.cmake" DESTINATION "${config_dir}")

include(CTest)
if(BUILD_TESTING)
    add_executable(runtime_bounds tests/runtime_bounds.cpp)
    target_link_libraries(runtime_bounds PRIVATE HmcSdk::core)
    add_test(NAME runtime_bounds COMMAND runtime_bounds)
endif()
