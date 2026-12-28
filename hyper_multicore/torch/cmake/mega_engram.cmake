# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set(engram_root "${CMAKE_CURRENT_LIST_DIR}/../../ops/hyper_mega_engram")
set(engram_src "${engram_root}/op_kernel/mega_engram.asc")
set(engram_obj "${CMAKE_CURRENT_BINARY_DIR}/mega_engram_2201.o")
add_custom_command(OUTPUT "${engram_obj}"
    COMMAND "${ASCEND_BISHENG}" -x asc --npu-arch=dav-2201 -std=c++17 -O3 -fPIC
        -c "${engram_src}" -o "${engram_obj}"
        "-I${CANN_ROOT}/asc" "-I${CANN_ROOT}/asc/include"
        "-I${CANN_ROOT}/asc/include/interface" "-I${CANN_ROOT}/asc/include/utils"
        "-I${CANN_ROOT}/asc/impl" "-I${CANN_ROOT}/include"
        "-I${CANN_ROOT}/include/runtime" "-I${CANN_ROOT}/pkg_inc" "-I${CANN_ROOT}/pkg_inc/runtime"
    DEPENDS "${engram_src}" "${engram_root}/params.h"
    VERBATIM)
set_source_files_properties("${engram_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
target_sources(hyper_multicore_torch PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../csrc/mega_engram.cpp" "${engram_obj}")
