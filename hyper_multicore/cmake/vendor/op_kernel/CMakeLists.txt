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

set(CANN_OP_COMMON_INCLUDE ${ASCEND_CANN_PACKAGE_PATH})
string(APPEND CANN_OP_COMMON_INCLUDE
    "/${CMAKE_SYSTEM_PROCESSOR}-linux/include/op_common"
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${HP_MULTICORE_SOURCE_ROOT}
    TILING_LIBRARY cust_optiling
)

npu_op_kernel_options(ascendc_kernels ALL OPTIONS
    -I${HP_MULTICORE_SOURCE_ROOT}
    -I${HP_MULTICORE_SOURCE_ROOT}/arch35/include
    -I${HP_MULTICORE_SOURCE_ROOT}/arch35
    -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include
    -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc
    -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/utils
    -I${CANN_OP_COMMON_INCLUDE}
    -I${HP_SHMEM_SDK_ROOT}/src
    -I${HP_SHMEM_SDK_ROOT}/include
    -I${HP_SHMEM_SDK_ROOT}/src/device
    -I${HP_MULTICORE_SOURCE_ROOT}/shmem
    -Wno-macro-redefined
    -Wno-ignored-attributes
)

foreach(op IN LISTS HP_VENDOR_OPS)
    if(op MATCHES "^hyper_mega_moe_mxfp8" AND NOT ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
        continue()
    endif()
    npu_op_kernel_sources(ascendc_kernels
        OP_TYPE ${${op}_TYPE}
        KERNEL_DIR ./${${op}_DIR}/op_kernel
        KERNEL_FILE ${op}.cpp
        SOC_SERIES ${ASCEND_COMPUTE_UNIT}
    )
endforeach()

npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
