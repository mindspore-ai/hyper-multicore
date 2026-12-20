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

set(HP_ASCENDC_KERNEL_OPTIONS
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

if(EXISTS "${HP_MULTICORE_SOURCE_ROOT}/arch35/fla_npu")
    list(APPEND HP_ASCENDC_KERNEL_OPTIONS
        -I${HP_MULTICORE_SOURCE_ROOT}/arch35/catlass/include
        -I${HP_MULTICORE_SOURCE_ROOT}/arch35/fla_npu/common
        -I${HP_MULTICORE_SOURCE_ROOT}/arch35/fla_npu
    )
endif()

npu_op_kernel_options(ascendc_kernels ALL OPTIONS ${HP_ASCENDC_KERNEL_OPTIONS})

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE HyperMegaMoe
    KERNEL_DIR ./hyper_mega_moe/op_kernel
    KERNEL_FILE hyper_mega_moe.cpp
    SOC_SERIES ${ASCEND_COMPUTE_UNIT}
)
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE HyperMegaMhc
    KERNEL_DIR ./hyper_mega_mhc/op_kernel
    KERNEL_FILE hyper_mega_mhc.cpp
    SOC_SERIES ${ASCEND_COMPUTE_UNIT}
)
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE HyperMegaMoeGrad
    KERNEL_DIR ./hyper_mega_moe_grad/op_kernel
    KERNEL_FILE hyper_mega_moe_grad.cpp
    SOC_SERIES ${ASCEND_COMPUTE_UNIT}
)
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE HyperMegaMhcGrad
    KERNEL_DIR ./hyper_mega_mhc_grad/op_kernel
    KERNEL_FILE hyper_mega_mhc_grad.cpp
    SOC_SERIES ${ASCEND_COMPUTE_UNIT}
)
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE HyperMegaGateRoute
    KERNEL_DIR ./hyper_mega_gate/op_kernel
    KERNEL_FILE hyper_mega_gate_route.cpp
    SOC_SERIES ${ASCEND_COMPUTE_UNIT}
)
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE HyperMegaGateRouteGrad
    KERNEL_DIR ./hyper_mega_gate_grad/op_kernel
    KERNEL_FILE hyper_mega_gate_route_grad.cpp
    SOC_SERIES ${ASCEND_COMPUTE_UNIT}
)


if(EXISTS "${HP_MULTICORE_SOURCE_ROOT}/arch35/sources.json")
    npu_op_kernel_sources(ascendc_kernels
        OP_TYPE HyperMegaMoeMxfp8
        KERNEL_DIR ./hyper_mega_moe_mxfp8/op_kernel
        KERNEL_FILE hyper_mega_moe_mxfp8.cpp
        SOC_SERIES ${ASCEND_COMPUTE_UNIT})
    npu_op_kernel_sources(ascendc_kernels
        OP_TYPE HyperMegaMoeMxfp8Grad
        KERNEL_DIR ./hyper_mega_moe_mxfp8_grad/op_kernel
        KERNEL_FILE hyper_mega_moe_mxfp8_grad.cpp
        SOC_SERIES ${ASCEND_COMPUTE_UNIT})
    if(EXISTS "${HP_MULTICORE_SOURCE_ROOT}/arch35/fla_npu")
        npu_op_kernel_sources(ascendc_kernels
            OP_TYPE HyperMegaKda950
            KERNEL_DIR ./hyper_mega_kda_950/op_kernel
            KERNEL_FILE hyper_mega_kda_950.cpp
            SOC_SERIES ${ASCEND_COMPUTE_UNIT})
        npu_op_kernel_options(ascendc_kernels HyperMegaKda950
            OPTIONS --cce-auto-sync=off -mllvm -cce-aicore-dcci-before-kernel-end=false)
    endif()
endif()

npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
