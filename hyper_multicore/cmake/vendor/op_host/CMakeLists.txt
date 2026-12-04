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

set(FWD_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_moe/op_host)
set(BWD_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_moe_grad/op_host)
set(MHC_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_mhc/op_host)
set(MHC_GRAD_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_mhc_grad/op_host)
set(GATE_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_gate/op_host)
set(GATE_GRAD_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_gate_grad/op_host)
set(MX_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_moe_mxfp8/op_host)
set(MX_GRAD_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_moe_mxfp8_grad/op_host)
set(KDA_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_kda/op_host)
set(KDA_GRAD_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_kda_grad/op_host)
set(KDA_DEC_HOST ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_kda_decode/op_host)
set(CANN_PACKAGE_ARCH_ROOT ${ASCEND_CANN_PACKAGE_PATH})
string(APPEND CANN_PACKAGE_ARCH_ROOT "/${CMAKE_SYSTEM_PROCESSOR}-linux")
set(MHC_GRAD_TILING
    ${MHC_GRAD_HOST}/mhc_pre_sinkhorn_backward_tiling/arch22
)
set(CANN_OP_COMMON_INCLUDE
    ${CANN_PACKAGE_ARCH_ROOT}/include/op_common
)
set(CANN_OP_HOST_INCLUDE ${CANN_OP_COMMON_INCLUDE}/op_host)
set(CANN_ACLNN_INCLUDE
    ${CANN_PACKAGE_ARCH_ROOT}/include/aclnn
)
set(CANN_ACLNN_OP_INCLUDE
    ${CANN_PACKAGE_ARCH_ROOT}/include/aclnnop
)
set(CANN_ARCH_LIBRARY
    ${CANN_PACKAGE_ARCH_ROOT}/lib64
)

set(OP_SCHEMA_SOURCES
    ${FWD_HOST}/hyper_mega_moe_def.cpp
    ${FWD_HOST}/hyper_mega_moe_infershape.cpp
    ${BWD_HOST}/hyper_mega_moe_grad_def.cpp
    ${BWD_HOST}/hyper_mega_moe_grad_infershape.cpp
    ${MHC_HOST}/hyper_mega_mhc_def.cpp
    ${MHC_HOST}/hyper_mega_mhc_infershape.cpp
    ${MHC_GRAD_HOST}/hyper_mega_mhc_grad_def.cpp
    ${MHC_GRAD_HOST}/hyper_mega_mhc_grad_infershape.cpp
    ${GATE_HOST}/hyper_mega_gate_route_def.cpp
    ${GATE_HOST}/hyper_mega_gate_route_infershape.cpp
    ${GATE_GRAD_HOST}/hyper_mega_gate_route_grad_def.cpp
    ${GATE_GRAD_HOST}/hyper_mega_gate_route_grad_infershape.cpp
    ${MX_HOST}/hyper_mega_moe_mxfp8_def.cpp
    ${MX_GRAD_HOST}/hyper_mega_moe_mxfp8_grad_def.cpp
    ${KDA_HOST}/hyper_mega_kda_def.cpp
    ${KDA_GRAD_HOST}/hyper_mega_kda_grad_def.cpp
    ${KDA_DEC_HOST}/hyper_mega_kda_decode_def.cpp
)
set(OP_TILING_SOURCES
    ${FWD_HOST}/hyper_mega_moe_tiling.cpp
    ${BWD_HOST}/hyper_mega_moe_grad_tiling.cpp
    ${MHC_HOST}/hyper_mega_mhc_tiling.cpp
    ${MHC_HOST}/mhc_pre_sinkhorn_tiling/mhc_pre_sinkhorn_tiling.cpp
    ${MHC_HOST}/mhc_pre_sinkhorn_tiling/mhc_pre_sinkhorn_tiling_arch35.cpp
    ${MHC_GRAD_HOST}/hyper_mega_mhc_grad_tiling.cpp
    ${MHC_GRAD_TILING}/mhc_pre_sinkhorn_backward_arch22_tiling.cpp
    ${GATE_HOST}/hyper_mega_gate_route_tiling.cpp
    ${GATE_GRAD_HOST}/hyper_mega_gate_route_grad_tiling.cpp
    ${MX_HOST}/hyper_mega_moe_mxfp8_tiling.cpp
    ${MX_GRAD_HOST}/hyper_mega_moe_mxfp8_grad_tiling.cpp
    ${KDA_HOST}/hyper_mega_kda_tiling.cpp
    ${KDA_GRAD_HOST}/hyper_mega_kda_grad_tiling.cpp
    ${KDA_DEC_HOST}/hyper_mega_kda_decode_tiling.cpp
)

include_directories(${MX_HOST} ${MX_GRAD_HOST} ${HP_MULTICORE_SOURCE_ROOT})

function(hp_generate_op_definitions)
    set(ASCEND_COMPUTE_UNIT ${HP_MULTICORE_REGISTERED_SOCS})
    npu_op_code_gen(
        SRC ${OP_SCHEMA_SOURCES}
        PACKAGE ${package_name}
        OUT_DIR ${ASCEND_AUTOGEN_PATH}
        JOIN_OP_DEF False
        COMPILE_OPTIONS
            -I${CANN_OP_COMMON_INCLUDE}
            -I${CANN_OP_HOST_INCLUDE}
            -I${HP_MULTICORE_SOURCE_ROOT}
    )
endfunction()
hp_generate_op_definitions()

foreach(hp_soc IN LISTS HP_MULTICORE_REGISTERED_SOCS)
    set(hp_ops_ini "${ASCEND_AUTOGEN_PATH}/aic-${hp_soc}-ops-info.ini")
    if(hp_soc STREQUAL "ascend910b" OR hp_soc STREQUAL "ascend910_93")
        # CANN generates default device entries even for schemas without an AddConfig for this SoC.
        execute_process(
            COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/filter_mxfp8_ops_info.py" "${hp_ops_ini}"
            RESULT_VARIABLE hp_filter_result
        )
        if(NOT hp_filter_result STREQUAL "0")
            message(FATAL_ERROR "Failed to filter MXFP8 from ${hp_ops_ini}: ${hp_filter_result}")
        endif()
    elseif(hp_soc STREQUAL "ascend950")
        execute_process(
            COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/filter_kda_ops_info.py" "${hp_ops_ini}"
            RESULT_VARIABLE hp_kda_filter_result
        )
        if(NOT hp_kda_filter_result STREQUAL "0")
            message(FATAL_ERROR "Failed to filter MegaKda from ${hp_ops_ini}: ${hp_kda_filter_result}")
        endif()
    endif()
    if(NOT hp_soc STREQUAL ASCEND_COMPUTE_UNIT)
        set(hp_ops_info "${CMAKE_CURRENT_BINARY_DIR}/aic-${hp_soc}-ops-info.json")
        add_ops_info_target(TARGET hp_ops_info_${hp_soc}
            OPS_INFO ${hp_ops_ini}
            OUTPUT ${hp_ops_info}
        )
        install(FILES ${hp_ops_info} DESTINATION
            ${HP_VENDOR_STAGE_ROOT}/packages/vendors/hyper_multicore_nn/op_impl/ai_core/tbe/config/${hp_soc})
    endif()
endforeach()

set(ACLNN_SOURCES
    ${FWD_HOST}/op_api/aclnn_hyper_mega_moe.cpp
    ${FWD_HOST}/op_api/hyper_mega_moe.cpp
    ${BWD_HOST}/op_api/aclnn_hyper_mega_moe_grad.cpp
    ${BWD_HOST}/op_api/hyper_mega_moe_grad.cpp
    ${MHC_HOST}/op_api/aclnn_hyper_mega_mhc.cpp
    ${MHC_HOST}/op_api/hyper_mega_mhc.cpp
    ${MHC_GRAD_HOST}/op_api/aclnn_hyper_mega_mhc_grad.cpp
    ${MHC_GRAD_HOST}/op_api/hyper_mega_mhc_grad.cpp
    ${GATE_HOST}/op_api/hyper_mega_gate_route.cpp
    ${GATE_HOST}/op_api/aclnn_hyper_mega_gate_route.cpp
    ${GATE_GRAD_HOST}/op_api/aclnn_hyper_mega_gate_route_grad.cpp
    ${GATE_GRAD_HOST}/op_api/hyper_mega_gate_route_grad.cpp
    ${GATE_GRAD_HOST}/op_api/hyper_mega_gate_route_grad_post.cpp
    ${GATE_GRAD_HOST}/op_api/linear_index/linear_index.cpp
)
set_source_files_properties(${ASCEND_AUTOGEN_PATH}/aclnn_hyper_mega_kda.cpp PROPERTIES GENERATED TRUE COMPILE_OPTIONS "-fvisibility=default")
set_source_files_properties(${ASCEND_AUTOGEN_PATH}/aclnn_hyper_mega_kda_grad.cpp PROPERTIES GENERATED TRUE COMPILE_OPTIONS "-fvisibility=default")
set_source_files_properties(${ASCEND_AUTOGEN_PATH}/aclnn_hyper_mega_kda_decode.cpp PROPERTIES GENERATED TRUE COMPILE_OPTIONS "-fvisibility=default")
list(APPEND ACLNN_SOURCES
    ${MX_HOST}/op_api/aclnn_hyper_mega_moe_mxfp8.cpp
    ${MX_GRAD_HOST}/op_api/aclnn_hyper_mega_moe_mxfp8_grad.cpp
    ${ASCEND_AUTOGEN_PATH}/aclnn_hyper_mega_kda.cpp
    ${ASCEND_AUTOGEN_PATH}/aclnn_hyper_mega_kda_grad.cpp
    ${ASCEND_AUTOGEN_PATH}/aclnn_hyper_mega_kda_decode.cpp)

npu_op_library(cust_opapi ACLNN ${ACLNN_SOURCES})
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)
target_include_directories(cust_opapi PRIVATE
    ${FWD_HOST}/op_api
    ${BWD_HOST}/op_api
    ${MHC_HOST}/op_api
    ${MHC_GRAD_HOST}/op_api
    ${GATE_HOST}/op_api
    ${GATE_GRAD_HOST}/op_api
    ${ASCEND_AUTOGEN_PATH}
    ${CANN_OP_COMMON_INCLUDE}
    ${CANN_OP_HOST_INCLUDE}
    ${CANN_ACLNN_INCLUDE}
    ${CANN_ACLNN_OP_INCLUDE}
)
target_link_directories(cust_opapi PRIVATE ${CANN_ARCH_LIBRARY})
target_link_libraries(cust_opapi PRIVATE opapi_math -Wl,--no-as-needed opapi_nn -Wl,--as-needed)

hp_enable_elf_hardening(cust_opapi)

file(GLOB GROUP_PROTO_SOURCES ${ASCEND_AUTOGEN_PATH}/group_op_proto/*.cc)
file(GLOB OP_PROTO_SOURCES ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(
    ${GROUP_PROTO_SOURCES} ${OP_PROTO_SOURCES} PROPERTIES GENERATED TRUE
)
npu_op_library(cust_op_proto GRAPH
    ${OP_SCHEMA_SOURCES}
    ${GROUP_PROTO_SOURCES}
    ${OP_PROTO_SOURCES}
)
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)
target_include_directories(cust_op_proto PRIVATE
    ${FWD_HOST}
    ${BWD_HOST}
    ${MHC_HOST}
    ${MHC_GRAD_HOST}
    ${HP_MULTICORE_SOURCE_ROOT}/ops_transformer_common
    ${GATE_HOST}
    ${GATE_GRAD_HOST}
    ${CANN_OP_COMMON_INCLUDE}
    ${CANN_OP_HOST_INCLUDE}
)

hp_enable_elf_hardening(cust_op_proto)

file(GLOB FALLBACK_SOURCES ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${FALLBACK_SOURCES} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${OP_SCHEMA_SOURCES}
    ${OP_TILING_SOURCES}
    ${FALLBACK_SOURCES}
)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)
target_include_directories(cust_optiling PRIVATE
    ${FWD_HOST}
    ${BWD_HOST}
    ${MHC_HOST}
    ${MHC_HOST}/mhc_pre_sinkhorn_tiling
    ${MHC_HOST}/op_host
    ${MHC_GRAD_HOST}
    ${MHC_GRAD_HOST}/mhc_pre_sinkhorn_backward_tiling
    ${HP_MULTICORE_SOURCE_ROOT}/hyper_mega_mhc_grad/op_kernel
    ${HP_MULTICORE_SOURCE_ROOT}/ops_transformer_common
    ${GATE_HOST}
    ${GATE_GRAD_HOST}
    ${CANN_OP_COMMON_INCLUDE}
    ${CANN_OP_HOST_INCLUDE}
)
target_link_directories(cust_optiling PRIVATE ${CANN_ARCH_LIBRARY})
target_link_libraries(cust_optiling PRIVATE ops_base)
hp_enable_elf_hardening(cust_optiling)

npu_op_package_add(${package_name}
    LIBRARY cust_optiling cust_opapi cust_op_proto
)
npu_op_package_add(${package_name}
    TYPE ACLNN
    FILES
        ${MX_HOST}/op_api/aclnn_hyper_mega_moe_mxfp8.h
        ${MX_GRAD_HOST}/op_api/aclnn_hyper_mega_moe_mxfp8_grad.h
        ${FWD_HOST}/op_api/aclnn_hyper_mega_moe.h
        ${BWD_HOST}/op_api/aclnn_hyper_mega_moe_grad.h
        ${MHC_HOST}/op_api/aclnn_hyper_mega_mhc.h
        ${MHC_GRAD_HOST}/op_api/aclnn_hyper_mega_mhc_grad.h
        ${GATE_HOST}/op_api/aclnn_hyper_mega_gate_route.h
        ${GATE_GRAD_HOST}/op_api/aclnn_hyper_mega_gate_route_grad.h
        ${ASCEND_AUTOGEN_PATH}/aclnn_hyper_mega_kda.h
        ${ASCEND_AUTOGEN_PATH}/aclnn_hyper_mega_kda_grad.h
        ${ASCEND_AUTOGEN_PATH}/aclnn_hyper_mega_kda_decode.h
)
