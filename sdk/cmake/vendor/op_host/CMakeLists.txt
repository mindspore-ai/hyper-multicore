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

set(CANN_PACKAGE_ARCH_ROOT ${ASCEND_CANN_PACKAGE_PATH})
string(APPEND CANN_PACKAGE_ARCH_ROOT "/${CMAKE_SYSTEM_PROCESSOR}-linux")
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

# CANN registers the schema union, but each translation unit has a private include path.
foreach(owner IN LISTS HP_COMPONENTS)
    set_property(SOURCE ${ACLNN_SOURCES_${owner}} APPEND PROPERTY INCLUDE_DIRECTORIES
        "${HP_UNIT_${owner}}" ${HP_API_DIRS_${owner}})
    set_property(SOURCE ${OP_SCHEMA_SOURCES_${owner}} APPEND PROPERTY INCLUDE_DIRECTORIES
        "${HP_UNIT_${owner}}" ${HP_PROTO_DIRS_${owner}})
    if(OP_TILING_SOURCES_${owner})
        set_property(SOURCE ${OP_TILING_SOURCES_${owner}} APPEND PROPERTY INCLUDE_DIRECTORIES
            "${HP_UNIT_${owner}}" ${HP_TILING_DIRS_${owner}})
    endif()
endforeach()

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
    )
endfunction()
hp_generate_op_definitions()

foreach(hp_soc IN LISTS HP_MULTICORE_REGISTERED_SOCS)
    set(hp_ops_ini "${ASCEND_AUTOGEN_PATH}/aic-${hp_soc}-ops-info.ini")
    if(HP_EXCLUDED_TYPES)
        # CANN generates default device entries even for schemas without an AddConfig for this SoC.
        execute_process(
            COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/filter_ops_info.py"
                    "${hp_ops_ini}" ${HP_EXCLUDED_TYPES}
            RESULT_VARIABLE hp_filter_result
        )
        if(NOT hp_filter_result STREQUAL "0")
            message(FATAL_ERROR "Failed to filter unselected entries from ${hp_ops_ini}: ${hp_filter_result}")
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

npu_op_library(cust_opapi ACLNN ${ACLNN_SOURCES})
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)
target_include_directories(cust_opapi PRIVATE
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
    ${CANN_OP_COMMON_INCLUDE}
    ${CANN_OP_HOST_INCLUDE}
)
target_link_directories(cust_optiling PRIVATE ${CANN_ARCH_LIBRARY})
target_link_libraries(cust_optiling PRIVATE ops_base)
hp_enable_elf_hardening(cust_optiling)

npu_op_package_add(${package_name}
    LIBRARY cust_optiling cust_opapi cust_op_proto
)
npu_op_package_add(${package_name} TYPE ACLNN FILES ${HP_ACLNN_HEADERS})
