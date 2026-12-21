// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Host adapter for the installed CANN QuantBatchMatmulV3 tiler.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>

#include "base/context_builder/op_tiling_context_builder.h"
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "exe_graph/runtime/tiling_data.h"
#include "platform/platform_info.h"

namespace {
constexpr char kOperator[] = "QuantBatchMatmulV3";
using Impl = gert::OpImplKernelRegistry::OpImplFunctionsV2;
constexpr uint64_t kGroups = (1ULL << 32) | (1ULL << 16) | 32;

struct Context {
    std::shared_ptr<gert::OpImplSpaceRegistryV2> registry;
    const Impl* impl = nullptr;
    fe::PlatFormInfos platform;
    void* compile_info = nullptr;
    ~Context() {
        if (compile_info != nullptr) {
            impl->compile_info_deleter(compile_info);
        }
    }
};

struct Request {
    int64_t m, n, k;
    int32_t transpose_a, transpose_b, output_bytes;
};

struct Record {
    uint64_t key;
    uint32_t block_dim, size, workspace_count;
    std::array<uint64_t, 8> workspaces;
    std::array<uint8_t, 512> data;
};

gert::Tensor Tensor(const gert::Shape& shape, ge::DataType dtype) {
    gert::StorageShape storage;
    storage.MutableOriginShape() = shape;
    storage.MutableStorageShape() = shape;
    return gert::Tensor(storage, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, dtype);
}

int ReadRecord(gert::TilingContext* context, Record& result) {
    auto* data = context->GetRawTilingData();
    if (data->GetDataSize() > result.data.size() || context->GetWorkspaceNum() > result.workspaces.size()) {
        return -3;
    }
    result.key = context->GetTilingKey();
    result.block_dim = context->GetBlockDim();
    result.size = data->GetDataSize();
    result.workspace_count = context->GetWorkspaceNum();
    const auto* sizes = context->GetWorkspaceSizes(result.workspace_count);
    if (result.workspace_count != 0) {
        std::copy_n(sizes, result.workspace_count, result.workspaces.begin());
    }
    std::memcpy(result.data.data(), data->GetData(), result.size);
    return 0;
}

int Tile(Context& state, const Request& req, int32_t level, Record& result) {
    const bool ta = req.transpose_a != 0, tb = req.transpose_b != 0;
    const auto m = req.m, n = req.n, k = req.k;
    const auto groups = (k + 63) / 64;
    const auto dtype = req.output_bytes == 4 ? ge::DT_FLOAT : ge::DT_BF16;
    auto x = Tensor(ta ? gert::Shape{k, m} : gert::Shape{m, k}, ge::DT_FLOAT8_E4M3FN);
    auto w = Tensor(tb ? gert::Shape{n, k} : gert::Shape{k, n}, ge::DT_FLOAT8_E4M3FN);
    auto ws = Tensor(tb ? gert::Shape{n, groups, 2} : gert::Shape{groups, n, 2}, ge::DT_FLOAT8_E8M0);
    auto xs = Tensor(ta ? gert::Shape{groups, m, 2} : gert::Shape{m, groups, 2}, ge::DT_FLOAT8_E8M0);
    auto y = Tensor({m, n}, dtype);
    auto workspace = gert::ContinuousVector::Create<size_t>(result.workspaces.size());
    auto ctx = gert::OpTilingContextBuilder()
        .OpType(kOperator)
        .OpName(kOperator)
        .IOInstanceNum({1, 1, 1, 0, 0, 1}, {1})
        .InputTensors({&x, &w, &ws, &xs})
        .OutputTensors({&y})
        .AppendAttr(static_cast<int64_t>(dtype))
        .AppendAttr(ta)
        .AppendAttr(tb)
        .AppendAttr(static_cast<int64_t>(kGroups))
        .CompileInfo(state.compile_info)
        .PlatformInfo(&state.platform)
        .Deterministic(level != 0)
        .DeterministicLevel(level)
        .TilingDataSize(result.data.size())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
        .Build();
    auto* context = ctx.GetContext();
    if (context == nullptr) {
        return -2;
    }
    const auto status = state.impl->tiling(context);
    if (status != ge::GRAPH_SUCCESS) {
        return static_cast<int>(status);
    }
    return ReadRecord(context, result);
}

int ResolveImpl(Context& state, const char* hostLibrary) {
    state.registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    state.impl = state.registry ? state.registry->GetOpImpl(kOperator) : nullptr;
    if (state.impl == nullptr) {
        state.registry = std::make_shared<gert::OpImplSpaceRegistryV2>();
        const auto status = state.registry->AddSoToRegistry(gert::OppSoDesc({hostLibrary}, "built-in"));
        if (status != ge::GRAPH_SUCCESS) {
            return static_cast<int>(status);
        }
        state.impl = state.registry->GetOpImpl(kOperator);
    }
    if (state.impl == nullptr || state.impl->tiling == nullptr || state.impl->tiling_parse == nullptr ||
        state.impl->compile_info_creator == nullptr || state.impl->compile_info_deleter == nullptr) {
        return -4;
    }
    return 0;
}
}  // namespace

extern "C" void* hmc_qbmm_tiler_create(const char* soc, int32_t cubes, const char* host_library, int* status) {
    try {
        auto state = std::make_unique<Context>();
        *status = ResolveImpl(*state, host_library);
        if (*status != 0) {
            return nullptr;
        }
        fe::OptionalInfos options;
        auto& manager = fe::PlatformInfoManager::Instance();
        *status = manager.InitializePlatformInfo();
        if (*status != 0) {
            return nullptr;
        }
        *status = manager.GetPlatformInfos(soc, state->platform, options);
        if (*status != 0) {
            return nullptr;
        }
        state->platform.SetCoreNumByCoreType("AiCore");
        state->platform.SetCoreNum(cubes);
        state->compile_info = state->impl->compile_info_creator();
        if (state->compile_info == nullptr) {
            *status = -5;
            return nullptr;
        }
        auto parse = gert::OpTilingParseContextBuilder()
            .OpType(kOperator)
            .OpName(kOperator)
            .IOInstanceNum({1, 1, 1, 0, 0, 1}, {1})
            .CompiledJson("{}")
            .CompiledInfo(state->compile_info)
            .PlatformInfo(&state->platform)
            .Build();
        auto* ctx = parse.GetContext();
        if (ctx == nullptr) {
            *status = -6;
            return nullptr;
        }
        *status = static_cast<int>(state->impl->tiling_parse(reinterpret_cast<gert::KernelContext*>(ctx)));
        return *status == 0 ? state.release() : nullptr;
    } catch (const std::exception&) {
        *status = -7;
        return nullptr;
    }
}

extern "C" int hmc_qbmm_tiler_batch(void* ctx, const Request* requests, uint32_t count, int32_t level,
                                    Record* results, uint32_t* index) {
    try {
        auto& state = *static_cast<Context*>(ctx);
        for (*index = 0; *index < count; ++*index) {
            const int status = Tile(state, requests[*index], level, results[*index]);
            if (status != 0) {
                return status;
            }
        }
        return 0;
    } catch (const std::exception&) {
        return -8;
    }
}

extern "C" void hmc_qbmm_tiler_destroy(void* ctx) {
    delete static_cast<Context*>(ctx);
}
