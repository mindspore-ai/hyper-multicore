// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <acl/acl.h>
#include <cstdint>

namespace hyper_multicore::moe {
// A triple-chevron launch discards its status. Querying the worker thread's last
// error can instead report an earlier stop_device. Return the current call's result.
template <typename Kernel, typename... Args>
inline int Launch(Kernel kernel, uint32_t blocks, void* stream, Args... args) {
    aclrtFuncHandle function = nullptr;
    const auto status = aclrtGetFuncBySymbol(reinterpret_cast<const void*>(kernel), &function);
    if (status != ACL_SUCCESS) {
        return status;
    }
    void* addresses[] = {&args...};
    return aclrtLaunchKernelWithArgsArray(function, blocks, stream, nullptr, addresses);
}
}  // namespace hyper_multicore::moe
