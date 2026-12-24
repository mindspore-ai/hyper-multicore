// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Bind expert transfers to the same SHMEM library used by MegaMoE.
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "shmem.h"   // NOLINT(build/include_subdir)
#include "csrc/launch.h"

static void check_runtime(int64_t rank, int64_t ranks) {
    TORCH_CHECK(rank == aclshmem_my_pe(), "expert-transfer rank differs from active MegaMoE SHMEM PE");
    TORCH_CHECK(ranks == aclshmem_n_pes(), "expert-transfer world differs from active MegaMoE SHMEM root");
}

static void mte_peers(torch::Tensor peers, int64_t rank) {
    TORCH_CHECK(peers.device().is_privateuseone() && peers.scalar_type() == at::kInt &&
                peers.dim() == 1 && peers.is_contiguous(), "MTE probe output must be contiguous NPU INT32");
    c10::DeviceGuard guard(peers.device());
    check_runtime(rank, peers.numel());
    const auto stream = c10_npu::getCurrentNPUStream(peers.device().index()).stream(false);
    at_npu::native::OpCommand::RunOpApi("HyperMulticoreHotReplicaMtePeers", [=]() -> int {
        return hmc_hot_replica_mte_peers(stream, static_cast<uint8_t*>(peers.data_ptr()));
    });
}

namespace {
using at::Tensor;
using ReplicaRole::kBandHeader;
using ReplicaRole::kHeader;
using ReplicaRole::kMaxHome;
using ReplicaRole::kMaxWords;

void Check(const Tensor &t, at::ScalarType dtype, at::IntArrayRef shape, at::Device device) {
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1 && t.device() == device &&
                t.scalar_type() == dtype && t.is_contiguous() && t.sizes() == shape,
                "Invalid BF16 replica operand ", t.sizes(), " ", t.scalar_type(), " ", t.device());
}

int64_t RoleWords(int64_t peers, int64_t home, int64_t slots) {
    TORCH_CHECK(peers > 1 && peers <= 4095 && slots > 0 && slots <= home && home <= kMaxHome,
                "Invalid BF16 replica geometry");
    const auto words = (kHeader + 4 * peers * slots + home + slots + 7) / 8 * 8;
    TORCH_CHECK(words <= kMaxWords, "BF16 replica band table exceeds UB");
    return words;
}

Tensor Roles(Tensor copies, Tensor groups, int rank, bool bf16) {
    TORCH_CHECK(copies.dim() == 2 && groups.dim() == 1, "Expected guest matrix and cumulative counts");
    const int64_t peers = copies.size(0), slots = copies.size(1), home = groups.size(0) - slots;
    Check(copies, at::kInt, {peers, slots}, copies.device());
    Check(groups, at::kLong, {home + slots}, copies.device());
    TORCH_CHECK(rank >= 0 && rank < peers, "Invalid BF16 replica rank");
    const auto words = RoleWords(peers, home, slots);
    c10::DeviceGuard guard(copies.device());
    auto role = at::empty({words}, copies.options());
    const auto handle = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("HmcBF16Roles", [=]() -> int {
        return hmc_bf16_roles(handle, copies.data_ptr(), groups.data_ptr(), role.data_ptr(), words,
                              rank, peers, home, slots, bf16);
    });
    return role;
}

Tensor Bands(Tensor role, Tensor headers, int home, int protocol) {
    TORCH_CHECK(protocol >= ReplicaRole::kFp32ToBf16 && protocol <= ReplicaRole::kFp32,
                "Invalid BF16 gradient protocol");
    const auto words = role.numel();
    TORCH_CHECK(words >= kHeader && words <= kMaxWords && words % 8 == 0, "Invalid BF16 role length");
    Check(role, at::kInt, {words}, role.device());
    Check(headers, at::kByte, {2 * kBandHeader * 8}, role.device());
    c10::DeviceGuard guard(role.device());
    TORCH_CHECK(home > 0 && home <= kMaxHome, "Invalid home expert count");
    auto table = at::empty({(4 + 2 * (kBandHeader + words - kHeader)) * 8}, headers.options());
    const auto handle = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("HmcBF16ReplicaBands", [=]() -> int {
        return hmc_bf16_bands(handle, role.data_ptr(), headers.data_ptr(), table.data_ptr(), words, home, protocol);
    });
    return table;
}

std::vector<int64_t> PeerBases(Tensor signals, Tensor first, Tensor second, int rank) {
    const int peers = aclshmem_n_pes();
    check_runtime(rank, peers);
    c10::DeviceGuard guard(signals.device());
    std::vector<int64_t> bases;
    bases.reserve(3 * peers);
    for (int peer = 0; peer < peers; ++peer) {
        for (const auto &t : {signals, first, second}) {
            TORCH_CHECK(t.device() == signals.device() && t.is_contiguous(), "Invalid BF16 symmetric bank");
            auto ptr = aclshmem_ptr(t.data_ptr(), peer);
            TORCH_CHECK(ptr, "Expected direct BF16 heap mapping for rank ", peer);
            bases.push_back(reinterpret_cast<int64_t>(ptr));
        }
    }
    return bases;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("replica_role_words", &RoleWords);
    module.def("replica_role", &Roles);
    module.def("replica_gradient_bands", &Bands);
    module.def("replica_bases", &PeerBases);
    module.attr("replica_launch_version") = 2;
    module.def("mte_peers", &mte_peers);
    module.def("runtime_state", []() { return std::vector<int>{aclshmem_my_pe(), aclshmem_n_pes()}; });
}
