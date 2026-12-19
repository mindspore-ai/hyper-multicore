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

static void prefetch(torch::Tensor home, torch::Tensor slots, torch::Tensor copies,
                     int64_t rank, int64_t ranks, int64_t blocks, bool publish, bool finish) {
    check_runtime(rank, ranks);
    TORCH_CHECK(home.is_contiguous() && slots.is_contiguous() && copies.is_contiguous(),
                "expert transfer requires contiguous tensors");
    TORCH_CHECK(home.scalar_type() == at::kBFloat16 && slots.scalar_type() == at::kBFloat16,
                "prefetch weights must be BF16");
    TORCH_CHECK(copies.scalar_type() == at::kInt && copies.dim() == 1,
                "prefetch copies must be INT32 slots");
    TORCH_CHECK(home.dim() == 3 && slots.dim() == 3 && home.size(0) % 2 == 0
                    && home.size(0) / 2 >= slots.size(0),
                "prefetch home/slot geometry changed");
    TORCH_CHECK(home.size(1) == slots.size(1) && home.size(2) == slots.size(2)
                    && copies.numel() == slots.size(0),
                "prefetch projection shape changed");
    // Match prefetch_weight_kernel's reserved SHMEM region and double-buffer
    // geometry. Keep this guard on the host so unsupported shapes fail before
    // the kernel's collective barriers, rather than silently skipping a copy.
    constexpr int64_t ub_limit_bytes = 188 * 1024;
    constexpr int64_t scratch_offset = 64;
    constexpr int64_t alignment = 32;
    constexpr int64_t buffers = 2;
    const int64_t slot_count = slots.size(0);
    TORCH_CHECK(slot_count > 0 && slot_count <= (ub_limit_bytes - scratch_offset) / (2 * sizeof(int32_t)),
                "HotReplica prefetch UB budget cannot hold the expert copy table");
    const int64_t table_end = scratch_offset + 2 * slot_count * sizeof(int32_t);
    const int64_t data_offset = (table_end + alignment - 1) / alignment * alignment;
    const int64_t remaining_bytes = ub_limit_bytes - data_offset;
    TORCH_CHECK(remaining_bytes > 0, "HotReplica prefetch UB budget has no staging space");
    const int64_t buffer_bytes = remaining_bytes / buffers / alignment * alignment;
    TORCH_CHECK(home.size(1) > 0 && home.size(2) > 0,
                "HotReplica prefetch projection dimensions must be positive");
    TORCH_CHECK(buffer_bytes / home.element_size() / home.size(2) > 0,
                "HotReplica prefetch UB budget cannot hold one BF16 projection row: width=", home.size(2),
                ", buffer_bytes=", buffer_bytes);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    // OpCommand may execute after this binding returns; own the tensor handles.
    auto run = [=]() -> int {
        // The device kernel publishes home writes and completes all peer reads.
        return hmc_hot_replica_prefetch_weight_kernel_do(stream, static_cast<uint8_t*>(home.data_ptr()),
            static_cast<uint8_t*>(slots.data_ptr()), static_cast<uint8_t*>(copies.data_ptr()),
            ranks*(home.size(0)/2), home.size(1), home.size(2), slots.size(0), blocks, publish, finish);
    };
    at_npu::native::OpCommand::RunOpApi("HyperMulticoreHotReplicaPrefetch", run);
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

void Publish(Tensor role, Tensor bases, Tensor first, Tensor second, int rank, int epoch, int lanes) {
    const auto words = role.numel();
    TORCH_CHECK(words >= kHeader && words <= kMaxWords && words % 8 == 0, "Invalid BF16 role length");
    Check(role, at::kInt, {words}, role.device());
    const int peers = aclshmem_n_pes();
    check_runtime(rank, peers);
    Check(bases, at::kLong, {3 * peers}, role.device());
    TORCH_CHECK(epoch > 0 && lanes > 0 && lanes <= 64, "Invalid BF16 publication epoch or AIV count");
    c10::DeviceGuard guard(role.device());
    for (const auto &t : {first, second}) {
        TORCH_CHECK(t.dim() == 3 && t.is_contiguous() && t.device() == role.device() &&
                    t.scalar_type() == at::kBFloat16 && t.data_ptr(), "Expected materialized BF16 expert weights");
    }
    const int64_t home = first.size(0);
    TORCH_CHECK(home > 0 && home <= kMaxHome && second.size(0) == home &&
                first.numel() == 2 * second.numel(), "Invalid BF16 owner projections");
    const int64_t area = second.numel() / home;
    TORCH_CHECK(area > 0 && area <= INT_MAX / (2 * home) && area % 16 == 0, "Unaligned BF16 projections");
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto handle = stream.stream(false);
    // FSDP may resize the unsharded storage before the queued callback.
    // The caller records external weights on this stream before publication.
    auto *w13 = first.data_ptr();
    auto *w2 = second.data_ptr();
    at_npu::native::OpCommand::RunOpApi("HmcBF16PublishWeights", [=]() -> int {
        return hmc_bf16_publish(handle, role.data_ptr(), bases.data_ptr(), w13, w2, rank, epoch, area, lanes);
    });
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("replica_role_words", &RoleWords);
    module.def("replica_role", &Roles);
    module.def("replica_gradient_bands", &Bands);
    module.def("replica_bases", &PeerBases);
    module.def("publish_weights", &Publish);
    module.def("prefetch", &prefetch, pybind11::arg("home"), pybind11::arg("slots"),
               pybind11::arg("copies"), pybind11::arg("rank"), pybind11::arg("ranks"),
               pybind11::arg("blocks"),
               pybind11::arg("publish") = true, pybind11::arg("finish") = true);
    module.def("mte_peers", &mte_peers);
    module.def("runtime_state", []() { return std::vector<int>{aclshmem_my_pe(), aclshmem_n_pes()}; });
}
