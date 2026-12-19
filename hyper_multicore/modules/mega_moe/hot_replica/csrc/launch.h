// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#if defined(__GNUC__)
#define ASCEND_HOT_REPLICA_EXPORT __attribute__((visibility("default")))
#else
#define ASCEND_HOT_REPLICA_EXPORT
#endif

extern "C" ASCEND_HOT_REPLICA_EXPORT int hmc_hot_replica_mte_peers(void* stream, uint8_t* peers);

extern "C" ASCEND_HOT_REPLICA_EXPORT int hmc_hot_replica_prefetch_weight_kernel_do(
    void* stream, uint8_t* home, uint8_t* slots, uint8_t* copies,
    int64_t experts, int64_t hidden, int64_t projection, int64_t local_slots,
    int64_t blocks, bool publish, bool finish);

// BF16 uses the same device placement for weight publication and both
// projection records. The suffix is four words per edge and one per slot.
namespace ReplicaRole {
constexpr int kHeader = 8;
constexpr int kBandHeader = 16;
// Table 2 stores FP32 partials in a BF16 destination, 3 and 4 use the TN dtype.
constexpr int kFp32ToBf16 = 2;
constexpr int kBf16 = 3;
constexpr int kFp32 = 4;
constexpr int kMaxHome = 64;  // two masks in header words 4 and 6
constexpr int kMaxWords = 8192;  // both 64-bit band records fit in UB
}

extern "C" ASCEND_HOT_REPLICA_EXPORT int hmc_bf16_roles(
    void *stream, void *ids, void *groups, void *role, int words, int rank, int peers, int home, int slots, bool bf16);
extern "C" ASCEND_HOT_REPLICA_EXPORT int hmc_bf16_bands(
    void *stream, void *role, void *headers, void *table, int words, int home, int protocol);
extern "C" ASCEND_HOT_REPLICA_EXPORT int hmc_bf16_publish(
    void *stream, void *role, void *peers, void *first, void *second, int rank, int epoch, int area, int lanes);
