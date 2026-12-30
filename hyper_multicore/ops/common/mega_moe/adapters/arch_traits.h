// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../formats/bf16_traits.h"
#include "../formats/mxfp8_traits.h"

#if __NPU_ARCH__ == 2201 || HMC_UTILITY_ARCH == 2201 || defined(HMC_INDEXED_ARCH22)
#define HMC_INDEXED_SCALED 0
#define HMC_INDEXED_QUEUE_RETURN 0
#define HMC_INDEXED_FETCH_ADD 0
#define HMC_INDEXED_ARCH 22
#include "arch22/arch_traits.h"
namespace MulticoreRuntime {
using IndexedArch = Arch22::ArchTraits;
}
#else
#define HMC_INDEXED_SCALED 1
#define HMC_INDEXED_QUEUE_RETURN 1
#define HMC_INDEXED_FETCH_ADD 1
#define HMC_INDEXED_ARCH 35
#include "arch35/arch_traits.h"
namespace MulticoreRuntime {
using IndexedArch = Arch35::ArchTraits;
}
#endif
