// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "arch_traits.h"
#if HMC_INDEXED_ARCH == 35
#include "arch35/compute.h"
#else
#include "arch22/compute.h"
#endif
