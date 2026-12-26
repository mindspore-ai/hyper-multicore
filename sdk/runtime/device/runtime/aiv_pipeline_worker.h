/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */
#ifndef HMC_PRODUCT_AIV_PIPELINE_WORKER_H_
#define HMC_PRODUCT_AIV_PIPELINE_WORKER_H_
#include "kernel_operator.h"
#include "runtime_config.hpp"
#if __has_include("core/aiv_pipeline_worker.h")
#include "core/aiv_pipeline_worker.h"
#else
#include "../../../include/hmc_sdk/runtime/aiv_pipeline_worker.h"
#endif
#endif  // HMC_PRODUCT_AIV_PIPELINE_WORKER_H_
