// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#ifndef THREAD_NUM
#define THREAD_NUM 2048
#define HMC_UNDEF_ROUTE_THREAD_NUM
#endif
#include "moe_init_routing_v2/moe_v2_sort_multi_core_arch35.h"
#ifdef HMC_UNDEF_ROUTE_THREAD_NUM
#undef HMC_UNDEF_ROUTE_THREAD_NUM
#undef THREAD_NUM
#endif

namespace MulticoreMx {
template <class Id>
__aicore__ inline void SortTokenRoutes(GM_ADDR ids, GM_ADDR scratch, int64_t routes, int64_t workers) {
  using namespace MoeInitRoutingV2;
  if (routes == 0) {
    AscendC::SyncAll();
    return;
  }
  constexpr int64_t merge_rows = 512;
  const int64_t rows = MoeInitRoutingV2::Min(Ceil(routes, workers * 32) * 32, routes);
  const int64_t active_workers = Ceil(routes, rows);
  const int64_t tail = routes - (active_workers - 1) * rows;
  MoeInitRoutingV2Arch35TilingData tiling{};
  tiling.coreNum = workers;
  tiling.n = routes;
  tiling.k = 1;
  tiling.vbsComputeParamsOp = {active_workers, rows, 1, rows, rows, tail, 1, tail, tail, rows};
  tiling.vmsMiddleComputeParamsOp.needCoreNum = active_workers;
  tiling.sortOutComputeParamsOp.oneLoopMaxElements = merge_rows;
  tiling.srcToDstComputeParamsOp.needCoreNum = active_workers;
  tiling.srcToDstComputeParamsOp.perCoreRows = rows;
  tiling.srcToDstComputeParamsOp.lastCoreRows = tail;
  {
    AscendC::TPipe pipe;
    MoeV2SortMultiCore<Id> sorter;
    sorter.Init(ids, nullptr, nullptr, scratch, &tiling, &pipe);
    sorter.Process();
  }

}

}  // namespace MulticoreMx
