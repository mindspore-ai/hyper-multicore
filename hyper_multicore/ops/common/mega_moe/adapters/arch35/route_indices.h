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
  using MoeInitRoutingV2::Ceil;
  using MoeInitRoutingV2::MoeV2SortMultiCore;
  if (routes == 0) {
    AscendC::SyncAll();
    return;
  }
  // Four 1024-row merge inputs fit the same UB buffers as the 4096-row sort.
  constexpr int64_t merge_rows = 1024;
  constexpr int64_t sort_rows = 4096;
  int64_t rows = MoeInitRoutingV2::Min(Ceil(routes, workers * 32) * 32, routes);
  int64_t active_workers = Ceil(routes, rows);
  int64_t tail = routes - (active_workers - 1) * rows;
  int64_t loops = 1;
  int64_t tile = rows, tail_tile = tail, tail_last = tail;
  if (rows > sort_rows) {
    // Match CANN's multi-loop tiling: all active cores must finish the same
    // number of merge passes so that the global merge reads one GM buffer.
    rows = routes / (workers * 32) * 32;
    active_workers = workers;
    for (;; rows -= 32) {
      tail = routes - (active_workers - 1) * rows;
      loops = Ceil(rows, sort_rows);
      tile = MoeInitRoutingV2::Min(rows, sort_rows);
      tail_tile = Ceil(Ceil(tail, loops), 32) * 32;
      tail_last = tail - (loops - 1) * tail_tile;
      if (tail_last > 0) break;
    }
  }
  MoeInitRoutingV2Arch35TilingData tiling{};
  tiling.coreNum = workers;
  tiling.n = routes;
  tiling.k = 1;
  tiling.vbsComputeParamsOp = {active_workers, rows, loops, tile, rows - (loops - 1) * tile,
                              tail, loops, tail_tile, tail_last, tile};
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

namespace MulticoreRuntime::Arch35 {
struct RouteIndices {
  template <class Id>
  __aicore__ static inline void Sort(GM_ADDR ids, GM_ADDR scratch, int64_t routes, int64_t workers) {
    MulticoreMx::SortTokenRoutes<Id>(ids, scratch, routes, workers);
  }
};
}  // namespace MulticoreRuntime::Arch35
