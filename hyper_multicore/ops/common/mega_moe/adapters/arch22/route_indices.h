// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../expert_order.h"
#include "../../indexed_route_record.h"
#include "../../route_metadata.h"

namespace hyper_multicore::moe_route {
// Reuse the sort workspace for a stable counting sort. Each participating
// AIV owns a contiguous set of whole tokens, so ordered writes stay local.
__aicore__ inline void PrefixCounts(GM_ADDR scratch, LocalTensor<int32_t> cursor,
    int32_t experts, int32_t pitch, int32_t active, int32_t worker) {
    const int32_t stride = Aligned(experts);
    auto total = cursor[stride];
    auto counts = cursor[2 * stride];
    AscendC::Duplicate(cursor, 0, 3 * stride);
    for (int32_t i = 0; i < active; ++i) {
        AscendC::PipeBarrier<PIPE_ALL>();
        Load(counts, scratch + i * pitch * sizeof(int32_t), experts);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Add(total, total, counts, stride);
        if (i < worker) AscendC::Add(cursor, cursor, counts, stride);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    int32_t prefix = 0;
    for (int32_t e = 0; e < stride; ++e) {
        cursor.SetValue(e, cursor.GetValue(e) + prefix);
        prefix += total.GetValue(e);
    }
}

struct RouteIndices {
    template <typename Route>
    __aicore__ static inline void Count(const Route &r) {
        auto cursor = r.Cursor();
        const int32_t stride = Aligned(r.experts);
        AscendC::Duplicate(cursor, 0, stride);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int i = r.Boundary(r.lane); i < r.Boundary(r.lane + 1); ++i) {
            const auto key = MulticoreMx::route::ExpertId(r.Keys(), r.wide, i);
            if (key >= 0 && key < r.experts) cursor.SetValue(key, cursor.GetValue(key) + 1);
        }
        Store(r.Partials() + r.lane * r.experts * sizeof(int32_t), cursor, r.experts);
    }

    template <typename Route>
    __aicore__ static inline void Scan(const Route &r, int mask) {
        auto cursor = r.Cursor();
        PrefixCounts(r.Partials(), cursor, r.experts, r.experts, r.workers, r.lane);
        if (r.lane) return;
        const int32_t stride = Aligned(r.experts);
        auto header = cursor[2 * stride];
        header.SetValue(0, 0);
        header.SetValue(1, r.slots / r.topk);
        header.SetValue(2, mask);
        for (int e = 0; e < r.experts; ++e) {
            const int32_t total = cursor.GetValue(stride + e);
            const int64_t expected = r.count_bytes == 8 ? reinterpret_cast<__gm__ int64_t *>(r.Counts())[e] :
                r.count_bytes == 4 ? r.Counts()[e] : total;
            header.SetValue(3 + e, total == expected ? total : -1);
        }
        Store(r.Header(), header, 3 + r.experts);
    }

    __aicore__ static inline void Prepare(GM_ADDR scratch, LocalTensor<int32_t> cursor,
        MulticoreMx::route::RouteIds keys, bool wide, int32_t experts, int32_t active, int32_t first, int32_t end) {
        using MulticoreMx::route::ExpertId;
        const int32_t worker = AscendC::GetBlockIdx();
        const int32_t stride = Aligned(experts);
        if (worker < active) {
            for (int32_t i = first; i < end; ++i) {
                const int64_t key = ExpertId(keys, wide, i);
                if (key < 0 || key >= experts) AscendC::Trap();
                cursor.SetValue(key, cursor.GetValue(key) + 1);
            }
            if (active > 1) Store(scratch + worker * stride * sizeof(int32_t), cursor, stride);
        }
        // All AIVs also join BuildMetadata's range stores, including empty routes.
        AscendC::SyncAll();
        if (worker >= active) return;
        if (active > 1) {
            PrefixCounts(scratch, cursor, experts, stride, active, worker);
        } else {
            int32_t prefix = 0;
            for (int32_t e = 0; e < experts; ++e) {
                const int32_t count = cursor.GetValue(e);
                cursor.SetValue(e, prefix);
                prefix += count;
            }
        }
    }

    __aicore__ static inline void Build(GM_ADDR ids, GM_ADDR probabilities, GM_ADDR mapping, GM_ADDR order,
        GM_ADDR scratch, __gm__ uint32_t* records, bool wide, int32_t routes, int32_t experts, int32_t topk) {
        using MulticoreMx::route::RouteIds;
        const auto keys = reinterpret_cast<RouteIds>(ids);
        const int32_t worker = AscendC::GetBlockIdx();
        const int32_t stride = Aligned(experts);
        const int32_t fit = MulticoreMx::IndexedSortWords(routes) / stride;
        const int32_t blocks = AscendC::GetBlockNum();
        const int32_t active = fit < 1 ? 1 : (fit < blocks ? fit : blocks);
        const int32_t tokens = routes / topk;
        const int32_t first = (static_cast<int64_t>(tokens) * worker / active) * topk;
        const int32_t end = (static_cast<int64_t>(tokens) * (worker + 1) / active) * topk;
        TPipe pipe;
        TBuf<TPosition::VECCALC> storage;
        pipe.InitBuffer(storage, (3 * stride + 8) * sizeof(int32_t));
        auto cursor = storage.Get<int32_t>();
        AscendC::Duplicate(cursor, 0, stride);
        AscendC::PipeBarrier<PIPE_ALL>();
        Prepare(scratch, cursor, keys, wide, experts, active, first, end);
        if (worker >= active) return;
        Scatter(cursor, keys, probabilities, mapping, order, records, wide, experts, topk, first, end);
    }

    __aicore__ static inline void Scatter(LocalTensor<int32_t> cursor, MulticoreMx::route::RouteIds keys,
        GM_ADDR probabilities, GM_ADDR mapping, GM_ADDR order, __gm__ uint32_t *records,
        bool wide, int32_t experts, int32_t topk, int32_t first, int32_t end) {
        using MulticoreMx::route::ExpertId;
        using MulticoreMx::route::ExpertOrderSlot;
        const int32_t stride = Aligned(experts);
        auto inverse = cursor[stride];
        auto ordered = cursor[2 * stride];
        auto pair = cursor[3 * stride].ReinterpretCast<uint32_t>();
        for (int32_t i = first; i < end; ++i) {
            const int64_t key = ExpertId(keys, wide, i);
            if (key < 0 || key >= experts) continue;  // The fused header rejects missing rows collectively.
            const int32_t row = cursor.GetValue(key);
            cursor.SetValue(key, row + 1);
            const int32_t token = i / topk;
            inverse.SetValue(i % topk, row);
            if (order) ordered.SetValue(ExpertOrderSlot(keys, wide, i, topk, key) % topk, row);
            pair.SetValue(0, token);
            pair.SetValue(1, reinterpret_cast<__gm__ uint32_t*>(probabilities)[i]);
            Store(reinterpret_cast<GM_ADDR>(records + 2 * row), pair, 2);
            if ((i + 1) % topk == 0) {
                const int64_t offset = static_cast<int64_t>(token) * topk * sizeof(int32_t);
                Store(mapping + offset, inverse, topk);
                if (order) Store(order + offset, ordered, topk);
            }
        }
    }
};

}  // namespace hyper_multicore::moe_route
