// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <numeric>
#include <vector>
#include "mega_moe/guest_bands.h"
#include "mega_moe/moon_ep_plan.h"
#include "mega_moe/replica_balance.h"

struct Array {
    int32_t *data;
    int32_t GetValue(int32_t i) const { return data[i]; }
    void SetValue(int32_t i, int32_t value) { data[i] = value; }
};

static void Check(int peers, std::vector<int> totals, const std::vector<int>& expected,
                  int first, int last, bool reachable = true) {
    const int n = totals.size(), home = n / peers;
    std::vector<int> retained(n), cursor(n), balance(peers), donor(peers), quota(peers);
    std::vector<int> ids(n), begin(n), end(n), edges(peers * peers, reachable);
    hyper_multicore::moe_route::MoonEPPlan<Array> plan{
        {totals.data()}, {retained.data()}, {cursor.data()}, {balance.data()}, {donor.data()}, {quota.data()},
        {{ids.data()}, {begin.data()}, {end.data()}, peers, home, home}};
    assert(plan.Build(std::accumulate(totals.begin(), totals.end(), 0), {edges.data()}) == reachable);
    if (!reachable) return;
    assert(ids == expected && totals == cursor);
    for (int i = 0; i < n; ++i) {
        if (ids[i] >= 0) {
            assert(begin[i] == first && end[i] == last);
            return;
        }
    }
}

static void CheckOrderedBands(std::vector<int> counts) {
    const int peers = counts.size(), rows = std::accumulate(counts.begin(), counts.end(), 0);
    const int cut = MulticoreMx::MxRowWaveCut(rows);
    std::vector<int> records(8 * peers);
    hyper_multicore::moe_route::GuestBandRows(Array{counts.data()}, Array{records.data()},
                                              peers, 1, 0, 17, rows, false);
    int cursor = 0;
    for (int i = 0; i < peers; ++i) {
        const auto* r = records.data() + 8 * i;
        const int first = std::min(counts[i], std::max(0, cut - cursor));
        assert(r[0] == 0 && r[1] == first && r[4] == first && r[5] == counts[i] - first);
        if (r[4]) assert(r[2] == 17 + cursor);
        if (r[5]) assert(r[3] == 17 + cursor + first);
        cursor += counts[i];
    }
}

using hyper_multicore::moe_route::ReplicaPacking;

static void CheckFullReceiver() {
    // EP4, top-1, 4096 tokens per source, all requests to expert 0.
    // The default 1.25 receive factor permits two 2560-row pieces per guest.
    std::vector<int> totals{16384, 0, 0, 0}, access(16, 1), loads(4), retained(4);
    std::vector<int> ids(4), begin(4), end(4);
    hyper_multicore::moe_route::ReplicaCapacityPlan<Array> plan{
        {ids.data()}, {begin.data()}, {end.data()}, 4, 1, 1};
    auto repair = [&](ReplicaPacking pack, int cap = 5120) {
        return plan.Repair({totals.data()}, {access.data()}, {loads.data()}, {retained.data()}, cap, pack);
    };
    assert(!repair(ReplicaPacking::Chunk));
    assert(repair(ReplicaPacking::Fill));
    assert(retained[0] == 3584 && ids == std::vector<int>({-1, 0, 0, 0}));
    assert(begin == std::vector<int>({0, 11264, 6144, 3584}));
    assert(end == std::vector<int>({0, 16384, 11264, 6144}));
    access[3] = 0;
    assert(!repair(ReplicaPacking::Fill));
    // Two distinct experts still need two slots even if the receiver has space.
    access[3] = 1;
    totals = {7680, 7680, 5120, 0};
    assert(!repair(ReplicaPacking::Fill));
    // A 40-row nominal slice can still send a full K64 group into 80 free rows.
    totals = {256, 0, 0, 0};
    assert(!repair(ReplicaPacking::Chunk, 80) && repair(ReplicaPacking::Fill, 80));
    assert(retained[0] == 64 && begin == std::vector<int>({0, 192, 128, 64}));
    assert(!repair(ReplicaPacking::Fill, 63));
}

static void CheckExcessOnly() {
    // EP8 with top-4 distributed over nine experts. Exporting whole
    // chunks from four donors would exhaust the two-slot receivers.
    std::vector<int> totals(16), access(64, 1), loads(8), retained(16);
    std::fill_n(totals.begin(), 8, 3641);
    totals[8] = 3640;
    std::vector<int> ids(16), begin(16), end(16);
    hyper_multicore::moe_route::ReplicaCapacityPlan<Array> plan{
        {ids.data()}, {begin.data()}, {end.data()}, 8, 2, 2};
    auto repair = [&](ReplicaPacking mode) {
        return plan.Repair({totals.data()}, {access.data()}, {loads.data()}, {retained.data()}, 5120, mode);
    };
    assert(!repair(ReplicaPacking::Chunk) && !repair(ReplicaPacking::Fill));
    assert(repair(ReplicaPacking::Excess));
    for (int e = 0; e < 8; e += 2) {
        assert(retained[e] == 1472 && retained[e + 1] == 3641);
    }
    assert(ids == std::vector<int>({-1, -1, -1, -1, -1, -1, -1, -1, 0, -1, 0, 2, 4, 6, -1, -1}));
    assert(begin[8] == 2176 && end[8] == 3641 && begin[10] == 1472 && end[10] == 2176);
}

static void CheckVariableTokens() {
    // 32 active tokens per source. At factor 1.25 the live limit is 40,
    // which cannot accommodate one K64 block. Spare workspace is optional.
    std::vector<int> totals{128, 0, 0, 0}, access(16, 1), loads(4), retained(4);
    std::vector<int> ids(4), begin(4), end(4);
    hyper_multicore::moe_route::ReplicaCapacityPlan<Array> plan{
        {ids.data()}, {begin.data()}, {end.data()}, 4, 1, 1};
    auto fit = [&](int cap) {
        return plan.Fit({totals.data()}, {access.data()}, {loads.data()}, {retained.data()}, 40, cap, 125);
    };
    assert(!fit(40) && !fit(63));
    assert(fit(64) && retained[0] == 64 && ids == std::vector<int>({-1, 0, -1, -1}));
    assert(fit(4096) && retained == totals && ids == std::vector<int>(4, -1));
    assert(!fit(40));
    // If packing already fits the live target, do not use the larger cap.
    totals[0] = 256;
    assert(plan.Fit({totals.data()}, {access.data()}, {loads.data()}, {retained.data()}, 80, 4096, 125));
    assert(retained[0] == 64 && begin == std::vector<int>({0, 192, 128, 64}));
}

static void CheckBandBalance() {
    // Two tied owners need one transfer each. Neither may also be a guest.
    int totals[] = {256, 256, 256, 256, 0, 0, 0, 0};
    int retained[8]{}, loads[4]{}, used[4]{}, ids[8]{}, first[8]{}, last[8]{}, access[16]{};
    hyper_multicore::moe_route::ReplicaBalance<Array> plan{
        {retained}, {loads}, {used}, {{ids}, {first}, {last}, 4, 2, 2}};
    assert(!plan.Build({totals}, {access}, 256));
    std::fill_n(access, 16, 1);
    assert(plan.Build({totals}, {access}, 256));
    for (int i = 0; i < 4; ++i) {
        assert(loads[i] == 256);
        assert(ids[i] == -1);
    }
    // Splitting a single hot expert over both guests keeps adjacent K64 ranges.
    int single[] = {768, 0, 256, 0, 0, 0, 0, 0};
    assert(plan.Build({single}, {access}, 256));
    assert(retained[0] == 256);
    assert(ids[4] == 0 && first[4] == 512 && last[4] == 768);
    assert(ids[6] == 0 && first[6] == 256 && last[6] == 512);
    assert(!plan.Build({single}, {access}, 255));
    assert(plan.Build({single}, {access}, 768));
    for (int id : ids) assert(id == -1);
}

static void CheckFrozenBank() {
    // Both banks count toward capacity, but only the smaller trainable expert may move.
    std::vector<int> totals{192, 0, 448, 0, 0, 0, 0, 0}, access(4, 1), loads(2), retained(8);
    std::vector<int> ids(4), begin(4), end(4);
    hyper_multicore::moe_route::ReplicaCapacityPlan<Array> plan{
        {ids.data()}, {begin.data()}, {end.data()}, 2, 4, 2, 2};
    assert(plan.Fit({totals.data()}, {access.data()}, {loads.data()}, {retained.data()}, 512, 512, 160));
    assert(retained[2] == totals[2] && ids[2] == 0 && end[2] - begin[2] >= 128);
    int used[2]{};
    hyper_multicore::moe_route::ReplicaBalance<Array> balance{
        {retained.data()}, {loads.data()}, {used}, plan};
    assert(balance.Build({totals.data()}, {access.data()}, 512));
    assert(retained[2] == totals[2] && ids[2] == 0 && end[2] - begin[2] == 128);
    totals[2] = 513;
    assert(!balance.Build({totals.data()}, {access.data()}, 512));
    assert(!plan.Fit({totals.data()}, {access.data()}, {loads.data()}, {retained.data()}, 512, 512, 160));
}

int main() {
    CheckBandBalance();
    CheckFrozenBank();
    CheckVariableTokens();
    CheckFullReceiver();
    CheckExcessOnly();
    CheckOrderedBands({0, 0, 0});
    CheckOrderedBands({1, 0, 63});
    CheckOrderedBands({1389, 0, 2082, 649});
    CheckOrderedBands({2048, 2048});
    // Full receiver quota makes rank 1 a donor and then a receiver.
    // Tied donor ranks prefer rank 1. Equal-size slots prefer the higher expert.
    Check(3, {0, 0, 0, 4, 4, 4, 4, 4, 4}, {4, 3, -1, 6, -1, -1, -1, -1, -1}, 0, 4);
    Check(2, {10, 10, 990, 590}, {2, -1, -1, -1}, 0, 768);
    Check(2, {990, 590, 10, 10}, {-1, -1, 0, -1}, 192, 990);
    Check(2, {990, 590, 10, 10}, {}, 0, 0, false);
    // Within the large-input tolerance, keep the original ownership.
    Check(2, {501, 399, 300, 400}, {-1, -1, -1, -1}, 0, 0);
    // At 1152 rows per rank, rank 15 can retain the full 384-row tolerance
    // plus six 63-row cuts rounded to zero. Its 1914 rows attain the bound.
    std::vector<int> peak(16 * 6, 192);
    for (int rank = 0; rank < 15; ++rank) {
        peak[rank * 6] -= rank < 6 ? 63 : (rank < 12 ? 43 : 42);
    }
    std::fill(peak.end() - 6, peak.end(), 319);
    Check(16, peak, std::vector<int>(peak.size(), -1), 0, 0);
    // Small inputs retain exact cuts and give the first rank the remainder.
    Check(2, {2, 1, 0, 0}, {-1, -1, 0, -1}, 1, 2);
}
