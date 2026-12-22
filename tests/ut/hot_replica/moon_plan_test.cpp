// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>
#include <vector>
#include "mega_moe/guest_bands.h"
#include "mega_moe/moon_device_plan.h"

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

static void CheckExternal(int p, std::vector<int> counts, int cap, bool reachable = true,
                          int expected_peak = -1, int expected_copies = -1, int expected_remote = -1) {
    const int n = counts.size(), h = n / p;
    std::vector<int> retained(n), cursor(n), balance(p), donor(p), quota(p), used(p);
    std::vector<int> ids(n), begin(n), end(n), edges(p * p, reachable), nodes(p);
    for (int i = 0; i < p; ++i) nodes[i] = 500 + i / 4;
    hyper_multicore::moe_route::MoonDevicePlan<Array> plan{
        {{counts.data()}, {retained.data()}, {cursor.data()}, {balance.data()}, {donor.data()}, {quota.data()},
         {{ids.data()}, {begin.data()}, {end.data()}, p, h, h}},
        {nodes.data()}, {edges.data()}, {used.data()}, cap};
    const int rows = std::accumulate(counts.begin(), counts.end(), 0);
    const bool ok = plan.Build(rows);
    if (!ok) {
        assert(expected_peak < 0);
        assert(!reachable || cap < (rows + p - 1) / p + 63 * h);
        assert(ids[0] == -2 && std::all_of(ids.begin() + 1, ids.end(), [](int i) { return i == -1; }));
        return;
    }
    assert(reachable);
    std::vector<int> loads(p), longest(p);
    int copies = 0, remote = 0;
    for (int i = n - 1; i >= 0; --i) {
        const int e = ids[i];
        if (e < 0) continue;
        assert(e < n && e / h != i / h && begin[i] >= 0 && begin[i] % 64 == 0);
        assert(begin[i] < end[i] && end[i] == counts[e]);
        ++copies;
        remote += (e / h / 4 != i / h / 4);
        longest[i / h] = std::max(longest[i / h], end[i] - begin[i]);
        counts[e] = begin[i];
        loads[i / h] += end[i] - begin[i];
    }
    for (int i = 0; i < n; ++i) {
        loads[i / h] += counts[i];
        longest[i / h] = std::max(longest[i / h], counts[i]);
    }
    int peak = 0;
    for (int r = 0; r < p; ++r) peak = std::max(peak, loads[r] + longest[r]);
    if (expected_peak >= 0) {
        assert(peak == expected_peak && copies == expected_copies && remote == expected_remote);
    }
    assert(std::accumulate(loads.begin(), loads.end(), 0) == rows);
    assert(*std::max_element(loads.begin(), loads.end()) <= cap);
}

int main() {
    // The cap already holds. Splitting 1024 into 576 + 448 minimizes
    // max(load + longest slot) on the 64-row grid with a 256-row peer.
    CheckExternal(2, {1024, 256}, 1024, true, 1152, 1, 0);
    // A frozen pair determines the peak. A second copy cannot improve it.
    CheckExternal(4, {1024, 256, 512, 448}, 1024, true, 1152, 1, 0);
    // No spare cross-node bandwidth. Do not borrow a remote empty rank.
    CheckExternal(8, {1024, 1024, 1024, 1024, 0, 0, 0, 0}, 1024, true, 2048, 0, 0);
    std::mt19937 rng(923);
    for (int p : {2, 3, 4, 8, 16, 32}) {
        for (int h : {1, 2, 4}) {
            for (int trial = 0; trial < 200; ++trial) {
                std::vector<int> counts(p * h);
                for (int& n : counts) n = rng() % (trial % 2 ? 4096 : 96);
                const int rows = std::accumulate(counts.begin(), counts.end(), 0);
                CheckExternal(p, counts, (rows + p - 1) / p + h * 63);
            }
        }
    }
    std::vector<int> skew(16);
    std::fill_n(skew.begin(), 6, 65536);
    CheckExternal(16, skew, 31949);
    CheckExternal(16, skew, 31949, false);
    CheckExternal(2, {129, 1}, 65);
    CheckExternal(2, {0, 0}, 0);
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
