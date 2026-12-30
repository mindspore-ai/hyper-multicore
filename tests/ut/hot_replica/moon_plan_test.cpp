// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <numeric>
#include <vector>
#include "mega_moe/guest_bands.h"
#include "mega_moe/moon_ep_plan.h"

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
    const int rows = std::accumulate(totals.begin(), totals.end(), 0);
    assert(plan.Build(rows, {edges.data()}) == reachable);
    if (!reachable) return;
    assert(ids == expected && totals == cursor);
    bool checked_first = false;
    for (int rank = 0; rank < peers; ++rank) {
        int received = 0;
        for (int i = rank * home; i < (rank + 1) * home; ++i) {
            received += retained[i];
            if (ids[i] < 0) continue;
            assert(0 <= begin[i] && begin[i] < end[i] && end[i] <= totals[ids[i]]);
            received += end[i] - begin[i];
            if (!checked_first) {
                assert(begin[i] == first && end[i] == last);
                checked_first = true;
            }
        }
        assert(received == rows / peers + (rank < rows % peers));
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

int main() {
    CheckOrderedBands({0, 0, 0});
    CheckOrderedBands({1, 0, 63});
    CheckOrderedBands({1389, 0, 2082, 649});
    CheckOrderedBands({2048, 2048});
    // Full receiver quota makes rank 1 a donor and then a receiver.
    // Tied donor ranks prefer rank 1. Equal-size slots prefer the higher expert.
    Check(3, {0, 0, 0, 4, 4, 4, 4, 4, 4}, {4, 3, -1, 6, -1, -1, -1, -1, -1}, 0, 4);
    Check(2, {10, 10, 990, 590}, {2, -1, -1, -1}, 0, 780);
    Check(2, {990, 590, 10, 10}, {-1, -1, 0, -1}, 210, 990);
    Check(2, {990, 590, 10, 10}, {}, 0, 0, false);
    // Small imbalances also move rows, even below one column block.
    Check(2, {501, 399, 300, 400}, {-1, -1, 0, -1}, 401, 501);
    Check(2, {400, 399, 401, 400}, {2, -1, -1, -1}, 0, 1);
    Check(2, {400, 400, 400, 400}, {-1, -1, -1, -1}, 0, 0);
    // The same donor supplies fifteen receivers in sub-block intervals.
    std::vector<int> peak(16 * 6, 192);
    for (int rank = 0; rank < 15; ++rank) {
        peak[rank * 6] -= rank < 6 ? 63 : (rank < 12 ? 43 : 42);
    }
    std::fill(peak.end() - 6, peak.end(), 319);
    std::vector<int> borrowed(peak.size(), -1);
    for (int rank = 0; rank < 15; ++rank) borrowed[rank * 6] = 90 + rank % 6;
    Check(16, peak, borrowed, 0, 63);
    // Small inputs retain exact cuts and give the first rank the remainder.
    Check(2, {2, 1, 0, 0}, {-1, -1, 0, -1}, 1, 2);
}
