// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Standalone CPU entry for bounded indexed Push. No device initialization or tensor payloads.
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "mega_moe/replica_selection.h"

namespace {
using namespace hyper_multicore::moe_route;
using Rows = std::vector<int32_t>;

struct Array {
    Rows &data;
    size_t offset = 0;
    Array operator[](int32_t i) const { return {data, offset + i}; }
    int32_t GetValue(int32_t i) const { return data.at(offset + i); }
    void SetValue(int32_t i, int32_t value) const { data.at(offset + i) = value; }
};

void Read(Rows &values) {
    for (auto &value : values) {
        if (!(std::cin >> value) || value < 0) throw std::invalid_argument("Invalid placement input");
    }
}

void Write(const Rows &values) {
    for (auto value : values) std::cout << value << ' ';
    std::cout << '\n';
}

// A narrow match has up to two cuts per expert, with one guest per receiving rank.
// Expand the ordered cuts to the same intervals returned directly by capacity repair.
void ExpandCuts(ReplicaCapacityPlan<Array> &plan, Array copies, Array keep) {
    int32_t experts = plan.peers * plan.home;
    Rows lower(experts, INT32_MAX), upper(experts, INT32_MAX), first(experts, -1), second(experts, -1);
    OrderReplicaCuts(copies, keep, Array{lower}, Array{upper}, Array{first}, Array{second},
                     plan.peers, plan.slots, plan.slots - 1);
    for (int32_t e = 0; e < experts; ++e) {
        if (first[e] < 0) continue;
        plan.begin.SetValue(first[e], lower[e]);
        plan.end.SetValue(first[e], upper[e]);
        if (second[e] < 0) continue;
        plan.begin.SetValue(second[e], upper[e]);
        plan.end.SetValue(second[e], INT32_MAX);
    }
}

void Replay() {
    int32_t peers, home, slots, cap, percent;
    constexpr int32_t words = 48 * 1024 / sizeof(int32_t);
    if (!(std::cin >> peers >> home >> slots >> cap >> percent) || peers < 2 || peers > words / peers ||
        home < 1 || home > words / peers || slots < 1 || slots > home || cap <= 0 || percent < 100) {
        throw std::invalid_argument("Invalid indexed Push geometry");
    }
    const int32_t experts = peers * home, width = home + slots;
    Rows nodes(peers), edges(peers * peers), logical(peers * experts), totals(experts);
    Read(nodes);
    Read(edges);
    Read(logical);
    int64_t sum = 0;
    for (size_t i = 0; i < logical.size(); ++i) {
        sum += logical[i];
        if (sum > INT32_MAX) throw std::invalid_argument("Route count exceeds INT32");
        totals[i % experts] += logical[i];
    }
    Rows ids(peers * slots), begin(ids.size()), end(ids.size());
    Rows copies(peers), keep(3 * peers), loads(4 * ReplicaStride(peers)), scratch(experts);
    ReplicaCapacityPlan<Array> plan{{ids}, {begin}, {end}, peers, home, slots};
    bool narrow = false;
    auto limit = SelectHotReplicas(plan, Array{totals}, Array{nodes}, Array{edges}, Array{copies},
        Array{loads}, Array{keep}, Array{scratch}, cap, percent, false, narrow);
    if (limit < 0) throw std::invalid_argument("Replica capacity repair failed");
    if (narrow) ExpandCuts(plan, {copies}, {keep});
    Write(ids);
    Rows prefixes(experts);
    for (int32_t src = 0; src < peers; ++src) {
        Rows output(peers * width);
        const auto *counts = logical.data() + src * experts;
        for (int32_t e = 0; e < experts; ++e) {
            prefixes[e] += counts[e];
            output[e / home * width + e % home] = counts[e];
        }
        for (int32_t i = 0; i < peers * slots; ++i) {
            const auto e = ids[i];
            if (e < 0) continue;
            int32_t moved = ReplicaRows(begin[i], end[i], prefixes.at(e), counts[e]);
            output[i / slots * width + home + i % slots] = moved;
            output[e / home * width + e % home] -= moved;
        }
        Write(output);
    }
}
}  // namespace

int main() {
    try {
        Replay();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
