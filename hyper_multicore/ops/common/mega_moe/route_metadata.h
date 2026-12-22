// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "route_validation.h"
#include "contracts/mx_token_wave.h"

// Shared lowering of the current [source,expert] count table. The exact-count
// and bounded entries use the same offsets, units, partitioning and stores.
namespace hyper_multicore::moe_route {
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPad;
using AscendC::DataCopyPadExtParams;
using AscendC::GetBlockIdx;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::SetFlag;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TPosition;
using AscendC::WaitFlag;

__aicore__ inline int64_t Aligned(int64_t n) { return (n + 7) / 8 * 8; }
template <typename T>
__aicore__ inline void Load(LocalTensor<T> local, GM_ADDR address, int64_t count) {
    GlobalTensor<T> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(local, global, copy, pad);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
}

template <typename T>
__aicore__ inline void Store(GM_ADDR address, LocalTensor<T> local, int64_t count) {
    GlobalTensor<T> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(global, local, copy);
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

// Each remote peer keeps its records until this invocation finishes.
__aicore__ inline void BuildIndexStaging(GM_ADDR ranges, int32_t ep, int64_t capacity) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    const int32_t range_words = Aligned(2 * ep);
    pipe.InitBuffer(storage, (range_words + Aligned(ep)) * sizeof(int32_t));
    auto layout = storage.Get<int32_t>();
    auto offsets = layout[range_words];
    Load(layout, ranges, 2 * ep);
    int32_t prefix = 0;
    for (int32_t peer = 0; peer < ep; ++peer) {
        // The local peer's range is zero and needs no staging.
        const int32_t rows = layout.GetValue(2 * peer + 1);
        offsets.SetValue(peer, prefix);
        prefix += (rows + 3) / 4 * 4;
    }
    if (prefix > capacity + 3 * (ep - 1)) AscendC::Trap();
    Store(ranges + 2 * ep * sizeof(int32_t), offsets, ep);
}

// The row prefix is computed once. Reuse its scratch for the element units
// after the row store completes; no larger UB contract or second count scan.
template <typename T>
__aicore__ inline void StoreUnits(GM_ADDR rows, LocalTensor<T> values, int64_t count,
                                 int32_t hidden, int64_t unit_bytes) {
    Store(rows, values, count);
    if (hidden != 1) {
        for (int64_t i = 0; i < count; ++i) values.SetValue(i, values.GetValue(i) * hidden);
        Store(rows + unit_bytes, values, count);
    }
}

// Independent integer accumulators shorten the scalar dependency chain.
// Every count still reaches the caller's validation policy; int64 sums retain
// the full count domain, including malformed rows rejected at SourceTotal.
template <typename Validation>
__aicore__ inline int64_t SumCounts(LocalTensor<int32_t> counts, int64_t base,
    int64_t step, int32_t begin, int32_t end, Validation& validation) {
    int64_t a = 0, b = 0, c = 0, d = 0;
    int32_t i = begin;
    for (; i + 3 < end; i += 4) {
        const int32_t n0 = counts.GetValue(base + i * step);
        const int32_t n1 = counts.GetValue(base + (i + 1) * step);
        const int32_t n2 = counts.GetValue(base + (i + 2) * step);
        const int32_t n3 = counts.GetValue(base + (i + 3) * step);
        validation.Count(n0);
        validation.Count(n1);
        validation.Count(n2);
        validation.Count(n3);
        a += n0; b += n1; c += n2; d += n3;
    }
    for (; i < end; ++i) {
        const int32_t n = counts.GetValue(base + i * step);
        validation.Count(n);
        a += n;
    }
    return (a + b) + (c + d);
}

struct MetadataLayout {
    int32_t p, e, rank, hidden, stride, local, row_stride, header;
    int64_t span, offset_unit_bytes, size_unit_bytes;
};

struct MetadataScratch {
    LocalTensor<int32_t> counts;
    LocalTensor<int64_t> out;
    LocalTensor<int32_t> length;
    LocalTensor<int64_t> groups;
};

__aicore__ inline void StoreSourceSummary(const MetadataLayout& layout, LocalTensor<int32_t> counts,
    LocalTensor<int64_t> groups, GM_ADDR summary, int32_t source, int64_t base,
    int64_t prefix, int32_t minimum, int32_t maximum) {
    const auto p = layout.p, local = layout.local, row_stride = layout.row_stride, header = layout.header;
    int64_t received = 0;
    bool active = true;
    for (int32_t j = 0; j < local; ++j) {
        int64_t expert_rows = 0;
        for (int32_t peer = 0; peer < p; ++peer) {
            expert_rows += counts.GetValue(peer * row_stride + header + source * local + j);
        }
        received += expert_rows;
        active = active && expert_rows > 0;
    }
    for (int32_t j = 0; j < 3; ++j) groups.SetValue(j, counts.GetValue(base + j));
    groups.SetValue(3, prefix);
    groups.SetValue(4, minimum);
    groups.SetValue(5, maximum);
    groups.SetValue(6, received);
    groups.SetValue(7, active);
    Store(summary + static_cast<int64_t>(source) * 8 * sizeof(int64_t), groups, 8);
}

template <bool Summarize, typename Validation>
__aicore__ inline int64_t FullSourcePrefix(const MetadataLayout& layout, MetadataScratch& scratch,
    Validation& validation, int64_t base, int32_t source, int32_t& minimum, int32_t& maximum) {
    const auto e = layout.e, rank = layout.rank, header = layout.header;
    auto& [counts, out, length, groups] = scratch;
    int64_t prefix = 0;
    for (int32_t expert = 0; expert < e; ++expert) {
        const int32_t n = counts.GetValue(base + header + expert);
        validation.Count(n);
        if constexpr (Summarize) {
            minimum = n < minimum ? n : minimum;
            maximum = n > maximum ? n : maximum;
        }
        out.SetValue(expert, prefix);
        if (source == rank) length.SetValue(expert, n);
        prefix += n;
    }
    return prefix;
}

// Indexed replicas keep the logical sort order. A physical segment can
// start partway through a logical expert. Reuse out before widening to i64.
struct IndexedRouteValidation : BoundedRouteValidation {
    GM_ADDR starts;
    __aicore__ inline void Resolve(const MetadataLayout& layout, MetadataScratch& scratch,
                                   int32_t source, int64_t base, int64_t total) const {
        if (!starts) return;
        const bool own = source == layout.rank;
        const int32_t first = own ? 0 : layout.rank * layout.local;
        const int32_t width = own ? layout.e : layout.local;
        const int32_t pitch = (layout.e + 15) / 16 * 16;
        auto narrow = scratch.out.ReinterpretCast<int32_t>();
        Load(narrow, starts + (static_cast<int64_t>(source) * pitch + first) * sizeof(int32_t), width);
        for (int32_t j = width - 1; j >= 0; --j) {
            const int64_t start = narrow.GetValue(j);
            const int32_t n = scratch.counts.GetValue(base + layout.header + first + j);
            if (start < 0 || start + n > total) AscendC::Trap();
            if (own) scratch.out.SetValue(j, start);
            const int32_t group = first + j - layout.rank * layout.local;
            if (group >= 0 && group < layout.local) scratch.groups.SetValue(group, start);
        }
    }
};

template <bool Summarize, typename Validation>
__aicore__ inline void BuildSourceMetadata(const MetadataLayout& layout, MetadataScratch& scratch,
    GM_ADDR input, GM_ADDR offsets, GM_ADDR sizes, GM_ADDR summary,
    int32_t begin, int32_t owned, Validation& validation, GM_ADDR index_ranges) {
    const auto& [p, e, rank, hidden, stride, local, row_stride, header, span,
                 offset_unit_bytes, size_unit_bytes] = layout;
    auto& [counts, out, length, groups] = scratch;
    // Summary also consumes destination columns. Other entries need only
    // their source rows; preserve the global mask separately on later groups.
    const int32_t prefix_words = header && begin ? 8 : 0;
    if constexpr (Summarize) {
        Load(counts, input, span);
    } else {
        Load(counts[prefix_words], input + static_cast<int64_t>(begin) * row_stride * 4,
             static_cast<int64_t>(owned - 1) * row_stride + e + header);
        if (prefix_words) Load(counts, input, header);
    }
    for (int32_t source = begin; source < begin + owned; ++source) {
        const int64_t base = Summarize ? static_cast<int64_t>(source) * row_stride :
            prefix_words + static_cast<int64_t>(source - begin) * row_stride;
        validation.Source(counts, base);
        int64_t prefix = 0;
        int32_t index_begin = 0, index_count = 0;
        int32_t minimum = INT32_MAX, maximum = INT32_MIN;
        if (Summarize || source == rank) {
            prefix = FullSourcePrefix<Summarize>(layout, scratch, validation, base, source,
                                                 minimum, maximum);
            if constexpr (!Summarize) {
                for (int32_t j = 0; j < local; ++j)
                    groups.SetValue(j, out.GetValue(rank * local + j));
            }
        } else {
            // Remote sources publish only this rank's expert slice.
            const int32_t first = rank * local;
            prefix = SumCounts(counts, base + header, 1, 0, first, validation);
            index_begin = static_cast<int32_t>(prefix);
            for (int32_t j = 0; j < local; ++j) {
                const int32_t n = counts.GetValue(base + header + first + j);
                validation.Count(n);
                groups.SetValue(j, prefix);
                prefix += n;
            }
            index_count = static_cast<int32_t>(prefix - index_begin);
            prefix += SumCounts(counts, base + header, 1, first + local, e, validation);
        }
        validation.SourceTotal(prefix);
        if constexpr (std::is_same_v<Validation, IndexedRouteValidation>) {
            validation.Resolve(layout, scratch, source, base, prefix);
        }
        if constexpr (Summarize) {
            StoreSourceSummary(layout, counts, groups, summary, source, base, prefix, minimum, maximum);
            for (int32_t j = 0; j < local; ++j) groups.SetValue(j, out.GetValue(rank * local + j));
        }
        StoreUnits(offsets + (3 * stride + source * local) * 8, groups, local, hidden, offset_unit_bytes);
        if (source == rank) {
            StoreUnits(offsets, out, e, hidden, offset_unit_bytes);
            StoreUnits(sizes, length, e, hidden, size_unit_bytes);
        }
        if (index_ranges != nullptr) {
            auto pair = groups.ReinterpretCast<int32_t>();
            pair.SetValue(0, index_begin);
            pair.SetValue(1, index_count);
            Store(index_ranges + source * 2 * sizeof(int32_t), pair, 2);
        }
    }
}

__aicore__ inline void LoadDestinationColumns(LocalTensor<int32_t> counts, GM_ADDR input, int32_t p,
    int32_t width, int32_t row_stride, int32_t column) {
    GlobalTensor<int32_t> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(input) + column);
    const DataCopyExtParams copy{static_cast<uint16_t>(p), static_cast<uint32_t>(width * 4),
                                static_cast<uint32_t>((row_stride - width) * 4), 0, 0};
    const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyPad(counts, global, copy, pad);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
}

template <typename Validation>
__aicore__ inline void BuildDestinationMetadata(const MetadataLayout& layout, MetadataScratch& scratch,
    GM_ADDR input, GM_ADDR offsets, GM_ADDR sizes, int32_t begin, int32_t owned,
    int32_t programs, Validation& validation,
    __gm__ MulticoreMx::WaveDestination *wave_destinations, int32_t compute_rows) {
    const auto& [p, e, rank, hidden, stride, local, row_stride, header, span,
                 offset_unit_bytes, size_unit_bytes] = layout;
    auto& [counts, out, length, groups] = scratch;
    // Load just this owner's destination columns. DataCopyPad rounds each
    // local row to 32 bytes; external row stride and padding stay explicit.
    const int32_t width = owned * local;
    const int64_t local_stride = Aligned(width);
    const bool compact_columns = programs > 1 && p * local_stride <= Aligned(span);
    if (compact_columns) {
        LoadDestinationColumns(counts, input, p, width, row_stride, header + begin * local);
    } else {
        // Tiny unpadded matrices can require more row padding than the
        // existing scratch contract. Keep their original packed traversal.
        Load(counts, input, span);
    }
    for (int32_t dest = begin; dest < begin + owned; ++dest) {
        int64_t prefix = 0;
        uint32_t tile_prefix = 0;
        for (int32_t j = 0; j < local; ++j) {
            int64_t source_prefix = 0;
            const int64_t step = compact_columns ? local_stride : row_stride;
            const int64_t base = compact_columns ? (dest - begin) * local + j :
                header + dest * local + j;
            if (dest == rank) {
                for (int32_t source = 0; source < p; ++source) {
                    const int32_t n = counts.GetValue(base + source * step);
                    out.SetValue(source * local + j, prefix + source_prefix);
                    length.SetValue(source * local + j, n);
                    source_prefix += n;
                }
            } else {
                // Source blocks validate all counts. This owner needs two
                // integer reductions, rather than the remote full prefix.
                ExactRouteValidation unchecked;
                source_prefix = SumCounts(counts, base, step, 0, rank, unchecked);
                groups.SetValue(j, prefix + source_prefix);
                source_prefix += SumCounts(counts, base, step, rank, p, unchecked);
            }
            if (wave_destinations != nullptr) {
                auto entry = wave_destinations + dest * local + j;
#if __NPU_ARCH__ == 2201
                // A3 bypass stores address only the first 32 bytes of each 128-byte line.
                auto pair = groups[Aligned(local)].ReinterpretCast<uint32_t>();
                pair.SetValue(0, prefix);
                pair.SetValue(1, tile_prefix);
                Store(reinterpret_cast<GM_ADDR>(entry), pair, 2);
#else
                AscendC::WriteGmByPassDCache(&entry->row_begin, static_cast<uint32_t>(prefix));
                AscendC::WriteGmByPassDCache(&entry->tile_begin, tile_prefix);
#endif
                tile_prefix += source_prefix / compute_rows + (source_prefix % compute_rows != 0);
            }
            prefix += source_prefix;
            if (dest == rank) groups.SetValue(j, prefix);
        }
        validation.DestinationTotal(prefix);
        if (dest == rank) {
            // GMM group_list always remains in row units in both views.
            Store(offsets + 4 * stride * 8, groups, local);
            if (hidden != 1) Store(offsets + offset_unit_bytes + 4 * stride * 8, groups, local);
        }
        if (dest == rank) {
            for (int32_t j = 0; j < local; ++j) groups.SetValue(j, out.GetValue(rank * local + j));
        }
        StoreUnits(offsets + (stride + dest * local) * 8, groups, local, hidden, offset_unit_bytes);
        if (dest == rank) {
            StoreUnits(offsets + 2 * stride * 8, out, e, hidden, offset_unit_bytes);
            StoreUnits(sizes + stride * 4, length, e, hidden, size_unit_bytes);
        }
    }
}

template <bool Summarize, typename Validation>
__aicore__ inline void BuildMetadata(GM_ADDR input, GM_ADDR offsets, GM_ADDR sizes,
    int32_t p, int32_t e, int32_t rank, int32_t hidden, int32_t stride, int32_t group,
    int32_t programs, int32_t bytes, int32_t row_stride, int32_t header,
    Validation validation, GM_ADDR summary = nullptr, GM_ADDR zero_storage = nullptr, int32_t zero_bytes = 0,
    GM_ADDR index_ranges = nullptr, __gm__ MulticoreMx::WaveDestination *wave_destinations = nullptr,
    int32_t compute_rows = 0, int32_t block = GetBlockIdx(), int32_t blocks = GetBlockNum()) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
#if __NPU_ARCH__ == 2201
    pipe.InitBuffer(buffer, bytes + (wave_destinations ? 32 : 0));
#else
    pipe.InitBuffer(buffer, bytes);
#endif
    auto memory = buffer.Get<int32_t>();
    const int64_t span = (p - 1) * row_stride + e + header;
    const int32_t local = e / p;
    const MetadataLayout layout{p, e, rank, hidden, stride, local, row_stride, header, span,
                                static_cast<int64_t>(4 * stride + local) * 8,
                                static_cast<int64_t>(2 * stride) * 4};
    const int64_t counts_words = bytes / sizeof(int32_t) - 3 * stride - 2 * Aligned(local);
    MetadataScratch scratch{memory, memory[counts_words].ReinterpretCast<int64_t>(), memory[counts_words + 2 * stride],
                            memory[counts_words + 3 * stride].ReinterpretCast<int64_t>()};
    for (int32_t program = block; program < 2 * programs; program += blocks) {
        const bool source = program < programs;
        const int32_t begin = (source ? program : program - programs) * group;
        const int32_t owned = p - begin < group ? p - begin : group;
        if (source) {
            BuildSourceMetadata<Summarize>(layout, scratch, input, offsets, sizes, summary, begin, owned, validation,
                                           index_ranges);
        } else {
            BuildDestinationMetadata(layout, scratch, input, offsets, sizes, begin, owned, programs, validation,
                                     wave_destinations, compute_rows);
        }
    }
    if (zero_bytes > 0) {
        // Reuse the metadata UB after its final store. Each block owns disjoint 32-byte lines.
        const int32_t words = zero_bytes / sizeof(int32_t);
        const int32_t chunk = bytes < 1024 ? bytes / 32 * 8 : 256;
        AscendC::Duplicate(memory, 0, chunk);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int64_t start = static_cast<int64_t>(block) * chunk; start < words;
             start += static_cast<int64_t>(blocks) * chunk) {
            const int32_t left = words - start;
            Store(zero_storage + start * sizeof(int32_t), memory, left < chunk ? left : chunk);
        }
    }
}
}  // namespace hyper_multicore::moe_route
