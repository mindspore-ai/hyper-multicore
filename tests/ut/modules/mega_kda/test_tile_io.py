# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Check tile bounds in the real inline helpers with host-backed tensor views."""
from pathlib import Path
import subprocess


def test_zero_padding_keeps_live_rows(tmp_path):
    """Check the valid rows after clearing an incomplete tile."""
    include = Path(__file__).resolve().parents[4] / "hyper_multicore/ops/common/mega_kda"
    # Use raw BF16 bits, including NaN and infinity, to detect accidental arithmetic masking.
    (tmp_path / "kernel_operator.h").write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#define __aicore__
namespace AscendC {
using bfloat16_t = uint16_t;
template<class T> struct LocalTensor {
    T* data;
    LocalTensor operator[](unsigned i) const { return {data + i}; }
    T GetValue(unsigned i) const { return data[i]; }
    template<class U> LocalTensor<U> ReinterpretCast() const { return {reinterpret_cast<U*>(data)}; }
};
template<class T> struct GlobalTensor { const T* data; unsigned count; };
template<class T> void Duplicate(LocalTensor<T> dst, T value, unsigned count) {
    std::fill_n(dst.data, count, value);
}
template<class T> void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, unsigned count) {
    assert(count > 0 && count <= src.count);
    std::copy_n(src.data, count, dst.data);
}
}
""", encoding="utf-8")
    source = tmp_path / "tile.cpp"
    source.write_text(r"""
#include <cmath>
#include "kda_tile_io.h"

int main() {
    constexpr unsigned rows = 16, width = 128, n = rows * width;
    uint16_t src[n], dst[n + 1];
    std::fill_n(src, n, 0x3f80);
    for (unsigned valid = 0; valid <= rows; ++valid) {
        for (uint16_t poison : {0x7fc1, 0x7f80, 0xff80}) {
            std::fill_n(dst, n + 1, poison);
            MegaKdaTile::LoadSeqTileZeroPad({dst}, {src, valid * width}, valid, rows, width);
            for (unsigned i = 0; i < n; ++i) assert(dst[i] == (i < valid * width ? src[i] : 0));
            assert(dst[n] == poison);
        }
        float cache[n + 1];
        std::fill_n(cache, valid * width, 1.f);
        std::fill(cache + valid * width, cache + n + 1, INFINITY);
        MegaKdaTile::ZeroTail({cache}, valid, rows, width);
        for (unsigned i = 0; i < n; ++i) assert(cache[i] == (i < valid * width ? 1.f : 0.f));
        assert(std::isinf(cache[n]));
    }
    uint32_t flags[] = {0, 0, 1, 0, 1};
    float values[] = {NAN, INFINITY, 1.f, 2.f, -INFINITY, NAN, 3.f, 4.f};
    MegaKdaTile::ZeroOutsideSegment<1>({values}, {flags}, 1, 4, 2);
    float expected[] = {0, 0, 1, 2, 0, 0, 3, 4};
    assert(std::equal(values, values + 8, expected));
}
""", encoding="utf-8")
    exe = tmp_path / "tile"
    subprocess.run(["g++", "-std=c++17", "-I", str(tmp_path), "-I", str(include), str(source), "-o", str(exe)],
                   check=True)
    subprocess.run([str(exe)], check=True)
