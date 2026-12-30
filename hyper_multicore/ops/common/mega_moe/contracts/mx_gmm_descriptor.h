// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#ifndef HYPER_MULTICORE_MX_GMM_DESCRIPTOR_H_
#define HYPER_MULTICORE_MX_GMM_DESCRIPTOR_H_

#include <cstddef>
#include <cstdint>
#include "mx_row_wave.h"

namespace MulticoreMx {
constexpr uint32_t MX_GMM_MAGIC = 0x4D58474D;
constexpr uint32_t MX_GMM_VERSION = 1;
constexpr uint32_t MX_GMM_TASK_TYPE = 142;
constexpr uint32_t MX_GMM_MAX_BUFFERS = 64;
constexpr uint32_t MX_GMM_DYNAMIC_GROUP = 1;
constexpr uint32_t MX_GMM_PREZEROED_OUTPUT = 2;
constexpr uint32_t MX_GMM_WAVE_VERSION = 2;
constexpr uint32_t MX_GMM_WAVE_FIRST = 1U << 2;
constexpr uint32_t MX_GMM_WAVE_SECOND = 2U << 2;
constexpr uint32_t MX_GMM_WAVE_INDEX_SHIFT = 2;
constexpr uint32_t MX_GMM_WAVE_INDEX_MASK = 0xFU << MX_GMM_WAVE_INDEX_SHIFT;
constexpr uint32_t MX_GMM_WAVE_COUNT_SHIFT = 6;
constexpr uint32_t MX_GMM_WAVE_COUNT_MASK = 0xFU << MX_GMM_WAVE_COUNT_SHIFT;
constexpr uint32_t MX_GMM_SCHEDULE_SHIFT = 10;
constexpr uint32_t MX_GMM_ARGUMENT_SHIFT = MX_GMM_SCHEDULE_SHIFT + 3;
constexpr uint32_t MX_GMM_GROUP_FLAGS = (1U << MX_GMM_SCHEDULE_SHIFT) - 1;

enum class MxLayout : uint32_t { NN = 0, NT = 1, TN = 2 };
enum class MxOutput : uint32_t { BF16 = 0, FP32 = 1 };
enum class MxGmmPartition : uint32_t { INDEXED_WAVES, REPLICA_BANDS };
enum class MxGmmSchedule : uint32_t {
  DEFAULT = 0, UP_CLAIM = 1, DOWN_PUBLISH = 2, NT_FIRST = 3, NT_SECOND = 4, TN_CLAIM = 5
};

struct MxGmmDescriptor {
  uint32_t magic, version, size, layout, flags;
  uint32_t x_scale_position, w_scale_position, cube_index, cube_count;
  uint32_t m, n, k, base_m, base_n, base_k;
  uint32_t k_al1, k_bl1, scale_k, db_l0c, output_dtype;
  uint64_t x_offset, w_offset, y_offset, x_scale_offset, w_scale_offset, group_list_offset;
};
static_assert(sizeof(MxGmmDescriptor) == 128, "MX descriptor size mismatch");
static_assert(offsetof(MxGmmDescriptor, x_offset) == 80, "MX byte offset layout mismatch");
static_assert(offsetof(MxGmmDescriptor, group_list_offset) == 120, "MX group offset layout mismatch");

#ifdef __NPU_ARCH__
#define MX_DESCRIPTOR_INLINE __aicore__ inline
#else
#define MX_DESCRIPTOR_INLINE inline
#endif

MX_DESCRIPTOR_INLINE uint32_t DecodeMxGmmWaveCount(uint32_t flags) {
  const uint32_t count = (flags & MX_GMM_WAVE_COUNT_MASK) >> MX_GMM_WAVE_COUNT_SHIFT;
  return count == 0 ? 2U : count;
}

MX_DESCRIPTOR_INLINE uint32_t DecodeMxGmmWaveIndex(uint32_t flags) {
  const uint32_t index_plus1 = (flags & MX_GMM_WAVE_INDEX_MASK) >> MX_GMM_WAVE_INDEX_SHIFT;
  return index_plus1 == 0 ? UINT32_MAX : index_plus1 - 1U;
}

MX_DESCRIPTOR_INLINE uint32_t EncodeMxGmmWaveFlags(uint32_t wave_idx, uint32_t wave_count) {
  if (wave_count == 2) {
    return (wave_idx + 1U) << MX_GMM_WAVE_INDEX_SHIFT;
  }
  return ((wave_idx + 1U) << MX_GMM_WAVE_INDEX_SHIFT) | (wave_count << MX_GMM_WAVE_COUNT_SHIFT);
}

MX_DESCRIPTOR_INLINE bool IsMxGmmTileShapeValid(const MxGmmDescriptor& r) {
  if (r.base_m == 64) {
    return r.base_n == 128 || r.base_n == 256;
  }
  if (r.base_m == 128 && r.base_n == 128) {
    return true;
  }
  // These large tiles require the 256 KiB L0C on Ascend950 (3510).
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 3510)
  return false;
#else
  return (r.base_m == 256 && r.base_n == 128) || (r.base_m == 128 && r.base_n == 256);
#endif
}

MX_DESCRIPTOR_INLINE bool IsMxGmmTilingValid(const MxGmmDescriptor& r) {
  const bool scale256 = r.k_al1 == 256 && r.k_bl1 == 256 && r.scale_k == 256;
  const bool scale512 = r.k_al1 == 512 && r.k_bl1 == 512 && r.scale_k == 512;
  const bool tile256 = scale256 && IsMxGmmTileShapeValid(r);
  const bool tile512 = scale512 && r.base_m == 128 && r.base_n == 128;
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ == 3510)
  if (r.base_m == 256 && r.base_n == 256 && scale256 && r.db_l0c == 1) {
    return true;
  }
#endif
  return (tile256 || tile512) && r.db_l0c == 2;
}

MX_DESCRIPTOR_INLINE MxGmmSchedule DecodeMxGmmSchedule(uint32_t flags) {
  return static_cast<MxGmmSchedule>((flags >> MX_GMM_SCHEDULE_SHIFT) & 7U);
}

MX_DESCRIPTOR_INLINE uint32_t MxGmmScheduleArgument(uint32_t flags) {
  return flags >> MX_GMM_ARGUMENT_SHIFT;
}

MX_DESCRIPTOR_INLINE bool IsMxGmmActivationScheduleValid(const MxGmmDescriptor& r, MxGmmSchedule policy) {
  const auto layout = static_cast<MxLayout>(r.layout);
  if (r.output_dtype != static_cast<uint32_t>(MxOutput::BF16)) return false;
  if (policy == MxGmmSchedule::NT_FIRST || policy == MxGmmSchedule::NT_SECOND) {
    return layout == MxLayout::NT && r.version == MX_GMM_VERSION;
  }
  if (layout != MxLayout::NN || r.version != MX_GMM_WAVE_VERSION) return false;
  return policy == MxGmmSchedule::UP_CLAIM ||
         (policy == MxGmmSchedule::DOWN_PUBLISH && r.base_m == 256 && r.base_n == 256 && r.n % 256 == 0);
}

MX_DESCRIPTOR_INLINE bool IsMxGmmScheduleValid(const MxGmmDescriptor& r, bool replica) {
  const auto policy = DecodeMxGmmSchedule(r.flags);
  const uint32_t value = MxGmmScheduleArgument(r.flags);
  if (policy == MxGmmSchedule::DEFAULT) return value == 0;
  if (!replica || !value || !(r.flags & MX_GMM_DYNAMIC_GROUP)) return false;
  if (policy == MxGmmSchedule::TN_CLAIM) {
    return r.layout == static_cast<uint32_t>(MxLayout::TN) && (r.flags & MX_GMM_PREZEROED_OUTPUT) &&
           r.output_dtype == static_cast<uint32_t>(MxOutput::FP32);
  }
  return IsMxGmmActivationScheduleValid(r, policy);
}

MX_DESCRIPTOR_INLINE bool IsMxGmmModeValid(const MxGmmDescriptor& r, bool replica) {
  if (!IsMxGmmScheduleValid(r, replica)) return false;
  const uint32_t flags = r.flags & MX_GMM_GROUP_FLAGS;
  const uint32_t wave_idx = DecodeMxGmmWaveIndex(flags);
  const uint32_t wave_count = DecodeMxGmmWaveCount(flags);
  const bool wave_bits_clean = !(flags & ~(MX_GMM_DYNAMIC_GROUP | MX_GMM_WAVE_INDEX_MASK | MX_GMM_WAVE_COUNT_MASK));
  const bool wave = replica && r.version == MX_GMM_WAVE_VERSION && r.layout != static_cast<uint32_t>(MxLayout::TN)
    && (flags & MX_GMM_DYNAMIC_GROUP) && wave_bits_clean
    && wave_count >= 2 && wave_count <= MX_GMM_WAVE_MAX && wave_idx < wave_count;
  // The ordinary worker only supports whole groups. Only a replica TN
  // projection can rely on empty outputs having been cleared at launch.
  const bool prezeroed = replica && r.layout == static_cast<uint32_t>(MxLayout::TN);
  const uint32_t allowed = MX_GMM_DYNAMIC_GROUP | (prezeroed ? MX_GMM_PREZEROED_OUTPUT : 0U);
  const bool whole = r.version == MX_GMM_VERSION && !(flags & ~allowed);
  return whole || wave;
}

MX_DESCRIPTOR_INLINE bool IsMxGmmDescriptorValid(const MxGmmDescriptor& r, bool replica) {
  return r.magic == MX_GMM_MAGIC && IsMxGmmModeValid(r, replica) && r.size == sizeof(r)
    && r.layout <= static_cast<uint32_t>(MxLayout::TN) && r.cube_count > 0 && r.cube_index < r.cube_count
    && r.n > 0
    && IsMxGmmTilingValid(r) && r.base_k == 128
    && r.x_scale_position < MX_GMM_MAX_BUFFERS && r.w_scale_position < MX_GMM_MAX_BUFFERS
    && r.output_dtype <= static_cast<uint32_t>(MxOutput::FP32) && r.group_list_offset % 8 == 0;
}
MX_DESCRIPTOR_INLINE bool ResolveMxGmmGroup(MxGmmDescriptor& r, uint64_t start, uint64_t end, uint32_t cubes,
                                             MxGmmPartition partition) {
  if (r.version == MX_GMM_WAVE_VERSION) {
    const auto wave = DecodeMxGmmWaveIndex(r.flags);
    const auto count = DecodeMxGmmWaveCount(r.flags);
    if (partition == MxGmmPartition::REPLICA_BANDS) {
      // The replica planner, quantization and Combine all use this fixed cut.
      // Only indexed queues may collapse a small expert onto the first wave.
      if (count != 2 || wave >= count) return false;
      const uint64_t cut = start + MxRowWaveCut(end - start);
      start = wave == 0 ? start : cut;
      end = wave == 0 ? cut : end;
    } else {
      uint64_t begin = 0, limit = 0;
      MxRowWaveSlice(end - start, wave, count, cubes, begin, limit);
      end = start + limit;
      start += begin;
    }
  }
  const uint64_t expert = r.group_list_offset / 8;
  const uint64_t output_bytes = r.output_dtype == static_cast<uint32_t>(MxOutput::BF16) ? 2 : 4;
  if (r.layout == static_cast<uint32_t>(MxLayout::TN)) {
    r.x_offset += start * r.m;
    r.w_offset += start * r.n;
    const uint64_t scale_pair = start / 64 + expert;
    r.x_scale_offset += scale_pair * r.m * 2;
    r.w_scale_offset += scale_pair * r.n * 2;
    r.k = end - start;
  } else {
    r.x_offset += start * r.k;
    r.y_offset += start * r.n * output_bytes;
    r.x_scale_offset += start * ((r.k + 63) / 64) * 2;
    r.m = end - start;
  }
  return true;
}
#undef MX_DESCRIPTOR_INLINE
}  // namespace MulticoreMx
#endif
