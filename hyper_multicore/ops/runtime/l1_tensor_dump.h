/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MULTICORE_SCHEDULER_L1_TENSOR_DUMP_H
#define MULTICORE_SCHEDULER_L1_TENSOR_DUMP_H

#include "kernel_operator.h"
#include "runtime_storage_bounds.h"

namespace MulticoreRuntime {

using namespace AscendC;  // NOLINT(build/namespaces)

constexpr uint32_t L1_DUMP_MAGIC = 0x4C314450;
constexpr uint32_t L1_DUMP_VERSION = 2;
constexpr uint32_t L1_DUMP_MAX_RECORDS = 4096;
constexpr uint32_t L1_DUMP_PHASE_BEFORE = 1;
constexpr uint32_t L1_DUMP_PHASE_AFTER = 2;
constexpr uint32_t L1_DUMP_STATUS_PENDING = 0;
constexpr uint32_t L1_DUMP_STATUS_CAPTURED = 1;

struct L1DumpHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t enabled;
  uint32_t record_count;
  uint32_t record_stride;
  uint32_t records_offset;
  uint32_t payload_offset;
  uint32_t total_bytes;
};

struct L1DumpRecord {
  uint32_t task_id;
  uint32_t phase;
  uint32_t parameter_position;
  uint32_t source_offset_low;
  uint32_t source_offset_high;
  uint32_t payload_offset;
  uint32_t payload_bytes;
  uint32_t status;
  uint32_t task_index;
  uint32_t worker_id;
  uint32_t padding[6];  // A core must not write a cache line containing another core's status.
};

static_assert(sizeof(L1DumpHeader) == 32, "L1DumpHeader ABI must remain 32 bytes");
static_assert(sizeof(L1DumpRecord) == DIAGNOSTIC_BUFFER_ALIGNMENT,
              "L1DumpRecord ABI must remain one 64-byte data-cache line");

__aicore__ inline bool ReadL1DumpHeader(GM_ADDR buffer, uint64_t buffer_bytes, L1DumpHeader &header) {
  const bool has_buffer_bounds = buffer_bytes != UINT64_MAX;
  if (has_buffer_bounds && (buffer == nullptr || buffer_bytes < sizeof(L1DumpHeader) ||
                            reinterpret_cast<uint64_t>(buffer) % DIAGNOSTIC_BUFFER_ALIGNMENT != 0)) {
    AscendC::Trap();
    return false;
  }
  GlobalTensor<uint32_t> header_words;
  header_words.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(buffer), sizeof(L1DumpHeader) / sizeof(uint32_t));
  DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(header_words[0]);
  PipeBarrier<PIPE_ALL>();
  if (header_words.GetValue(0) != L1_DUMP_MAGIC || header_words.GetValue(1) != L1_DUMP_VERSION ||
      header_words.GetValue(2) == 0) {
    return false;
  }
  header.record_count = header_words.GetValue(3);
  header.record_stride = header_words.GetValue(4);
  header.records_offset = header_words.GetValue(5);
  header.payload_offset = header_words.GetValue(6);
  header.total_bytes = header_words.GetValue(7);
  const uint64_t records_end =
    static_cast<uint64_t>(header.records_offset) + static_cast<uint64_t>(header.record_count) * header.record_stride;
  if (header.record_count > L1_DUMP_MAX_RECORDS || header.record_stride != sizeof(L1DumpRecord) ||
      header.records_offset < sizeof(L1DumpHeader) ||
      (has_buffer_bounds && header.records_offset % DIAGNOSTIC_BUFFER_ALIGNMENT != 0) ||
      records_end > header.payload_offset || header.payload_offset > header.total_bytes ||
      header.total_bytes > buffer_bytes) {
    AscendC::Trap();
    return false;
  }
  return true;
}

/**
 * @brief Capture the selected task tensors into the borrowed diagnostic view.
 * @param buffer_bytes Writable view length in bytes from buffer. The caller
 * supplies source tensor addresses valid for the selected records.
 */
__aicore__ inline void CaptureL1TaskTensors(GM_ADDR buffer, GM_ADDR *parameters, uint32_t task_id, uint32_t phase,
                                            uint32_t worker_id, uint64_t buffer_bytes) {
  L1DumpHeader header{};
  if (!ReadL1DumpHeader(buffer, buffer_bytes, header)) {
    return;
  }
  auto *dump_buffer = reinterpret_cast<__gm__ uint8_t *>(buffer);
  for (uint32_t record_index = 0; record_index < header.record_count; ++record_index) {
    __gm__ uint8_t *record_address = dump_buffer + header.records_offset + record_index * header.record_stride;
    GlobalTensor<uint32_t> record_words;
    record_words.SetGlobalBuffer((__gm__ uint32_t *)(record_address), sizeof(L1DumpRecord) / sizeof(uint32_t));
    DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(record_words[0]);
    PipeBarrier<PIPE_ALL>();
    if (record_words.GetValue(0) != task_id || record_words.GetValue(1) != phase ||
        record_words.GetValue(7) != L1_DUMP_STATUS_PENDING ||
        (record_words.GetValue(9) != 0xFFFFFFFF && record_words.GetValue(9) != worker_id)) {
      continue;
    }
    uint64_t source_offset =
      static_cast<uint64_t>(record_words.GetValue(3)) | (static_cast<uint64_t>(record_words.GetValue(4)) << 32);
    uint32_t parameter_position = record_words.GetValue(2);
    uint32_t record_payload_offset = record_words.GetValue(5);
    uint32_t payload_bytes = record_words.GetValue(6);
    if (record_payload_offset < header.payload_offset ||
        static_cast<uint64_t>(record_payload_offset) + payload_bytes > header.total_bytes) {
      AscendC::Trap();
      return;
    }
    if (payload_bytes != 0) {
      GlobalTensor<uint8_t> source_bytes;
      GlobalTensor<uint8_t> destination_bytes;
      source_bytes.SetGlobalBuffer((__gm__ uint8_t *)(parameters[parameter_position]) + source_offset, payload_bytes);
      destination_bytes.SetGlobalBuffer(dump_buffer + record_payload_offset, payload_bytes);
      DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(source_bytes);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t byte_index = 0; byte_index < payload_bytes; ++byte_index) {
        destination_bytes.SetValue(byte_index, source_bytes.GetValue(byte_index));
      }
      DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(destination_bytes);
      PipeBarrier<PIPE_ALL>();
    }
    record_words.SetValue(7, L1_DUMP_STATUS_CAPTURED);
    DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE>(record_words[0]);
    PipeBarrier<PIPE_ALL>();
  }
}

// Legacy worker launches supply a trusted diagnostic allocation via its header.
__aicore__ inline void CaptureL1TaskTensors(GM_ADDR buffer, GM_ADDR *parameters, uint32_t task_id, uint32_t phase,
                                            uint32_t worker_id) {
  CaptureL1TaskTensors(buffer, parameters, task_id, phase, worker_id, UINT64_MAX);
}

}  // namespace MulticoreRuntime

#endif  // MULTICORE_SCHEDULER_L1_TENSOR_DUMP_H
