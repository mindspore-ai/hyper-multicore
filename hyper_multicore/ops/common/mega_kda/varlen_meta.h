/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef HYPER_MEGA_KDA_VARLEN_META_H
#define HYPER_MEGA_KDA_VARLEN_META_H

#include <stdint.h>

namespace MegaKdaVarlen {

// Per-token uint32 metadata layout (token_meta[0 .. seqLocal - 1]):
//   bits 0..1   : fwd_valid_prev = min(3, pos_in_doc)        (0..3)
//   bits 2..3   : bwd_valid_next = min(3, dist_to_doc_end)   (0..3)
//   bit  4      : is_first_seg   (doc_id(t) == doc_id(chunk_start - 1))
//   bit  5      : is_last_seg    (doc_id(t) == doc_id(chunk_start + 63))
//   bit  6      : is_doc_start   (global_t == doc_start)
//   bit  7      : rev_halo_valid (t < 3 && doc_id(G0 + t) == doc_id(G0 - 1))
//   bits 8..15  : doc_local_id   (0..63 within chunk c = t / 64)
//   bits 16..23 : seg_start      (0..63 first row in chunk with same doc_local_id)
//   bits 24..31 : seg_end        (0..63 last row in chunk with same doc_local_id)
constexpr uint32_t TOK_FWD_VALID_MASK  = 0x3U;
constexpr uint32_t TOK_BWD_VALID_SHIFT = 2U;
constexpr uint32_t TOK_BWD_VALID_MASK  = 0x3U;
constexpr uint32_t TOK_IS_FIRST_SEG    = 1U << 4;
constexpr uint32_t TOK_IS_LAST_SEG     = 1U << 5;
constexpr uint32_t TOK_IS_DOC_START    = 1U << 6;
constexpr uint32_t TOK_REV_HALO_VALID  = 1U << 7;
constexpr uint32_t TOK_DOC_LOCAL_SHIFT = 8U;
constexpr uint32_t TOK_SEG_START_SHIFT = 16U;
constexpr uint32_t TOK_SEG_END_SHIFT   = 24U;

// Per-chunk uint32 metadata layout (chunk_meta[0 .. numChunks - 1], located at offset seqLocal uint32s):
//   bit  0     : carry_H               (entire chunk continues prev chunk doc)
//   bit  1     : has_internal_boundary (doc_id(c*64) != doc_id(c*64 + 63))
//   bit  2     : has_any_first_seg     (doc_id(c*64) == doc_id(c*64 - 1))
//   bits 4..7  : mixed_diag16_mask     (bit a = 1 iff 16-row subblock a has internal boundary)
constexpr uint32_t CHUNK_CARRY_H               = 1U << 0;
constexpr uint32_t CHUNK_HAS_INTERNAL_BOUNDARY = 1U << 1;
constexpr uint32_t CHUNK_HAS_ANY_FIRST_SEG     = 1U << 2;
constexpr uint32_t CHUNK_MIXED_DIAG16_SHIFT    = 4U;

}  // namespace MegaKdaVarlen

#endif  // HYPER_MEGA_KDA_VARLEN_META_H
