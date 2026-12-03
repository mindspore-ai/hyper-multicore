/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_GATE_LAUNCH_BUFFER_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_GATE_LAUNCH_BUFFER_H_

#include <cstdint>

#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

namespace l0op {

/**
 * @brief Bind a contiguous UINT8 view whose launch shape describes its readable bytes.
 * @param buffer Borrowed tensor, replaced on success if launch metadata needs a view.
 * @param min_bytes Minimum readable view length in bytes.
 * @param address_alignment Required alignment of the start of a nonempty view.
 * @param executor Owns any descriptor created by this function. The data is borrowed.
 * @return ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID for an invalid view, or an executor error.
 */
inline aclnnStatus PrepareMegaGateLaunchBuffer(const aclTensor *&buffer, int64_t min_bytes,
                                               uintptr_t address_alignment, aclOpExecutor &executor) {
  CHECK_RET(buffer != nullptr && buffer->GetDataType() == op::DataType::DT_UINT8 &&
              buffer->GetStorageFormat() == ge::FORMAT_ND,
            ACLNN_ERR_PARAM_INVALID);
  const auto &view_shape = buffer->GetViewShape();
  CHECK_RET(view_shape.GetDimNum() == 1 && op::IsContiguous(buffer), ACLNN_ERR_PARAM_INVALID);
  const auto &storage_shape = buffer->GetStorageShape();
  const int64_t storage_bytes = storage_shape.GetShapeSize();
  const int64_t view_bytes = view_shape.GetDim(0);
  const int64_t view_offset = buffer->GetViewOffset();
  const int64_t storage_offset = buffer->IsFromWorkspace() ? 0 : buffer->GetStorageOffset();
  CHECK_RET(view_bytes >= min_bytes && storage_offset >= 0 && storage_offset <= storage_bytes &&
              view_offset >= 0 && view_offset <= storage_bytes - storage_offset &&
              view_bytes <= storage_bytes - storage_offset - view_offset,
            ACLNN_ERR_PARAM_INVALID);
  if (view_bytes > 0) {
    CHECK_RET(buffer->GetStorageAddr() != nullptr &&
                reinterpret_cast<uintptr_t>(buffer->GetData()) % address_alignment == 0,
              ACLNN_ERR_PARAM_INVALID);
  }
  if (storage_shape != view_shape || buffer->GetOriginalShape() != view_shape) {
    // Keep the device address while giving tiling the bounded view shape.
    const aclTensor *launch_buffer = executor.CreateView(buffer, view_shape, view_offset);
    CHECK_RET(launch_buffer != nullptr, ACLNN_ERR_INNER_NULLPTR);
    launch_buffer->SetStorageShape(view_shape);
    launch_buffer->SetOriginalShape(view_shape);
    buffer = launch_buffer;
  }
  return ACLNN_SUCCESS;
}

}  // namespace l0op

#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_GATE_LAUNCH_BUFFER_H_
