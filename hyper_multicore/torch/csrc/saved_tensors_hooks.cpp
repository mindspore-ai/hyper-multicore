/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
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
#include <ATen/SavedTensorHooks.h>

extern "C" __attribute__((visibility("default")))
void *hyper_multicore_active_saved_tensors_pack_hook() {
  try {
    auto hooks = at::SavedTensorDefaultHooks::get_hooks();
    if (!hooks) {
      return nullptr;
    }
    // Caller must invoke under the GIL (ctypes.PyDLL) and release this reference.
    return hooks->first.release();
  } catch (...) {
    return nullptr;
  }
}
