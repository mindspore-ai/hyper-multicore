# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""A minimal inference-only Torch binding."""
import torch

from hyper_multicore.runtime import load_native as _load_native


def vector_double(x: torch.Tensor) -> torch.Tensor:
    """Double a contiguous NPU vector of 32 float32 elements."""
    _load_native()
    return torch.ops.hyper_multicore.sdk_vector_double(x)
