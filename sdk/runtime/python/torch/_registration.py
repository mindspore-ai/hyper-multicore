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
"""Load and validate the installed product's Torch adapter exactly once."""

import torch

from hyper_multicore._loader import (
    NativeComponentUnavailableError,
    load_torch_npu,
    get_multicore_paths,
    preload_vendor_library,
    native_loading, native_context, native_ready,
)
from hyper_multicore.torch._checks import check_adapter


def _load_native() -> None:
    """Register the ABI-specific native adapter once on first operation."""
    if native_ready("torch"):
        return
    load_torch_npu()
    vendor_root, adapter_path = get_multicore_paths()
    with native_loading("torch") as needed:
        if not needed:
            return
        preload_vendor_library(vendor_root)
        try:
            torch.ops.load_library(str(adapter_path))
            check_adapter()
        except (AttributeError, OSError, RuntimeError) as error:
            raise NativeComponentUnavailableError(
                "[HP-NATIVE-FRAMEWORK-ADAPTER-LOAD-FAILED] component=multicore framework=torch "
                f"library={adapter_path} error={error}; {native_context()}. "
                "Check the Python/Torch/torch_npu/CANN version combination and rebuild the Torch adapter."
            ) from error
