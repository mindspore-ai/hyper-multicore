# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Two implemented precision backends behind the shared public expert module."""
from functools import lru_cache
from importlib import import_module
from types import ModuleType


@lru_cache(maxsize=3)
def get_backend(precision: str, *, separate_replica_layout: bool = False) -> ModuleType:
    """Load only the backend needed for this expert configuration."""
    if precision == "block_fp8":
        precision = "mxfp8"
    if precision == "mxfp8" and separate_replica_layout:
        return import_module("hyper_multicore.modules.mega_moe.backends.mxfp8.replica_backend")
    if precision not in ('bf16', 'mxfp8'):
        raise ValueError("MegaMoE precision must be bf16, mxfp8 or block_fp8")
    return import_module(f'{__name__}.{precision}.backend')
