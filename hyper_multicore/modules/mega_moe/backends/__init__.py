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
"""Load the compact or indexed expert implementation only when requested."""
from functools import lru_cache
from importlib import import_module
from types import ModuleType

from ..formats import format_profile


@lru_cache(maxsize=3)
def get_backend(precision: str, *, separate_replica_layout: bool = False, indexed: bool = False) -> ModuleType:
    """Load only the backend needed for this expert configuration."""
    if precision == "block_fp8":
        precision = "mxfp8"
    profile = format_profile(precision)
    if indexed or profile.uses_scales:
        provider = "replica_backend" if separate_replica_layout and not indexed else "backend"
        return import_module(f"..indexed.{provider}", __name__)
    return import_module(".bf16.backend", __name__)
