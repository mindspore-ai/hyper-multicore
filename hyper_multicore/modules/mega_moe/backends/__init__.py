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
"""Load the selected expert implementation only when requested."""
from functools import lru_cache
from importlib import import_module
from types import ModuleType


@lru_cache(maxsize=3)
def get_backend(graph_kind: str) -> ModuleType:
    """Load only the selected worker family."""
    if graph_kind == "classic":
        return import_module(".bf16.backend", __name__)
    if graph_kind == "staged":
        return import_module("..indexed.backend", __name__)
    if graph_kind == "packed_replica":
        return import_module("..indexed.replica_backend", __name__)
    raise ValueError(f"Unknown MegaMoE graph kind {graph_kind!r}")
