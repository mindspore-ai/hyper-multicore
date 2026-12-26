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
"""Tasks layer: FillConfig implementations for each operator type."""

from importlib import import_module

_EXPORTS = {
    "FillConfig": ".task_base",
    "fill_task_block": ".task_base",
    "quant_batch_matmul_tiling": ".cann",
    "tiling_cache_context": ".cann",
    "typed_tiling": ".cann",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> object:  # pylint: disable=invalid-name
    """Resolve the stable public surface without importing the whole scheduler."""
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
