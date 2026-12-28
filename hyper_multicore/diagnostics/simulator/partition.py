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
"""Map row ownership between two uniform partitions of the same stage set."""


def _index(stages, rows, size):
    """Require a bijection between tasks and contiguous stage tiles."""
    if size <= 0 or rows <= 0 or not stages:
        raise ValueError("Expected positive rows and a nonempty partition")
    count = (rows + size - 1) // size
    names = {name for name, _ in stages.values()}
    index = {key: task for task, key in stages.items()}
    if (len(stages) != len(index) or len(index) != count * len(names)
            or any(not isinstance(i, int) or not 0 <= i < count for _, i in index)):
        raise ValueError("Incomplete or duplicate task partition")
    return names, index


def tile_lineage(rows: int, source: dict, source_size: int, target: dict, target_size: int) -> dict:
    """Return each target task's source fragments, including a possible short last tile.

    Both mappings associate task IDs with (stage, tile index). Stages must cover
    the same row domain independently. No duration or event edges are inferred.
    """
    names, index = _index(source, rows, source_size)
    if names != _index(target, rows, target_size)[0]:
        raise ValueError("Source and target stages differ")
    result = {}
    for tid, (stage, ordinal) in target.items():
        begin = ordinal * target_size
        end = min(begin + target_size, rows)
        parts = []
        for part in range(begin // source_size, (end - 1) // source_size + 1):
            overlap = min(end, (part + 1) * source_size) - max(begin, part * source_size)
            parts.append({"task": index[stage, part], "rows": overlap})
        result[tid] = parts
    return result
