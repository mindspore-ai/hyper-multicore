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
"""Remove generated device registrations excluded by the selected target."""

from pathlib import Path
import re
import sys


def _filter_device_ops(path: Path, excluded: list[str]) -> None:
    """Preserve every other section, including unrelated CANN defaults."""
    names = "|".join(map(re.escape, excluded))
    pattern = re.compile(r"^\[(?:" + names + r")\][ \t]*\n.*?(?=^\[|\Z)", re.MULTILINE | re.DOTALL)
    content = path.read_text(encoding="utf-8")
    filtered = pattern.sub("", content)
    if content != filtered:
        path.write_text(filtered, encoding="utf-8")


if __name__ == "__main__":
    _filter_device_ops(Path(sys.argv[1]), sys.argv[2:])
