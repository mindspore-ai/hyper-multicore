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
"""Filter unsupported KDA registrations and prepare CANN-generated ACLNN sources."""

from pathlib import Path
import re
import sys


_KDA_OP_SECTIONS = re.compile(
    r"^\[HyperMegaKda(?:FsCore|Grad|Decode)?\][ \t]*\n.*?(?=^\[|\Z)",
    re.MULTILINE | re.DOTALL,
)


def _filter_device_ops(path: Path) -> None:
    """Leave other generated operator sections intact."""
    content = path.read_text(encoding="utf-8")
    filtered = _KDA_OP_SECTIONS.sub("", content)
    if content != filtered:
        path.write_text(filtered, encoding="utf-8")


# CANN 9.1 may emit a standalone HCCL server-list call for a SHMEM-only op
# without declaring the list. Restrict the workaround to this exact argument list.
_ORPHAN_CALL = re.compile(
    r"^[ \t]*NnopbaseSetHcclServerTypeList\s*\(\s*\*\s*executor\s*,\s*"
    r"hcclServerTypeList\s*,\s*socSupportList\s*,\s*socSupportListLen\s*\)\s*;[ \t]*$",
    re.MULTILINE,
)


def _prepare_aclnn(source: Path, output: Path) -> None:
    """Reject unknown generator output instead of deleting arbitrary calls."""
    content = source.read_text(encoding="utf-8")
    if not re.search(r"\bhcclServerTypeList\s*\[", content):
        content, count = _ORPHAN_CALL.subn("", content)
        if count > 1 or re.search(r"\bhcclServerTypeList\b", content):
            raise ValueError(f"Unexpected HCCL server list in {source.name}, check the CANN generator")
    output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--aclnn":
        _prepare_aclnn(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 2:
        _filter_device_ops(Path(sys.argv[1]))
    else:
        raise SystemExit("Expected an ops-info file or --aclnn INPUT OUTPUT")
