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
"""Materialize a host-only development package using the native build's exact plan and staging rules."""

import argparse
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Never mix host-only sources with a compiled installation."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path, help="New or empty import directory")
    parser.add_argument("--ops", help="Comma-separated components (default: product catalog)")
    parser.add_argument("--link", action="store_true", help="Link unchanged Python files to this checkout")
    options = parser.parse_args()
    target = options.directory.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        parser.error("Choose an empty directory")
    prepare = runpy.run_path(str(ROOT / "sdk/product.py"))["prepare_python"]
    prepare(target, ROOT / "packaging/product.toml", ops=options.ops, link=options.link)


if __name__ == "__main__":
    main()
