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
"""Source snapshots for the offline planner, with no compiled operator dependencies."""

from pathlib import Path

import pytest


@pytest.fixture
def scale_root(tmp_path: Path) -> Path:
    """Create inert source inputs and a Python file that must never be imported."""
    root = tmp_path / "scale"
    for directory in ("host", "device", "include"):
        (root / directory).mkdir(parents=True)
    manifest = Path(__file__).parent / "fixtures/scale/component.toml"
    (root / "component.toml").write_bytes(manifest.read_bytes())
    (root / "host/op.cpp").write_bytes(b"host")
    (root / "host/plan.py").write_text("raise RuntimeError('must not execute')", encoding="utf-8")
    (root / "device/scale.cpp").write_bytes(b"device")
    (root / "include/tile.h").write_bytes(b"tile")
    return root
