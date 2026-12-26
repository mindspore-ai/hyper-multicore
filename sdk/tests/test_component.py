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
"""Manifest validation and component source boundaries."""

from dataclasses import FrozenInstanceError
import shutil

import pytest

from hmc_sdk import load_component


def test_manifest_is_data_only(scale_root):
    spec = load_component(scale_root)
    assert spec.key == "acme.scale"
    assert spec.programs[0].ports[0].shape == ("M", "N")
    assert spec.programs[0].ports[1].shape == ()
    assert spec.programs[0].tasks[0].primitives == ("scale_tile",)
    assert spec.exports[0].module == "acme_scale"
    assert "include/tile.h" in dict(spec.file_hashes)
    with pytest.raises(FrozenInstanceError):
        spec.programs[0].tasks[0].local_id = 7


def test_snapshot_is_relocatable_and_tracks_header_content(scale_root, tmp_path):
    first = load_component(scale_root)
    other = shutil.copytree(scale_root, tmp_path / "independent")
    assert first == load_component(other)
    (other / "include/tile.h").write_bytes(b"changed")
    assert first != load_component(other)


@pytest.mark.parametrize("path", ["../outside.cpp", "/etc/passwd", "host/../host/op.cpp", "host/missing.cpp"])
def test_reject_invalid_source(scale_root, path):
    manifest = scale_root / "component.toml"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("host/op.cpp", path), encoding="utf-8")
    with pytest.raises(ValueError, match="path|missing"):
        load_component(scale_root)


@pytest.mark.parametrize("relative", ["component.toml", "device/scale.cpp", "include/tile.h"])
def test_refuse_symlink_escape(scale_root, tmp_path, relative):
    path = scale_root / relative
    external = tmp_path / "outside"
    path.rename(external)
    path.symlink_to(external)
    with pytest.raises(ValueError, match="escaped|symlink"):
        load_component(scale_root)


@pytest.mark.parametrize(("before", "after"), [
    ('sdk_api = "1"', 'sdk_api = "2"'),
    ('name = "scale"', 'name = "scale"\nunsupported = 1'),
    ('"arch22", "arch35"', '"arch22", "arch22"'),
    ('"arch22", "arch35"', ''),
    ('alignment_bytes=4', 'alignment_bytes=3'),
    ('shape=["M","N"]', 'shape=[true]'),
    ('access="write"', 'access="bad"'),
    ('name="alpha"', 'name="x"'),
    ('requires = ["core"]', 'requires = "core"'),
    ('host = ["host/op.cpp"]', 'host = []'),
])
def test_strict_manifest_fields(scale_root, before, after):
    """Reject invalid values before a declaration can enter a product."""
    path = scale_root / "component.toml"
    path.write_text(path.read_text(encoding="utf-8").replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError, match="component.toml"):
        load_component(scale_root)
