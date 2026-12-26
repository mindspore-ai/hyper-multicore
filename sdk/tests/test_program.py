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
"""Program-local dispatch identity and binding errors."""

import pytest

from hmc_sdk import link_program, load_component


def test_same_local_id_isolated_across_programs(scale_root):
    """Dispatch identities belong to individual program entries."""
    manifest = scale_root / "component.toml"
    source = manifest.read_text(encoding="utf-8")
    second = source[source.index("[[programs]]"):].replace("scale", "grad").replace("Scale", "Grad")
    manifest.write_text(source + "\n" + second, encoding="utf-8")
    spec = load_component(scale_root)
    assert [item.tasks[0].local_id for item in spec.programs] == [101, 101]
    forward = link_program(spec, "scale", "arch22")
    backward = link_program(spec, "grad", "arch22")
    assert backward.program_id != forward.program_id
    assert backward.task_table_digest != forward.task_table_digest
    with pytest.raises(ValueError, match="stale"):
        backward.check_compatible(forward)


def test_mapping_is_bound_to_target_and_implementation(scale_root):
    """Reusing a mapping must not silently change its device implementation."""
    component = load_component(scale_root)
    first = link_program(component, "scale", "arch22")
    first.check_compatible(link_program(component, "scale", "arch22"))
    with pytest.raises(ValueError, match="stale"):
        first.check_compatible(link_program(component, "scale", "arch35"))
    manifest = scale_root / "component.toml"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("ScaleTile", "AlternateTile"), encoding="utf-8")
    changed = link_program(load_component(scale_root), "scale", "arch22")
    with pytest.raises(ValueError, match="stale"):
        changed.check_compatible(first)
    with pytest.raises(ValueError, match="unsupported"):
        link_program(component, "unknown", "arch22")


def test_duplicate_local_id_fails(scale_root):
    manifest = scale_root / "component.toml"
    source = manifest.read_text(encoding="utf-8")
    second = source[source.index("[[programs.tasks]]"):].replace("ScaleRows", "AnotherTask")
    manifest.write_text(source + "\n" + second, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate local_id"):
        load_component(scale_root)


@pytest.mark.parametrize(("before", "after"), [
    ("local_id = 101", "local_id = 0"),
    ("local_id = 101", "local_id = 10"),
    ("local_id = 101", "local_id = 4294967296"),
    ("local_id = 101", "local_id = true"),
    ('"worker"', '"ordered"'),
    ('"queued"', '"native"'),
    ('"queued"', '"unknown"'),
    ('"plan.lower_rows"', '""'),
    ('device_impl = "ScaleRows"', ''),
    ('["x", "alpha", "y"]', '["no_input"]'),
    ('["scale_tile"]', '["undefined"]'),
    ("{vector=1}", "{vector=2}"),
    ("{vector=1}", "{cube=1, vector=1}"),
])
def test_unbound_or_unsupported_task(scale_root, before, after):
    """An entry cannot publish a partial or unsupported task table."""
    path = scale_root / "component.toml"
    path.write_text(path.read_text(encoding="utf-8").replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError):
        load_component(scale_root)
