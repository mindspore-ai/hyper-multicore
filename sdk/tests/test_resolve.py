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
"""Synthetic product selections. No vendor source or operator package is required."""

import json
from dataclasses import replace

import pytest

from hmc_sdk import FrameworkVariant, Provider, load_component, resolve

TARGETS = ("arch22", "arch35")
CORE = Provider("core", "1", "a" * 64, TARGETS)
TORCH = Provider("torch", "1", "b" * 64, TARGETS, ("core",))
COMM = Provider("comm", "1", "c" * 64, TARGETS, ("core@1",))
MX = Provider("mx", "1", "d" * 64, ("arch35",), ("comm",))
LOCK = (TORCH, CORE, COMM, MX)


def _entry(name, executor="pipeline", options=""):
    return f"""
[[programs]]
entry = "{name}"
executor = "{executor}"
host_entry = "Host_{name}"
device_entry = "Kernel_{name}"
host_sources = ["{name}_host.cpp"]
device_sources = ["{name}.cpp"]
layout = "test"
protocol = "local"
ports = []
{options}
"""


def _component(root, name, entries, requires):
    """Read a real manifest against inert, component-owned source snapshots."""
    directory = root / name
    directory.mkdir()
    (directory / "host.cpp").write_bytes(b"host")
    for entry in entries:
        (directory / f"{entry}.cpp").write_bytes(entry.encode())
        (directory / f"{entry}_host.cpp").write_bytes(entry.encode())
    source = f"""
namespace = "example"
name = "{name}"
version = "1"
sdk_api = "1"
targets = ["arch22", "arch35"]
requires = {json.dumps(requires)}
exports = [{{public_name="{name}", module="{name}", symbol="run"}}]
[sources]
host = ["host.cpp"]
"""
    (directory / "component.toml").write_text(source + "".join(entries.values()), encoding="utf-8")
    return load_component(directory)


@pytest.fixture(name="gate")
def _gate(tmp_path):
    return _component(tmp_path, "gate", {name: _entry(name) for name in ("route", "route_grad")}, ["torch"])


@pytest.fixture(name="full")
def _full(tmp_path, gate):
    mhc = _component(tmp_path, "mhc", {"mhc": _entry("mhc"), "mhc_grad": _entry("mhc_grad")}, ["torch"])
    entries = {"moe": _entry("moe", "native"), "moe_grad": _entry("moe_grad", "native")}
    for name in ("mx", "mx_grad"):
        entries[name] = _entry(name, "native", 'targets = ["arch35"]\nrequires = ["mx"]')
    moe = _component(tmp_path, "moe", entries, ["torch", "comm"])
    return gate, mhc, moe


def test_gate_train_selects_route_and_grad_without_comm(gate):
    plan = resolve([gate], TARGETS, lock=LOCK)
    assert plan.host_entries == ("Host_route", "Host_route_grad")
    for target in plan.targets:
        assert target.providers == (CORE, TORCH)
        assert target.device_sources == (("example.gate", "route.cpp"), ("example.gate", "route_grad.cpp"))
    assert plan == resolve([gate], TARGETS, lock=[CORE, TORCH])


def test_common_host_and_per_target_devices(full):
    """Only selected devices contribute to the common set of host registrations."""
    plan = resolve(full, TARGETS, lock=LOCK)
    arch22, arch35 = plan.targets
    assert len(plan.host_entries) == 8
    assert "Host_mx_grad" in plan.host_entries
    assert ("example.moe", "mx_grad_host.cpp") in plan.host_sources
    assert len(arch22.programs) == 6
    assert len(arch35.programs) == 8
    assert len(arch22.excluded) == 2
    assert not arch35.excluded
    assert MX not in arch22.providers
    assert arch35.providers.index(COMM) < arch35.providers.index(MX)
    assert ("example.moe", "mx_grad.cpp") not in arch22.device_sources
    assert ("example.moe", "mx_grad.cpp") in arch35.device_sources
    narrow = resolve(full, ["arch22"], lock=[CORE, TORCH, COMM])
    assert "Host_mx" not in narrow.host_entries
    assert ("example.moe", "mx_grad_host.cpp") not in narrow.host_sources
    assert "mx.cpp" not in dict(narrow.components[-1].file_hashes)


def test_input_order_does_not_change_plan_or_fingerprint(full, tmp_path):
    plan = resolve(full, TARGETS, lock=LOCK)
    other = resolve(reversed(full), reversed(TARGETS), lock=reversed(LOCK))
    assert plan.to_json() == other.to_json()
    assert str(tmp_path) not in plan.to_json()
    assert json.loads(plan.to_json())["fingerprint"] == plan.fingerprint
    assert plan.fingerprint != resolve(full, TARGETS, lock=LOCK, toolchain="different").fingerprint
    assert plan.fingerprint != resolve(full, TARGETS, lock=(*LOCK[1:], replace(TORCH, version="2"))).fingerprint


def test_patches_are_ordered_inputs(scale_root):
    for name in ("first", "second"):
        (scale_root / name).write_bytes(name.encode())
    manifest = scale_root / "component.toml"
    source = manifest.read_text(encoding="utf-8")
    results = []
    for names in (["first", "second"], ["second", "first"]):
        manifest.write_text(source.replace("[sources]", f"[sources]\npatches = {json.dumps(names)}"), encoding="utf-8")
        results.append(resolve([load_component(scale_root)], TARGETS, lock=LOCK).fingerprint)
    assert results[0] != results[1]


@pytest.mark.parametrize(("lock", "error"), [
    ([TORCH], "missing provider"),
    ([CORE, TORCH, TORCH], "conflicting lock"),
    ([CORE, replace(TORCH, requires=("core@2",))], "provider conflict"),
    ([replace(CORE, requires=("torch",)), TORCH], "cycle"),
    ([CORE, replace(TORCH, targets=("arch22",))], "does not support"),
])
def test_dependency_errors_before_build(gate, lock, error):
    with pytest.raises(ValueError, match=error):
        resolve([gate], TARGETS, lock=lock)


def test_conflicting_transitive_pin_even_after_visit(gate):
    with pytest.raises(ValueError, match="provider conflict"):
        resolve([gate], TARGETS, lock=LOCK, features=["comm", "core@2"])


def test_selection_errors(gate):
    """Reject incompatible product selections before compilation."""
    with pytest.raises(ValueError, match="at least one"):
        resolve([], TARGETS)
    with pytest.raises(ValueError, match="no entry"):
        resolve([gate], ["unknown"], lock=LOCK)
    with pytest.raises(ValueError, match="duplicate component"):
        resolve([gate, replace(gate, version="2")], TARGETS)
    with pytest.raises(ValueError, match="duplicate export"):
        resolve([gate, replace(gate, namespace="other")], TARGETS)
    with pytest.raises(ValueError, match="duplicate host"):
        resolve([gate, replace(gate, namespace="other", exports=())], TARGETS, lock=LOCK)


def test_framework_selector_must_be_unique(gate):
    adapter = FrameworkVariant("first", "2.12.0", "2.12.0", True)
    with pytest.raises(ValueError, match="duplicate adapter key"):
        resolve([gate], TARGETS, variants=[adapter, replace(adapter, name="second")], lock=LOCK)
    other = replace(adapter, name="second", torch_cxx11_abi=False)
    plan = resolve([gate], TARGETS, variants=[other, adapter], lock=LOCK)
    assert plan.variants == (adapter, other)


def test_unused_variant_source_does_not_invalidate_narrow_product(full, tmp_path):
    selected = resolve(full, ("arch22",), lock=LOCK)
    combined = resolve(full, TARGETS, lock=LOCK)
    (tmp_path / "moe/mx.cpp").write_bytes(b"revised")
    updated = (*full[:2], load_component(tmp_path / "moe"))
    assert selected == resolve(updated, ("arch22",), lock=LOCK)
    assert combined.fingerprint != resolve(updated, TARGETS, lock=LOCK).fingerprint


def test_invalid_selector_type(gate):
    with pytest.raises(ValueError, match="collection"):
        resolve([gate], "arch22", lock=LOCK)


def test_build_versions_cannot_masquerade_as_distinct_adapter_keys():
    with pytest.raises(ValueError, match="release key"):
        FrameworkVariant("first", "2.12.0+cpu", "2.12.0.post3", True)
