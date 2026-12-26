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
"""Version-one client calls, independent of private implementation modules."""
import inspect

import pytest

import hmc_sdk
from hmc_sdk.build.dispatch import DispatchTable, bind_dispatch
from hmc_sdk.build.native import initialize
from hmc_sdk.core.writer import PlanWriter


def test_public_entry_points():
    """New optional capabilities may extend this set."""
    assert hmc_sdk.SDK_API_VERSION == "1"
    assert {"load_component", "link_program", "resolve", "ComponentSpec", "ProgramSpec",
            "BuildPlan", "Provider", "FrameworkVariant"} <= set(hmc_sdk.__all__)
    for name in hmc_sdk.__all__:
        assert getattr(hmc_sdk, name) is not None


@pytest.mark.parametrize("function,required,optional", [
    (hmc_sdk.load_component, "root", {}),
    (hmc_sdk.link_program, "component entry target", {}),
    (hmc_sdk.resolve, "components targets", {"lock": (), "features": (), "variants": (), "toolchain": "unspecified"}),
    (initialize, "destination", {"shmem": False}),
    (bind_dispatch, "component entry target lowerings", {}),
    (PlanWriter, "workers task_capacity event_capacity", {}),
    (PlanWriter.emit, "self core opcode count split_value", {"waits": None, "signals": None, "poll_interval_us": 0}),
    (PlanWriter.reorder, "self core ids", {}),
    (PlanWriter.finalize, "self", {}),
    (DispatchTable.device_header, "self compiled", {}),
])
def test_existing_calls_and_defaults(function, required, optional):
    """Preserve positional meaning, keyword spelling and defaults, allowing optional additions."""
    signature = inspect.signature(function)
    names = required.split()
    values = dict.fromkeys(names)
    assert list(signature.bind(*values.values()).arguments) == names
    signature.bind(**values, **optional)
    for key, value in optional.items():
        assert signature.parameters[key].default == value


def test_v1_manifest_and_optional_resources(tmp_path):
    """The public CLI template needs only one manifest, even with communication."""
    project = tmp_path / "client"
    initialize(project, shmem=True)
    assert not (project / "product.toml").exists()
    text = (project / "component.toml").read_text()
    assert "[native]" in text and 'sdk_api = "1"' in text
    assert 'requires = ["shmem"]' in text
    assert "_registration" not in text and "_loader" not in text
