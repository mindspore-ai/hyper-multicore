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
"""Validate one installed framework pair against the same public wheel on a real device."""

import argparse
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from _test_mega_mhc import test_diagnostics_forward_backward

import hyper_multicore
from hyper_multicore.runtime import validate_native_compatibility


def main() -> None:
    """Check wheel provenance, all expected variants, actual selection and native execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("matrix", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.wheel.read_bytes()).hexdigest()
    installed = metadata.distribution("hyper-multicore")
    origin = json.loads(installed.read_text("direct_url.json"))
    assert origin["archive_info"]["hashes"]["sha256"] == digest
    assert Path(hyper_multicore.__file__).resolve() == installed.locate_file("hyper_multicore/__init__.py").resolve()
    assert util.find_spec("hmc_sdk") is None
    selected = validate_native_compatibility()
    info = selected["build_info"]
    with ZipFile(args.wheel) as wheel:
        assert info == json.loads(wheel.read("hyper_multicore/build_info.json"))
    matrix = json.loads(args.matrix.read_text())
    expected = {(item["torch_version"], item["pta_build_version"]) for item in matrix["targets"]}
    assert info["build_mode"] == "all" and not info.get("components")
    assert len(info["variants"]) == len(expected)
    assert {(v["torch_version"], v["pta_version"]) for v in info["variants"]} == expected
    actual = selected["actual"]
    record, = [v for v in info["variants"] if v["id"] == selected["variant"]["id"]]
    for field in ("torch_version", "pta_version", "torch_cxx11_abi"):
        assert record[field] == actual[field], (field, record[field], actual[field])
    with tempfile.TemporaryDirectory() as work:
        test_diagnostics_forward_backward(Path(work))
    print(json.dumps({"wheel_sha256": digest, "adapter": record["id"], "runtime": actual,
                      "mhc_forward_backward_profile_dump": "passed"}, sort_keys=True))


if __name__ == "__main__":
    main()
