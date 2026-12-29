# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Exercise validation and valid boundary cases on CPU."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch

from hyper_multicore.modules.mega_kda import MegaKda, resolve_schedule_spec
from hyper_multicore.modules.mega_kda.module import _normalize_cu_seqlens


with Path(__file__).with_name("validation.csv").open(encoding="utf-8", newline="") as stream:
    CASES = list(csv.DictReader(stream))


@pytest.mark.parametrize("case", CASES, ids=[row["case"] for row in CASES])
def test_input_contract(case: dict[str, str]) -> None:
    """Check a public input or constructor against the contract table."""
    def _validate() -> object:
        """Apply the constructor or validator selected by this row."""
        field, value = case["field"], case["value"]
        if field == "cu_seqlens":
            return _normalize_cu_seqlens(tuple(map(int, value.split())), None, 128)
        if field == "seq_local":
            return resolve_schedule_spec(int(value), 16, 128)
        if field == "cp_mode":
            return MegaKda(num_heads=10, cp_size=4, cp_mode=value, device="cpu")
        number = float(value) if field in ("gate_lower_bound", "rms_norm_eps") else int(value)
        return MegaKda(device="cpu", **{field: number})

    if case["error"]:
        with pytest.raises(ValueError, match=case["error"]):
            _validate()
    elif case["field"] == "cu_seqlens":
        assert _validate() == (0, 64, 128)
    else:
        assert isinstance(_validate(), MegaKda)


@pytest.mark.parametrize("offsets", [(0, 63.5, 128), (0, True, 128), torch.tensor([0., 64., 128.])])
def test_reject_non_integer_offsets(offsets: tuple | torch.Tensor) -> None:
    """A cast must never silently move a document boundary."""
    with pytest.raises(TypeError, match="cu_seqlens"):
        _normalize_cu_seqlens(offsets, None, 128)


def test_offsets_require_a_vector() -> None:
    """A batch of offsets cannot be flattened into one packed sequence."""
    with pytest.raises(ValueError, match="one-dimensional"):
        _normalize_cu_seqlens(None, torch.tensor([[0, 64], [64, 128]]), 128)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cpu_offsets_skip_empty_documents(dtype: torch.dtype) -> None:
    """Use the host mirror without reading the device tensor."""
    device_offsets = torch.empty(4, device="meta", dtype=dtype)
    mirror = torch.tensor([0, 17, 17, 128], dtype=dtype)
    assert _normalize_cu_seqlens(device_offsets, mirror, 128) == (0, 17, 128)
