# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise validation and valid boundary cases on CPU."""
import csv
from pathlib import Path

import pytest

from hyper_multicore.modules.mega_kda import MegaKda, resolve_schedule_spec
from hyper_multicore.modules.mega_kda.module import _normalize_cu_seqlens


with Path(__file__).with_name("validation.csv").open(encoding="utf-8", newline="") as stream:
    CASES = list(csv.DictReader(stream))


@pytest.mark.parametrize("case", CASES, ids=[row["case"] for row in CASES])
def test_input_contract(case):
    def validate():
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
            validate()
    elif case["field"] == "cu_seqlens":
        assert validate() == (0, 64, 128)
    else:
        assert isinstance(validate(), MegaKda)
