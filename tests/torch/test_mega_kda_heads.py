# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Run the independent KDA gradient oracle across head-count boundaries."""
from pathlib import Path
import pytest
from tests.common.multicore._case_launcher import run_multicore_case

@pytest.mark.parametrize("heads", [8, 16, 32, 64, 96])
def test_mega_kda_head_counts(monkeypatch, heads):
    monkeypatch.setenv("MEGAKDA_TEST_HEADS", str(heads))
    worker = Path(__file__).with_name("_test_mega_kda_heads.py")
    run_multicore_case(str(worker), "test_head_counts", num_proc=1, timeout=240)
