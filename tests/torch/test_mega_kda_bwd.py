# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Reserve an NPU for the fused KDA gate-gradient boundary regression."""
from pathlib import Path

from tests.common.multicore._case_launcher import run_multicore_case


def test_mega_kda_gate_gradient_boundaries():
    worker = Path(__file__).with_name("_test_mega_kda_bwd.py")
    run_multicore_case(str(worker), "test_gate_gradient_boundaries", num_proc=1, timeout=180)
