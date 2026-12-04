# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Launch MegaMuon kernel and owner-transport checks on reserved devices."""

from pathlib import Path

from tests.common.mark_utils import arg_mark
from tests.common.multicore._case_launcher import run_multicore_case
from tests.common.multicore._test_env import multicore_adapter_is_available, prepare_multicore_test_environment

_WORKER = str(Path(__file__).with_name("_test_distributed_mega_muon.py").resolve())


def _run_worker(case, num_proc):
    prepare_multicore_test_environment()
    if not multicore_adapter_is_available():
        raise RuntimeError("MegaMuon ST requires a payload built with bash build.sh")
    run_multicore_case(_WORKER, case, num_proc=num_proc, timeout=240)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_mega_muon_owner_exchange():
    """Verify asynchronous HCCL and SHMEM routing on two devices."""
    _run_worker("test_distributed_mega_muon_peer_puts", 2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard",
          essential_mark="unessential")
def test_mega_muon_a3_kernels(monkeypatch):
    """Verify both A3 rectangular NS tiles and fused vector writeback."""
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setenv("CLOSE_MATMUL_K_SHIFT", "1")
    _run_worker("test_mega_muon_a3_kernels", 1)
