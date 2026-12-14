# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Fixtures for isolating optional MegaMoE tiling providers."""

import pytest

from hyper_multicore.tasks import _cann_typed_tiling


@pytest.fixture
def compile_tiling_only(monkeypatch):
    """Select compile tiling for tests that mock the legacy provider."""
    monkeypatch.setattr(_cann_typed_tiling, "tile", lambda *args: None)
