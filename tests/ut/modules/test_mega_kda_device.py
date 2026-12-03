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
"""MegaKDA must plan for the queried NPU core count and propagate query errors."""

from unittest.mock import Mock

import pytest
import torch

from hyper_multicore.modules.mega_kda.module import _detect_num_cube_cores
from hyper_multicore.modules.mega_kda.resources import MegaKdaResourcePool
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_mega_kda_uses_actual_cube_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify explicit NPU device index is forwarded to get_device_limit."""
    query = Mock(return_value={"cube_core_num": 24, "vector_core_num": 48})
    monkeypatch.setattr(torch.npu, "get_device_limit", query)
    assert _detect_num_cube_cores(torch.device("npu", 3)) == 24
    query.assert_called_once_with(3)


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_mega_kda_uses_current_device_when_index_is_unspecified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unspecified NPU index falls back to torch.npu.current_device."""
    monkeypatch.setattr(torch.npu, "current_device", Mock(return_value=5))
    query = Mock(return_value={"cube_core_num": 16, "vector_core_num": 32})
    monkeypatch.setattr(torch.npu, "get_device_limit", query)
    assert _detect_num_cube_cores(torch.device("npu")) == 16
    query.assert_called_once_with(5)


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_mega_kda_does_not_hide_failed_core_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify core query failures propagate unchanged."""
    error = RuntimeError("core query failed")
    monkeypatch.setattr(torch.npu, "get_device_limit", Mock(side_effect=error))
    with pytest.raises(RuntimeError, match="core query failed") as caught:
        _detect_num_cube_cores(torch.device("npu", 0))
    assert caught.value is error


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_mega_kda_rejects_invalid_core_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero or non-positive cube_core_num is rejected."""
    monkeypatch.setattr(torch.npu, "get_device_limit", Mock(return_value={"cube_core_num": 0, "vector_core_num": 48}))
    with pytest.raises(RuntimeError, match="invalid cube_core_num"):
        _detect_num_cube_cores(torch.device("npu", 0))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_resource_pool_share_pool_false_isolates_handles() -> None:
    """Feature: Optional isolated resource pool for multi-stream concurrency.
    Description: Allocate MegaKdaResourcePool handles with share_pool=True and share_pool=False.
    Expectation: share_pool=True shares one backing pool while share_pool=False creates distinct isolated pools.
    """
    shared_a = MegaKdaResourcePool(torch.device("cpu"), cp_group=None, cp_size=1, share_pool=True)
    shared_b = MegaKdaResourcePool(torch.device("cpu"), cp_group=None, cp_size=1, share_pool=True)
    private_c = MegaKdaResourcePool(torch.device("cpu"), cp_group=None, cp_size=1, share_pool=False)
    private_d = MegaKdaResourcePool(torch.device("cpu"), cp_group=None, cp_size=1, share_pool=False)
    try:
        assert shared_a._shared is shared_b._shared  # pylint: disable=protected-access
        assert private_c._shared is not shared_a._shared  # pylint: disable=protected-access
        assert private_c._shared is not private_d._shared  # pylint: disable=protected-access
        assert shared_a._shared.refcount == 2  # pylint: disable=protected-access
        assert private_c._shared.refcount == 1  # pylint: disable=protected-access
        private_c.release()
        assert shared_a._shared.refcount == 2  # pylint: disable=protected-access
    finally:
        shared_a.release()
        shared_b.release()
        private_c.release()
        private_d.release()
