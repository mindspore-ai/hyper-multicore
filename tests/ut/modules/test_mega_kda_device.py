"""MegaKDA must plan for the queried NPU core count and propagate query errors."""
from unittest.mock import Mock
import pytest
import torch
from hyper_multicore.modules.mega_kda.module import _detect_num_cube_cores

def test_mega_kda_uses_actual_cube_count(monkeypatch):
    query = Mock(return_value={"cube_core_num":24,"vector_core_num":48})
    monkeypatch.setattr(torch.npu,"get_device_limit",query)
    assert _detect_num_cube_cores(torch.device("npu",3)) == 24
    query.assert_called_once_with(3)

def test_mega_kda_uses_current_device_when_index_is_unspecified(monkeypatch):
    monkeypatch.setattr(torch.npu,"current_device",Mock(return_value=5))
    query = Mock(return_value={"cube_core_num":16,"vector_core_num":32})
    monkeypatch.setattr(torch.npu,"get_device_limit",query)
    assert _detect_num_cube_cores(torch.device("npu")) == 16
    query.assert_called_once_with(5)

def test_mega_kda_does_not_hide_failed_core_query(monkeypatch):
    error = RuntimeError("core query failed")
    monkeypatch.setattr(torch.npu,"get_device_limit",Mock(side_effect=error))
    with pytest.raises(RuntimeError,match="core query failed") as caught:
        _detect_num_cube_cores(torch.device("npu",0))
    assert caught.value is error

def test_mega_kda_rejects_invalid_core_count(monkeypatch):
    monkeypatch.setattr(torch.npu,"get_device_limit",Mock(return_value={"cube_core_num":0,"vector_core_num":48}))
    with pytest.raises(RuntimeError,match="invalid cube_core_num"):
        _detect_num_cube_cores(torch.device("npu",0))
