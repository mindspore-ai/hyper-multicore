# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Full-grid HP Cube MatMulV3 tiler for aligned BF16 ND GEMM (NT, NN, TN)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
import struct

from hyper_multicore.scheduler.config import TaskAiCoreType, TaskType
from hyper_multicore.tasks.aimix import AIMixTaskSpec
from hyper_multicore.tasks._cann_tiling import compile_platform

_LAYOUT = struct.Struct("<70I")
_K_SHIFT = 1 << 16


@lru_cache(maxsize=256)
def _cached_matmul_v3_tiling(
    m: int, n: int, k: int, cubes: int, trans_a: bool, trans_b: bool, dev_str: str
) -> bytes | None:
    """Compile and validate arch22 BF16 MatMulV3 base tiling; return None if unsupported (e.g. Split-K)."""
    import torch
    from tbe.common.utils.op_tiling import do_op_tiling

    if m <= 0 or n <= 0 or k <= 0 or (n % 16) != 0 or (k % 16) != 0 or (m % 16) != 0:
        return None
    device = torch.device(dev_str)
    if device.type != "npu":
        return None
    chip = torch.npu.get_device_name(device)
    if not chip.startswith(("Ascend910_93", "Ascend910B")):
        return None

    def nd(shape):
        return {"shape": shape, "ori_shape": shape, "format": "ND", "ori_format": "ND", "dtype": "bfloat16"}

    shape_a = (k, m) if trans_a else (m, k)
    shape_b = (n, k) if trans_b else (k, n)
    attrs = [
        {"name": "transpose_x1", "dtype": "bool", "value": bool(trans_a)},
        {"name": "transpose_x2", "dtype": "bool", "value": bool(trans_b)},
        {"name": "offset_x", "dtype": "int", "value": 0},
        {"name": "opImplMode", "dtype": "int", "value": 1},
    ]
    prev_k_shift = os.environ.get("CLOSE_MATMUL_K_SHIFT")
    os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"
    try:
        with compile_platform(device, cubes):
            result = do_op_tiling(
                "MatMulV3", {}, [nd(shape_a), nd(shape_b), None, None], [nd((m, n))], attrs=attrs
            )
    except Exception:
        return None
    finally:
        if prev_k_shift is None:
            os.environ.pop("CLOSE_MATMUL_K_SHIFT", None)
        else:
            os.environ["CLOSE_MATMUL_K_SHIFT"] = prev_k_shift

    if result.get("tiling_key") not in (0, _K_SHIFT) or result.get("block_dim") != cubes:
        return None
    data = bytes(result["tiling_data"])
    if len(data) != _LAYOUT.size:
        return None
    words = _LAYOUT.unpack(data)
    if words[:5] != (cubes, m, n, k, k) or words[7] != k:
        return None
    if words[15] or words[56:63] != (int(trans_a), int(trans_b), 0, 0, 0, 0, 0):
        return None
    if not all(words[5:15] + words[50:54]):
        return None
    return data


@dataclass(frozen=True)
class MatmulTask:
    m: int
    n: int
    k: int
    cubes: int
    trans_a: bool = False
    trans_b: bool = True

    def phase(self):
        return AIMixTaskSpec(TaskType.TASK_MATMUL, self.cubes, TaskAiCoreType.TASK_AICORE_CUBE)

    def try_tiling(self, device) -> bytes | None:
        return _cached_matmul_v3_tiling(
            self.m, self.n, self.k, self.cubes, self.trans_a, self.trans_b, str(device)
        )
