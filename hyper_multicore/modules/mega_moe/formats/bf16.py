# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Dense operand views with no quantization or scale allocation."""
import torch


def axes(data):
    """Both GEMM axes read a single dense operand. Scale ports are unused."""
    unused = data.new_empty(0, dtype=torch.uint8)
    return data, unused, data, unused
