# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Gate-only projection for one MegaKda pack."""

import torch
from torch.nn.functional import linear


def check_gate_inputs(q, k, v, hidden, wfa, wfb, wbeta, wg, heads, head_dim):
    """Reject unsupported geometry before starting any CP exchange."""
    if heads not in (32, 96) or head_dim != 128:
        raise ValueError("Unsupported gate projection shape")
    if hidden.dim() not in (2, 3) or (hidden.dim() == 3 and hidden.shape[0] != 1):
        raise ValueError("Expected one local pack [S,C] or [1,S,C]")
    if hidden.shape[-2] < 1 or hidden.shape[-1] != 4096:
        raise ValueError("Expected positive local length and hidden size 4096")
    width = heads * head_dim
    row_shape = (*hidden.shape[:-1], width)
    shapes = (row_shape, row_shape, row_shape, hidden.shape, (128, 4096),
              (width, 128), (heads, 4096), (width, 4096))
    for t, shape in zip((q, k, v, hidden, wfa, wfb, wbeta, wg), shapes):
        if t.shape != shape or t.device != hidden.device or t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError(f"Expected contiguous BF16 gate path operand {tuple(shape)} on {hidden.device}")


def gate_backward(operands, grads):
    """Differentiate only the gates after restoring the unpadded rows to their owner."""
    x, wfa, wfb, wbeta, wg = operands
    df, db, dg = grads
    dfa = df @ wfb if x.requires_grad or wfa.requires_grad else None
    # Use the same accumulation order as the external Linear operations.
    dx = (dg @ wg + db @ wbeta) + dfa @ wfa if x.requires_grad else None
    return (
        dx,
        dfa.t() @ x if wfa.requires_grad else None,
        df.t() @ linear(x, wfa) if wfb.requires_grad else None,
        db.t() @ x if wbeta.requires_grad else None,
        dg.t() @ x if wg.requires_grad else None,
    )
