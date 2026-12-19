# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bind the same source and probability workspace ports in BF16 forward and replay."""

from typing import Any

import torch

from ...workspace import MegaMoeWorkspace


def _workspace_tensor(tensor: Any | None, name: str) -> Any:
    """Return an initialized workspace tensor or raise an invariant error."""
    if tensor is None:
        raise RuntimeError(f"MegaMoe workspace {name} is not initialized.")
    return tensor


def _kernel_workspace(workspace: MegaMoeWorkspace, spec: Any) -> torch.Tensor:
    """Use the reserved native scratch port for declared probability planes."""
    if spec.apply_probs_before_fc2:
        return workspace.probabilities(spec).raw
    return _workspace_tensor(workspace.gmm_workspace, "gmm_workspace")


def _native_source(tensor: torch.Tensor) -> torch.Tensor:
    """Keep a non-null ABI pointer and preserve empty symmetric source storage."""
    if tensor.shape[0] == 0:
        row_elements = tensor.shape[1]
        required_bytes = (tensor.storage_offset() + row_elements) * tensor.element_size()
        if tensor.untyped_storage().nbytes() >= required_bytes:
            # Pull derives remote addresses from this local symmetric base even on empty ranks.
            return tensor.as_strided((1, row_elements), (row_elements, 1))
        return tensor.new_empty((1, tensor.shape[1]))
    return tensor.contiguous()
