# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Shared execution decisions. These functions never load a device or a kernel."""
from enum import Enum, auto

from .formats import format_profile


def uses_staged_graph(precision, indexed):
    """The seven-stage graph has separate input, activation and replay dependencies."""
    return indexed or format_profile(precision).uses_scales


class InputReplay(Enum):
    """The owner of the saved-input reconstruction for dW1."""

    SAVED = auto()
    STANDALONE = auto()
    EXPERT = auto()
    WAVE = auto()


def input_replay(spec):
    """Resolve once from row ownership and dependencies, independent of matrix format."""
    if not spec.recompute.permute:
        return InputReplay.SAVED
    if spec.compute_split is not None:
        fused = spec.fuse_token_permute or spec.prioritize_routed
        return InputReplay.WAVE if fused else InputReplay.STANDALONE
    if spec.fuse_token_permute or spec.dispatch_mode == "pull":
        return InputReplay.EXPERT
    return InputReplay.STANDALONE
