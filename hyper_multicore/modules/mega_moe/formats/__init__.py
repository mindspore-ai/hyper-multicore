# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Numerical storage contracts, independent of the device and task queues."""
from dataclasses import dataclass


@dataclass(frozen=True)
class FormatProfile:
    """Logical weights are normalized before binding any physical axes."""

    name: str
    uses_scales: bool
    weight_layout: str
    reuse_dy_after_conversion: bool

    @property
    def replay_port(self) -> int:
        """A live dense dY must survive until the last TN consumer."""
        return 0 if self.reuse_dy_after_conversion else 17


BF16 = FormatProfile("bf16", False, "EIO", False)
MXFP8 = FormatProfile("mxfp8", True, "EIO", True)
BLOCK_FP8 = FormatProfile("block_fp8", True, "EIO", True)
_PROFILES = {profile.name: profile for profile in (BF16, MXFP8, BLOCK_FP8)}


def format_profile(precision: str) -> FormatProfile:
    """Resolve an explicit public precision without probing the runtime."""
    try:
        return _PROFILES[precision]
    except (KeyError, TypeError) as exc:
        raise ValueError("MegaMoE precision must be bf16, mxfp8 or block_fp8") from exc


def scaled(payload: str) -> bool:
    """Check the wire representation independently of the matrix format."""
    return format_profile(payload).uses_scales


def operands(spec) -> FormatProfile:
    """Old packed descriptor clients do not carry an explicit precision."""
    return format_profile(getattr(spec, "precision", MXFP8.name))
