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
"""Stable model numerical options owned by the MegaMoE component."""

import math
import struct
from dataclasses import dataclass
from typing import Literal


def _is_finite_number(value: object) -> bool:
    """Accept integers and finite floats, excluding booleans."""
    return ((isinstance(value, int) and not isinstance(value, bool))
            or (isinstance(value, float) and math.isfinite(value)))


def _check_positive_float32(name: str, value: float) -> None:
    """Check that a positive parameter stays finite and positive in float32."""
    if _is_finite_number(value) and value > 0:
        try:
            encoded = struct.unpack("<f", struct.pack("<f", value))[0]
        except (OverflowError, struct.error):
            pass
        else:
            if math.isfinite(encoded) and encoded > 0:
                return
    raise ValueError(f"{name} must be a finite positive float32-representable number, got {value!r}")


@dataclass(frozen=True, kw_only=True)  # pylint: disable=unexpected-keyword-arg
class SwiGLUParameters:
    """SwiGLU clipping; None disables clipping on both gate and up branches.

    The gate is clipped above clamp_limit, before or after SiLU. The up
    branch is clipped to [-clamp_limit, clamp_limit].
    """

    clamp_limit: float | None = None
    clamp_after_silu: bool = False

    def __post_init__(self) -> None:
        if self.clamp_limit is not None:
            _check_positive_float32("clamp_limit", self.clamp_limit)
        if not isinstance(self.clamp_after_silu, bool):
            raise TypeError("clamp_after_silu must be a boolean")


def validate_mxfp8_activation(activation: SwiGLUParameters) -> None:
    """Reject activations outside the CANN GroupQuant contract."""
    if not isinstance(activation, SwiGLUParameters):
        raise ValueError("MXFP8 requires SwiGLU")
    if activation.clamp_limit is not None and activation.clamp_after_silu:
        raise ValueError("MXFP8 SwiGLU supports clamp only before SiLU")


@dataclass(frozen=True, kw_only=True)  # pylint: disable=unexpected-keyword-arg
class SiTUGLUParameters:
    """SiTUGLU parameters; nonpositive linear_beta disables up-branch tanh.

    With piecewise=True, clamp each input x to c in [-b, b] and apply
    c + b * tanh((x - c) / b) before FP32 SiLU and multiplication.
    Requires the matching A3 BF16 backend. A nonpositive linear_beta leaves the up branch unchanged.
    """

    beta: float
    linear_beta: float = 0.0
    piecewise: bool = False

    def __post_init__(self) -> None:
        _check_positive_float32("beta", self.beta)
        if not isinstance(self.piecewise, bool):
            raise TypeError("piecewise must be a boolean")
        if not _is_finite_number(self.linear_beta):
            raise ValueError("linear_beta must be a finite number")
        if self.linear_beta > 0:
            _check_positive_float32("linear_beta", self.linear_beta)

    def validate_bf16(self) -> None:
        """Check the FP32 reciprocal used by the BF16 device implementation."""
        min_normal = 2.0 ** -126
        for name, bound in (("beta", self.beta), ("linear_beta", self.linear_beta)):
            if bound > 0 and not min_normal <= bound <= 1.0 / min_normal:
                raise ValueError(f"SiTUGLU {name} and its reciprocal must be normal FP32 values")


def uses_packed_situ(activation: SwiGLUParameters | SiTUGLUParameters, width: int) -> bool:
    """Identify the complete-row specialization used by the original A3 kernel."""
    return (isinstance(activation, SiTUGLUParameters) and activation.piecewise and width == 1408
            and activation.beta == 4.0 and activation.linear_beta == 25.0)


@dataclass(frozen=True)
class MegaMoeNumericsOptions:
    """Probability placement, token reduction and partial weight-gradient precision.

    Numerical choices are fixed for the executor. Before-FC2 weighting rounds
    activations to BF16, multiplies FP32 probabilities, then rounds to BF16
    again. Activation-specific parameters belong to the activation object.
    For A3 BF16 HotReplica, None or "native" always uses BF16 split-expert
    partials; "float32" always uses FP32 partials. Both merge in FP32 and
    preserve the final parameter gradient dtype. With MegaMoeRoutingOptions,
    Ascend950 replicas default to FP32 partials for both compute precisions.
    MXFP8 replicas require FP32 parameter roots and return FP32 dW.

    For token_reduction, None inherits the executor preset. The aiv_bound preset selects "expert_order_fp32"
    for indexed MXFP8 with routing_options or whole-expert execution.
    MoonEPPlanner always keeps Top-K order. Other paths keep "default".
    "expert_order_fp32" reduces routed outputs and input gradients in stable
    expert ID order using segmented FP32 sums. For wide rows with fewer than
    four local routes per AIV on average, deterministic ScatterAdd may partition
    the sums differently. "default" keeps the native HMC order.
    """

    partial_weight_grad_dtype: Literal["native", "float32"] | None = None
    apply_probs_before_fc2: bool = False
    token_reduction: Literal["default", "expert_order_fp32"] | None = None
