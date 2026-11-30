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
"""Validated shape, topology, and hardware specification for MegaMoe."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
import torch.distributed as dist

from hyper_multicore._core_spec import get_device_core_spec
from hyper_multicore._loader import query_npu_arch
from hyper_multicore.scheduler.config import ATOMIC_ADD_VALUE_LEN, EVENT_INVALID_ID, align_event_capacity
from .numerics import SiTUGLUParameters, SwiGLUParameters


_COMMUNICATION_SPLIT = 128
_DEFAULT_CAPACITY_FACTOR = 1.25


class SharedForwardStage(str, Enum):
    """Stage names used by the forward shared graph and scheduler options."""

    QUANT_X = 'quant_x'
    UP = 'up'
    SWIGLU_QUANT = 'swiglu_quant'
    DOWN = 'down'


class SharedBackwardStage(str, Enum):
    """Stage names used by the backward shared graph and scheduler options."""

    QUANT_DY = 'quant_dy'
    DW2 = 'dw2'
    DA = 'da'
    SWIGLU_GRAD_QUANT = 'swiglu_grad_quant'
    DW1 = 'dw1'
    DX = 'dx'


# Routed completion, one event per logical stage and up to four Stream-K partial events.
_SHARED_EXPERT_EVENTS = 1 + len(SharedBackwardStage) + 4


def expert_event_layout(
    num_experts: int, ep_size: int, precision: str = 'bf16', shared_intermediate_size: int | None = None,
) -> tuple[int, int]:
    """Return the capacity and the shared event cursor for either direction."""
    if ep_size <= 0 or num_experts <= 0 or num_experts % ep_size:
        raise ValueError("num_experts must be positive and divisible by ep_size")
    compute_stages = 6 if precision == 'mxfp8' else 3
    # Route and compute events, followed by termination and separate ready/completion atomic writes.
    routed_slots = num_experts + compute_stages * (num_experts // ep_size) + 4 + 2 * ATOMIC_ADD_VALUE_LEN
    # Place the shared events at the end, allowing a full atomic write at the last event.
    shared_slots = _SHARED_EXPERT_EVENTS + ATOMIC_ADD_VALUE_LEN - 1 if shared_intermediate_size is not None else 0
    capacity = align_event_capacity(routed_slots + shared_slots)
    return capacity, capacity - shared_slots if shared_slots else EVENT_INVALID_ID


@dataclass(frozen=True)
class MegaMoeSpec:
    """Shape, capacity, topology, and Device core limits bound on first use."""

    local_num_tokens: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    initial_capacity_factor: float | None
    receive_capacity: int
    ep_size: int
    ep_group: Any | None
    rank_id: int
    num_cube_cores: int
    dispatch_mode: str = "push"
    capacity_growth_factor: float | None = _DEFAULT_CAPACITY_FACTOR
    dispatch_split: int = _COMMUNICATION_SPLIT
    combine_split: int = _COMMUNICATION_SPLIT
    swiglu_split: int = _COMMUNICATION_SPLIT
    partial_weight_grad_dtype: str | None = None
    activation_parameters: SwiGLUParameters | SiTUGLUParameters = field(default_factory=SwiGLUParameters)
    max_local_num_tokens: int | None = None
    schedule_tokens: int | None = None
    expert_weight_layout: str = "EIO"
    auto_tokens: bool = False
    batch_experts: bool = False
    nominal_schedule: bool = False
    apply_probs_before_fc2: bool = False
    architecture: int = 2201
    precision: str = "bf16"
    transport_engine: str | None = "mte"
    ready_depth: int | None = None
    schedule_policy: str = "auto"
    lowering: str = "auto"
    shared_intermediate_size: int | None = None
    shared_expert_add_order: str = "routed_first"
    shared_stage_endpoints: tuple[str | None, str | None] = (None, None)

    @property
    def dynamic_tokens(self) -> bool:
        """Report variable-length execution with automatic or bounded storage."""
        return self.auto_tokens or self.max_local_num_tokens is not None

    @property
    def plan_tokens(self) -> int:
        """Return schedule coverage independently of reserved source storage."""
        return self.local_num_tokens if self.schedule_tokens is None else self.schedule_tokens

    @property
    def local_experts(self) -> int:
        """Return experts owned by this expert-parallel rank."""
        return self.num_experts // self.ep_size

    @property
    def routed_slots(self) -> int:
        """Return routed rows produced by local Top-K expansion."""
        return self.local_num_tokens * self.top_k


def _align_capacity(capacity: int) -> int:
    """Align receive capacity to the baseline compute tile, independent of communication tiles."""
    return (
        (capacity + _COMMUNICATION_SPLIT - 1)
        // _COMMUNICATION_SPLIT
        * _COMMUNICATION_SPLIT
    )


def _resolve_receive_capacity(
    initial_capacity_factor: float | None,
    routed_slots: int,
    ep_size: int,
) -> int:
    """Resolve initial receive rows without exceeding the lossless route bound."""
    factor = 1.0 if initial_capacity_factor is None else initial_capacity_factor
    requested = math.ceil(min(factor, ep_size) * routed_slots)
    return _align_capacity(requested)


def _grow_receive_capacity(spec: MegaMoeSpec, current: int, required: int) -> tuple[int, int]:
    """Return geometric and minimum capacities without exceeding the lossless bound."""
    upper = _align_capacity(spec.ep_size * spec.routed_slots)
    if required > upper:
        raise ValueError("MegaMoe route exceeds the lossless token bound")
    requested = max(required, math.ceil(min(upper, current * spec.capacity_growth_factor)))
    return min(upper, _align_capacity(requested)), _align_capacity(required)


def _resolve_capacity_factors(
    dispatch_mode: str,
    initial_capacity_factor: float | None,
    capacity_growth_factor: float | None,
) -> tuple[float | None, float | None]:
    """Resolve push defaults and reject capacity knobs for pull before allocation."""
    if dispatch_mode not in ("push", "pull"):
        raise ValueError("dispatch_mode must be push or pull")
    if dispatch_mode == "pull":
        if initial_capacity_factor is not None or capacity_growth_factor is not None:
            raise ValueError("initial_capacity_factor and capacity_growth_factor are only supported for push")
        return None, None
    factors = {
        "initial_capacity_factor": (
            _DEFAULT_CAPACITY_FACTOR if initial_capacity_factor is None else initial_capacity_factor),
        "capacity_growth_factor": (
            _DEFAULT_CAPACITY_FACTOR if capacity_growth_factor is None else capacity_growth_factor),
    }
    for name, value in factors.items():
        valid_type = isinstance(value, (int, float)) and not isinstance(value, bool)
        try:
            valid = valid_type and math.isfinite(value) and value >= 1.0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{name} must be a finite number at least 1.0, got {value!r}")
    return float(factors["initial_capacity_factor"]), float(factors["capacity_growth_factor"])


def bind_mega_moe_spec(
    specification: Mapping[str, Any],
    tensor: torch.Tensor,
) -> MegaMoeSpec:
    """Bind hardware and process-group values to the first NPU input.

    Args:
        specification: Constructor-validated static resource specification.
        tensor: First input tensor used to resolve device-specific limits.

    Returns:
        Bound specification cached for subsequent forwards.

    Raises:
        ValueError: If the device or EP process group does not match the specification.
        TypeError: If the activation dtype is unsupported.
        RuntimeError: If the device does not report a valid Cube-core count.
    """
    device = torch.device(tensor.device)
    if device.type != "npu":
        raise ValueError(f"MegaMoeExperts requires an NPU input, got {device}.")
    if tensor.dtype != torch.bfloat16:
        raise TypeError(
            f"MegaMoeExperts supports BF16 activations, got {tensor.dtype}."
        )

    ep_group = specification["ep_group"]
    ep_size = specification["ep_size"]
    if dist.is_initialized():
        if ep_group is None and dist.get_world_size() > 1:
            raise ValueError("Pass ep_group explicitly for distributed MegaMoeExperts")
        group_size = dist.get_world_size(ep_group)
        rank_id = dist.get_rank(ep_group)
    else:
        if ep_group is not None:
            raise RuntimeError(
                "ep_group cannot be used before torch.distributed initialization."
            )
        group_size = 1
        rank_id = 0
    if group_size != ep_size:
        raise ValueError(
            f"ep_group world size ({group_size}) does not match ep_size ({ep_size})."
        )

    device_index = (
        device.index if device.index is not None else torch.npu.current_device()
    )
    core_spec = get_device_core_spec(device_index)
    architecture = query_npu_arch(device_index)
    transport_engine = specification.get("transport_engine", "mte")
    if transport_engine == "udma" and architecture != 3510:
        raise ValueError("UDMA expert transport requires arch35")

    local_num_tokens = specification["local_num_tokens"]
    top_k = specification["top_k"]
    initial_capacity_factor = specification["initial_capacity_factor"]
    receive_capacity = _resolve_receive_capacity(
        initial_capacity_factor,
        local_num_tokens * top_k,
        ep_size,
    )
    return MegaMoeSpec(
        local_num_tokens=local_num_tokens,
        hidden_size=specification["hidden_size"],
        intermediate_size=specification["intermediate_size"],
        num_experts=specification["num_experts"],
        top_k=top_k,
        initial_capacity_factor=initial_capacity_factor,
        receive_capacity=receive_capacity,
        ep_size=ep_size,
        ep_group=ep_group,
        rank_id=rank_id,
        num_cube_cores=core_spec.num_cube_cores,
        activation_parameters=specification["activation_parameters"],
        partial_weight_grad_dtype=specification.get("partial_weight_grad_dtype"),
        dispatch_mode=specification.get("dispatch_mode", "push"),
        expert_weight_layout=specification.get("expert_weight_layout", "EIO"),
        capacity_growth_factor=specification.get("capacity_growth_factor", _DEFAULT_CAPACITY_FACTOR),
        dispatch_split=specification.get("dispatch_split", _COMMUNICATION_SPLIT),
        combine_split=specification.get("combine_split", _COMMUNICATION_SPLIT),
        max_local_num_tokens=specification.get("max_local_num_tokens"),
        auto_tokens=specification.get("auto_tokens", False),
        batch_experts=specification.get("batch_experts", False),
        nominal_schedule=specification.get("nominal_schedule", False),
        apply_probs_before_fc2=specification.get("apply_probs_before_fc2", False),
        architecture=architecture,
        precision=specification.get("precision", "bf16"),
        transport_engine=transport_engine,
        ready_depth=specification.get("ready_depth"),
        schedule_policy=specification.get("schedule_policy", "auto"),
        lowering=specification.get("lowering", "auto"),
        shared_intermediate_size=specification.get("shared_intermediate_size"),
        shared_expert_add_order=specification.get("shared_expert_add_order", "routed_first"),
        shared_stage_endpoints=specification.get("shared_stage_endpoints", (None, None)),
    )
