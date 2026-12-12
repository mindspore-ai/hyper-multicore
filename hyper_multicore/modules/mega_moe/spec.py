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
from typing import Any

import torch
import torch.distributed as dist

from hyper_multicore._core_spec import get_device_core_spec
from hyper_multicore._loader import query_npu_arch
from .numerics import SiTUGLUParameters, SwiGLUParameters


_COMMUNICATION_SPLIT = 128
_ROCE_COMMUNICATION_SPLIT = 4096
_DEFAULT_CAPACITY_FACTOR = 1.25


def _resolve_communication_splits(
    specification: Mapping[str, Any], transport_engine: str | None,
) -> tuple[int, int]:
    """Resolve omitted splits for the selected transport, preserving explicit values."""
    default = _ROCE_COMMUNICATION_SPLIT if transport_engine == "roce" else _COMMUNICATION_SPLIT
    dispatch = specification.get("dispatch_split")
    combine = specification.get("combine_split")
    return default if dispatch is None else dispatch, default if combine is None else combine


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
    compact_pull: bool = False
    mte_peers: tuple[int, ...] = ()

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


def _grow_receive_capacity(spec: MegaMoeSpec, current: int, required: int) -> int:
    """Return geometric capacity without exceeding the lossless bound."""
    upper = _align_capacity(spec.ep_size * spec.routed_slots)
    if required > upper:
        raise ValueError("MegaMoe route exceeds the lossless token bound")
    requested = max(required, math.ceil(min(upper, current * spec.capacity_growth_factor)))
    return min(upper, _align_capacity(requested))


def _grow_automatic_receive_capacity(spec: MegaMoeSpec, current: int, required: int, tokens: int) -> int:
    """Absorb small route fluctuations after large source jumps in registered receive buffers."""
    factor = spec.capacity_growth_factor or _DEFAULT_CAPACITY_FACTOR
    geometric = math.ceil(min(2**31 - 1, current * factor))
    if spec.transport_engine == "roce" and tokens > spec.local_num_tokens and required > geometric:
        # A large first batch can exhaust all geometric slack. Bound the extra space in both buffers.
        upper = min(tokens * spec.top_k * spec.ep_size, 2**31 - _COMMUNICATION_SPLIT)
        geometric = math.ceil(min(upper, required * factor, required + 2 * _COMMUNICATION_SPLIT))
    return _align_capacity(max(required, geometric))


def _grow_source_capacity(current: int, required: int, factor: float, hidden_size: int, top_k: int) -> int:
    """Size the source token reservation within the descriptor's INT32 range."""
    limit = ((2**31 - 1) // max(hidden_size, top_k) // _COMMUNICATION_SPLIT) * _COMMUNICATION_SPLIT
    return _align_capacity(max(required, math.ceil(min(limit, current * factor))))


def _resolve_capacity_factors(
    dispatch_mode: str,
    initial_capacity_factor: float | None,
    capacity_growth_factor: float | None,
) -> tuple[float, float]:
    """Resolve factors for the initial directional buffer and dynamic growth."""
    if dispatch_mode not in ("push", "pull"):
        raise ValueError("dispatch_mode must be push or pull")
    initial_default = 1.0 if dispatch_mode == "pull" else _DEFAULT_CAPACITY_FACTOR
    factors = {
        "initial_capacity_factor": (
            initial_default if initial_capacity_factor is None else initial_capacity_factor),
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


def _validate_device_options(
    specification: Mapping[str, Any], architecture: int,
) -> tuple[SwiGLUParameters | SiTUGLUParameters, str | None]:
    """Bind activation parameters and transport supported on the input device."""
    activation = specification["activation_parameters"]
    if isinstance(activation, SiTUGLUParameters):
        if architecture not in (2201, 3510):
            raise ValueError("SiTUGLU requires arch22 or arch35")
        activation.validate_bf16()
        if specification["intermediate_size"] % 16:
            raise ValueError("SiTUGLU intermediate_size must be a multiple of 16")
    transport_engine = specification.get("transport_engine", "mte")
    if transport_engine == "udma" and architecture != 3510:
        raise ValueError("UDMA expert transport requires arch35")
    if transport_engine == "roce" and (
        architecture != 2201 or specification.get("precision", "bf16") != "bf16" or specification.get("hot_replica")
    ):
        raise ValueError("MTE/RoCE expert transport requires arch22 BF16 with expert placement disabled")
    return activation, transport_engine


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
    activation, transport_engine = _validate_device_options(specification, architecture)

    local_num_tokens = specification["local_num_tokens"]
    top_k = specification["top_k"]
    dispatch_split, combine_split = _resolve_communication_splits(specification, transport_engine)
    initial_capacity_factor = specification["initial_capacity_factor"]
    dispatch_mode = specification.get("dispatch_mode", "push")
    receive_capacity = _resolve_receive_capacity(
        initial_capacity_factor if dispatch_mode == "push" else None,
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
        activation_parameters=activation,
        partial_weight_grad_dtype=specification.get("partial_weight_grad_dtype"),
        dispatch_mode=dispatch_mode,
        expert_weight_layout=specification.get("expert_weight_layout", "EIO"),
        capacity_growth_factor=specification.get("capacity_growth_factor", _DEFAULT_CAPACITY_FACTOR),
        dispatch_split=dispatch_split,
        combine_split=combine_split,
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
        compact_pull=specification.get("compact_pull", False),
    )
