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
"""Lightweight tuning options for the public MegaMoe expert module."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from hyper_multicore.modules.mega_moe.hot_replica.planner.api import BasePlanner
from hyper_multicore.modules.mega_moe.hot_replica.planner.moonep import MoonEPPlanner


@dataclass(frozen=True)
class MegaMoePriorityOptions:
    """Experimental priority settings for shared and routed expert tasks.

    Args:
        shared: Optional mapping from ``"forward"`` or ``"backward"`` to
            the last shared expert stage eligible for early scheduling. The prefix
            includes that stage. None inherits the preset. An empty mapping keeps both
            directions at the tail. Omitted directions and stages after the endpoint
            use tail scheduling. A nonempty mapping requires an MXFP8 shared expert.
            Workers check the shared candidate head when neither window offers
            a ready task. All supported main window sizes allow
            early scheduling. A narrow window can leave ready routed tasks outside
            the scan. A shared task runs to completion once selected, which can delay
            the routed work that feeds Combine.
            For whole-expert policies, a head-only window can delay routed work that
            feeds Combine. With a FIFO or head-only window, tail Vector tasks follow local routed work
            and wait for their data. The first tail Cube stage also waits for routed
            math on the rank. Window ``8`` attaches that routed dependency to the first
            tail stage. Token Wave tail tasks use local worker progress and shared-stage readiness.
        routed: Allow the MXFP8 backward routing optimization.
            Defaults to ``True`` and takes effect with Pull or indexed MXFP8 Push and
            ``permute=True`` input replay. Token Wave uses its device ready
            windows. Whole-expert replay uses the default window of eight
            unless early column quantization is enabled.
            This covers input replay alone or combined with activation replay.
            Set ``False`` to disable it on eligible workloads. Activation replay
            alone can be slower and uses the ordinary schedule. Ready routed
            weight gradients and restored-input quantization can fill gaps in
            the main windows. With shared priority enabled, an eligible shared
            Cube task that feeds an eligible shared AIV0 task can run before
            routed weight gradients.
    """

    shared: Mapping[Literal["forward", "backward"], str] | None = None
    routed: bool | None = None


_ExpertOrder = Literal["two_expert_pipeline", "builder_order"]


@dataclass(frozen=True)
class CubeScheduleOptions:
    """Override one phase's Cube order. ``None`` inherits the preset."""

    order: _ExpertOrder | None = None


@dataclass(frozen=True)
class VectorScheduleOptions:
    """Set Vector order and select compute work eligible for idle communication AIVs.

    None inherits the preset. The aiv_bound preset selects swiglu_grad_quant
    for whole-expert indexed MXFP8 backward. Set "default" to disable sharing.
    The swiglu_grad_quant option shares
    up to half the partitions of the last half of the local experts, rounded
    down, with the same core's communication AIV during whole-expert MXFP8
    backward. Both Dispatch stages run first. Ready gradients precede deferred X
    quantization. Ineligible queue layouts retain their original placement.
    """

    order: _ExpertOrder | None = None
    comm_aiv_work_sharing: Literal["default", "swiglu_grad_quant"] | None = None


@dataclass(frozen=True)
class PhaseScheduleOptions:
    """Configure the Cube and Vector queues of one execution phase."""

    cube: CubeScheduleOptions = field(default_factory=CubeScheduleOptions)
    vector: VectorScheduleOptions = field(default_factory=VectorScheduleOptions)


@dataclass(frozen=True)
class MegaMoeSchedulerOptions:
    """Experimental lowering, ordering and bounded local ready selection.

    Args:
        policy: On NPU_ARCH=3510, ``None`` uses ``"two_expert_pipeline"`` to interleave
            neighboring experts. ``"builder_order"`` keeps the builder's math order.
            ``"token_wave"`` selects row-tiled MXFP8 execution for Pull or indexed MXFP8 Push.
            On NPU_ARCH=2201, use ``None`` to let lowering choose the schedule.
        queue_ready_lookahead: Ready window per eligible worker, from 1 (head only)
            through 256. Defaults to 8. On NPU_ARCH=2201, compact scans Vector only
            and dense retains FIFO. Token Wave uses its own on-device windows.
        batch_experts: On NPU_ARCH=2201 BF16, ``True`` batches GMMs by stage and disables
            per-expert pipeline ordering. ``None`` is equivalent to ``False``.
        nominal_schedule: On NPU_ARCH=2201 BF16 compact, ``True`` limits the lane count
            using nominal rows per group. ``None`` is equivalent to ``False``.
        lowering: ``"auto"`` selects compact for eligible NPU_ARCH=2201 BF16 plans;
            ``"dense"`` uses fixed partitions and ``"compact"`` requires eligibility.
            On NPU_ARCH=3510, both precisions use dense lowering.
        priority: Shared and routed expert scheduling options.
        early_replay_quant_experts: Number of local routed experts whose restored X columns
            are quantized immediately after their SwiGLU gradient tasks in each
            math worker's primary queue. The aiv_bound preset selects two for routed
            input replay with window eight, otherwise zero. Zero defers all columns. Counts above the
            local expert count select all of them. Positive counts require whole-expert
            MXFP8 input replay and routed priority. Base windows from 1 to 256
            are supported. Math workers may look ahead up to 256 primary tasks.
        forward: Optional forward overrides for whole-expert NPU_ARCH=3510.
        backward: Optional backward overrides for whole-expert NPU_ARCH=3510.
            Vector ``swiglu_grad_quant`` currently supports MXFP8 backward.
    """
    policy: str | None = None
    queue_ready_lookahead: int | None = None
    batch_experts: bool | None = None
    nominal_schedule: bool | None = None
    lowering: Literal["auto", "dense", "compact"] = "auto"
    priority: MegaMoePriorityOptions = field(default_factory=MegaMoePriorityOptions)
    early_replay_quant_experts: int | None = None
    forward: PhaseScheduleOptions | None = None
    backward: PhaseScheduleOptions | None = None


@dataclass(frozen=True)
class MegaMoeTuningOptions:
    """Select experimental execution policies without changing model semantics.

    Pass this immutable value to ``MegaMoeExperts(tuning_options=...)``.
    The executor validates and normalizes its fields during construction; all
    corresponding EP ranks must use the same effective configuration. Omitted
    tuning fields inherit the preset, then the base values described below. Fields,
    accepted values and default policies may change between releases.

    Args:
        dispatch_mode: ``"push"`` uses PUT dispatch; ``"pull"`` uses GET dispatch.
            Omitted selects Pull, or Push with aiv_bound or expert placement.
            An explicit Pull remains valid with supported expert placement. Both modes use PUT for Combine.
            Without replicas, MXFP8 experts with UDMA and FC2 pre-weighting use indexed
            Dispatch and fused token restoration in either direction, including BF16 payloads.
        initial_token_capacity: Optional initial Push source rows, rounded up to 128.
        initial_receive_capacity: Optional minimum initial Push receive rows. Both
            reservations may grow and do not change route admission or execution counts.
        initial_capacity_factor: Initial reservation multiplier for Push receive
            rows or Pull source tokens. ``None`` selects 1.25 for Push and 1.0 for Pull.
        capacity_growth_factor: Growth multiplier for source tokens and the Push
            receive reservation. ``None`` selects 1.25; 1.0 grows to the aligned demand. Explicit
            factors must be finite numbers at least 1, excluding bool.
        dispatch_split: Dispatch tile rows in forward and backward; a positive
            integer multiple of 128, excluding bool. Defaults to 4096.
        combine_split: Combine tile rows, with the same constraints and default as dispatch.
        scheduler: Optional per-instance math scheduling and lowering options.
        compute_split: Token rows per compute tile. ``"token_wave"`` accepts 256
            or 512 and selects 256 when omitted. Other policies require None.
        shared_compute_split: Rows per local Dense shared expert tile. None
            retains whole-matrix shared tasks. An explicit positive multiple of 64
            requires token_wave and a fused shared expert. Full shared priority
            selects tiles for each direction when its Dense tilings are supported.
        forward_dispatch_dtype: None selects BF16, or MXFP8 with aiv_bound. "mxfp8"
            requires ``ascend950`` UDMA, indexed token permutation and FC2 pre-weighting.
            Without input replay, whole-expert training saves columns requantized from received rows.
        backward_dispatch_dtype: Experimental routed dY transport format. Defaults to "bf16".
            "mxfp8" requires indexed UDMA Dispatch and FC2 pre-weighting. It uses the received row
            values for dA and requantizes them along the column axis for dW2, changing dW2 numerics.
        route_mode: Exact routing uses the actual receive counts. Experimental
            bounded_device routing uses a receive bound and validates counts on Device.
        input_replay_dtype: Routed X transport during input recomputation, independent of dY.
            "mxfp8" requires MXFP8 forward Dispatch and permute=True. Requantizing received rows for dW1
            changes routed dW1 numerics. Defaults to "bf16".
        device_route_token_bound: Common maximum input rows per EP rank for bounded_device
            routing. Required for MXFP8 HotReplica Push and Pull. Optional for indexed
            MXFP8 Push if all EP ranks have equal input lengths on each call.
        device_route_receive_factor: Finite destination multiplier of at least 1.0.
            Ordinary bounded indexed MXFP8 Dispatch defaults to 1.25, caps capacity at the
            distinct Top-K limit and rounds up to 128 rows. HotReplicaPlanner accepts
            multiples of 0.01 in exact and bounded_device modes, relative to mean
            routed rows. MXFP8 defaults to 1.25 when no slot count is given. BF16
            defaults to automatic placement. For MoonEPPlanner this option overrides
            only the automatic bounded_device reservation. Omit it in exact mode.
        expert_placement: None keeps experts on their home ranks. Ascend910_93 BF16 uses
            a host planner. Ascend950 MXFP8 Push and Pull require HotReplicaPlanner or MoonEPPlanner
            and FP32 weight gradients. Exact routing reads back placed sizes for dynamic
            allocation. Only bounded_device requires a source token ceiling.
            For MXFP8 HotReplicaPlanner set device_route_receive_factor to infer the guest slots
            per rank, or replica_slots_per_rank to infer the multiplier.
            Setting both fixes both budgets. With UDMA and FC2 pre-weighting, both
            planners inherit indexed MXFP8 Push from aiv_bound for bounded whole-expert
            execution. MoonEPPlanner preserves ordered Top8 reduction. Explicitly set
            forward_dispatch_dtype="bf16" for comparisons with BF16 communication.
            Explicit Pull or BF16 forward payloads keep the replica queues.
        replica_bank: "shared" leases one compatible bank across serial layers.
            "dedicated" reserves a separate bank for this executor's resource group.
        fuse_route_metadata: Build indexed Dispatch records and exchange counts over UDMA
            inside the forward kernel. Requires bounded_device and whole-expert indexed
            MXFP8 Dispatch. EP1 uses local counts. Enabled by aiv_bound on this path only.
            Set False to use the standalone metadata kernel.
            Optional tokens_per_expert must match the final Top-K IDs on each rank.
            A device-side rejection is terminal and requires a process restart.
    """

    dispatch_mode: Literal["push", "pull"] | None = None
    initial_capacity_factor: float | None = None
    capacity_growth_factor: float | None = None
    dispatch_split: int | None = None
    combine_split: int | None = None
    scheduler: MegaMoeSchedulerOptions | None = None
    expert_placement: BasePlanner | MoonEPPlanner | None = None
    replica_bank: Literal["shared", "dedicated"] = "shared"
    compute_split: int | None = None
    forward_dispatch_dtype: Literal["bf16", "mxfp8"] | None = None
    backward_dispatch_dtype: Literal["bf16", "mxfp8"] | None = None
    shared_compute_split: int | None = None
    route_mode: Literal["exact", "bounded_device"] = "exact"
    device_route_token_bound: int | None = None
    input_replay_dtype: Literal["bf16", "mxfp8"] | None = None
    fuse_route_metadata: bool | None = None
    device_route_receive_factor: float | None = None
    initial_token_capacity: int | None = None
    initial_receive_capacity: int | None = None
