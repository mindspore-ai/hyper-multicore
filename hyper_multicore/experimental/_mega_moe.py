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
from dataclasses import dataclass
from typing import Literal

from hyper_multicore.modules.mega_moe.hot_replica.planner.api import BasePlanner


@dataclass(frozen=True)
class MegaMoeSchedulerOptions:
    """Experimental lowering, ordering and bounded local ready selection.

    Args:
        policy: On arch35, ``None`` uses ``"two_expert_pipeline"`` to interleave
            neighboring experts. ``"builder_order"`` keeps the builder's math order.
            ``"token_wave"`` selects row-tiled MXFP8 execution for Pull or indexed MXFP8 Push.
            On arch22, use ``None`` to let lowering choose the schedule.
        queue_ready_lookahead: Ready window per eligible worker, from 1 (head only)
            through 256. Defaults to 8. Arch22 compact scans Vector only; arch22
            dense retains FIFO. Token Wave uses its own on-device windows.
        batch_experts: On arch22 BF16, ``True`` batches GMMs by stage and disables
            per-expert pipeline ordering. ``None`` is equivalent to ``False``.
        nominal_schedule: On arch22 BF16 compact, ``True`` limits the lane count
            using nominal rows per group. ``None`` is equivalent to ``False``.
        lowering: ``"auto"`` selects compact for eligible arch22 BF16 plans;
            ``"dense"`` uses fixed partitions and ``"compact"`` requires eligibility.
            On arch35, both precisions use dense lowering.
        prioritize_shared: Optional mapping from ``"forward"`` or ``"backward"`` to
            the last shared expert stage eligible for early scheduling. The prefix
            includes that stage. Omitted directions and stages after the endpoint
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
        prioritize_routed: Allow the MXFP8 backward routing optimization.
            Defaults to ``True`` and takes effect with Pull or indexed MXFP8 Push and
            ``permute=True`` input replay. Token Wave uses its device ready
            windows. Other policies require ``queue_ready_lookahead=8``.
            This covers input replay alone or combined with activation replay.
            Set ``False`` to disable it on eligible workloads. Activation replay
            alone can be slower and uses the ordinary schedule. Ready routed
            weight gradients and restored-input quantization can fill gaps in
            the main windows. With shared priority enabled, an eligible shared
            Cube task that feeds an eligible shared AIV0 task can run before
            routed weight gradients.
        input_replay_quant: ``"deferred"`` retains restored-input quantization
            in the candidate queue. ``"first_expert"`` inserts the first expert's
            column quantization after its SwiGLU gradient tasks in each math
            worker's primary queue, supplying dW1 while later experts progress.
            For BF16 backward Push, deferred replay quantization can use idle
            communication Vector slots after both Dispatch stages on that worker.
            Requires whole-expert MXFP8 input replay, routed priority, and window 8.
    """
    policy: str | None = None
    queue_ready_lookahead: int = 8
    batch_experts: bool | None = None
    nominal_schedule: bool | None = None
    lowering: Literal["auto", "dense", "compact"] = "auto"
    prioritize_shared: Mapping[Literal["forward", "backward"], str] | None = None
    prioritize_routed: bool = True
    input_replay_quant: Literal["deferred", "first_expert"] = "deferred"


@dataclass(frozen=True)
class MegaMoeTuningOptions:
    """Select experimental execution policies without changing model semantics.

    Pass this immutable value to ``MegaMoeExperts(tuning_options=...)``.
    The executor validates and normalizes its fields during construction; all
    corresponding EP ranks must use the same effective configuration. Fields,
    accepted values and default policies may change between releases.

    Args:
        dispatch_mode: ``"push"`` uses PUT dispatch; ``"pull"`` uses GET dispatch.
            Omitted selects Pull, or Push when expert placement is configured.
            An explicit Pull remains valid with supported expert placement. Both modes use PUT for Combine.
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
        forward_dispatch_dtype: Experimental forward X transport format. "mxfp8"
            requires Ascend950 UDMA, indexed token permutation, and input replay. Supports Pull and Push.
        backward_dispatch_dtype: Experimental routed dY transport format. Defaults to "bf16".
            "mxfp8" requires MXFP8 forward Dispatch and FC2 pre-weighting. It uses the received row
            values for dA and requantizes them along the column axis for dW2, changing dW2 numerics.
        route_mode: Exact routing uses the actual receive counts. Experimental
            bounded_device routing uses a receive bound and validates counts on Device.
        device_route_token_bound: Common maximum input rows per EP rank for variable-length
            routing. Requires bounded_device routing and indexed MXFP8 Push. The bound times Top-K, aligned
            to 128 rows, must cover the most heavily loaded destination.
        expert_placement: A3 BF16 HotReplica planner for a multi-rank EP group.
            None keeps experts on their home ranks.
        replica_bank: "shared" leases one compatible bank across serial layers.
            "dedicated" reserves a separate bank for this executor's resource group.
    """

    dispatch_mode: Literal["push", "pull"] | None = None
    initial_capacity_factor: float | None = None
    capacity_growth_factor: float | None = None
    dispatch_split: int = 4096
    combine_split: int = 4096
    scheduler: MegaMoeSchedulerOptions | None = None
    expert_placement: BasePlanner | None = None
    replica_bank: Literal["shared", "dedicated"] = "shared"
    compute_split: int | None = None
    forward_dispatch_dtype: Literal["bf16", "mxfp8"] = "bf16"
    backward_dispatch_dtype: Literal["bf16", "mxfp8"] = "bf16"
    shared_compute_split: int | None = None
    route_mode: Literal["exact", "bounded_device"] = "exact"
    device_route_token_bound: int | None = None
