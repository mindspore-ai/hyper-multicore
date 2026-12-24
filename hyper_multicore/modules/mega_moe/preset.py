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
"""Constructor defaults for whole-expert indexed MXFP8 execution."""

from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from threading import Lock

from hyper_multicore.experimental import (
    MegaMoePriorityOptions, MegaMoeSchedulerOptions, MegaMoeTuningOptions, PhaseScheduleOptions, VectorScheduleOptions,
)

from .hot_replica.planner.hot_replica import HotReplicaPlanner
from .numerics import MegaMoeNumericsOptions
from .routing import MegaMoeRoutingOptions


@dataclass(frozen=True)
class MegaMoePreset:
    """Concrete defaults for fields inherited by the public constructor."""

    numerics_options: MegaMoeNumericsOptions
    tuning_options: MegaMoeTuningOptions


DEFAULT_PRESET = "aiv_bound"
BASE_PRESET = MegaMoePreset(
    MegaMoeNumericsOptions(token_reduction="default"),
    MegaMoeTuningOptions(
        forward_dispatch_dtype="bf16", backward_dispatch_dtype="bf16", input_replay_dtype="bf16",
        dispatch_split=4096, combine_split=4096, fuse_route_metadata=False,
        scheduler=MegaMoeSchedulerOptions(
            queue_ready_lookahead=8, early_replay_quant_experts=0, priority=MegaMoePriorityOptions(routed=True),
            backward=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="default")),
        ),
    ),
)
_LOAD_LOCK = Lock()


def _make_preset(*, numerics_options, tuning_options):
    """Fill omitted YAML entries from the base options, validating names at each level."""
    tuning = dict(tuning_options)
    scheduler = dict(tuning.pop("scheduler", {}))
    priority = scheduler.pop("priority", {})
    backward = dict(scheduler.pop("backward", {}))
    vector = backward.pop("vector", {})
    base = BASE_PRESET.tuning_options.scheduler
    phase = replace(base.backward, vector=replace(base.backward.vector, **vector), **backward)
    schedule = replace(base, priority=replace(base.priority, **priority), backward=phase, **scheduler)
    return MegaMoePreset(
        replace(BASE_PRESET.numerics_options, **numerics_options),
        replace(BASE_PRESET.tuning_options, scheduler=schedule, **tuning),
    )


@cache
def _load_preset(name: str) -> MegaMoePreset:
    """Read a packaged preset once, without loading YAML on import."""
    import yaml  # pylint: disable=import-outside-toplevel

    path = Path(__file__).with_name("presets") / f"{name}.yaml"
    return _make_preset(**yaml.safe_load(path.read_text(encoding="utf-8")))


def resolve_preset(
    name: str | None, *, indexed: bool, whole_expert: bool, routing: MegaMoeRoutingOptions | None,
) -> MegaMoePreset:
    """A preset never enables indexed transport or changes the requested compute policy."""
    if name is not None and name != DEFAULT_PRESET:
        raise ValueError(f"Unknown MegaMoE preset {name!r}. Expected {DEFAULT_PRESET!r} or None")
    if name is None or not indexed or (not whole_expert and routing is None):
        return BASE_PRESET
    # functools.cache alone can execute concurrent first calls more than once.
    with _LOAD_LOCK:
        preset = _load_preset(name)
    if routing is not None and isinstance(routing.planner, HotReplicaPlanner):
        # Keep the smaller symmetric source on the indexed replica path.
        preset = replace(preset, tuning_options=replace(preset.tuning_options, dispatch_mode="pull"))
    if whole_expert:
        return preset
    # A stable routing configuration binds the transfer and reduction semantics
    # independently of the schedule. Waves have separate readiness and planning.
    return replace(preset, tuning_options=replace(
        preset.tuning_options, scheduler=BASE_PRESET.tuning_options.scheduler, fuse_route_metadata=False,
    ))


def _resolve_input_dtypes(
    tuning: MegaMoeTuningOptions, defaults: MegaMoeTuningOptions, replay: bool,
) -> tuple[str | None, str | None]:
    """Inherit MXFP8 replay only for MXFP8 forward inputs with permutation replay."""
    forward = tuning.forward_dispatch_dtype
    if forward is None:
        forward = defaults.forward_dispatch_dtype
    replay_dtype = tuning.input_replay_dtype
    if replay_dtype is None:
        replay_dtype = defaults.input_replay_dtype if replay and forward == "mxfp8" else "bf16"
    return forward, replay_dtype


def apply_tuning_defaults(
    tuning: MegaMoeTuningOptions, defaults: MegaMoeTuningOptions, *, replay: bool,
) -> MegaMoeTuningOptions:
    """Inherit transport settings without enabling device routing or changing the caller's bounds."""
    mode = tuning.dispatch_mode
    if mode is None:
        mode = defaults.dispatch_mode or ("push" if tuning.expert_placement is not None else "pull")
    bounded = tuning.route_mode == "bounded_device"
    fusion = tuning.fuse_route_metadata
    if fusion is None:
        fusion = bounded and defaults.fuse_route_metadata
    factor = tuning.device_route_receive_factor
    # Replica planners own their live load budgets, including automatic MoonEP capacity.
    if bounded and factor is None and tuning.expert_placement is None:
        factor = defaults.device_route_receive_factor
    forward, replay_dtype = _resolve_input_dtypes(tuning, defaults, replay)
    return replace(
        tuning,
        dispatch_mode=mode,
        fuse_route_metadata=fusion,
        device_route_receive_factor=factor,
        forward_dispatch_dtype=forward,
        backward_dispatch_dtype=(defaults.backward_dispatch_dtype if tuning.backward_dispatch_dtype is None
                                 else tuning.backward_dispatch_dtype),
        input_replay_dtype=replay_dtype,
        dispatch_split=defaults.dispatch_split if tuning.dispatch_split is None else tuning.dispatch_split,
        combine_split=defaults.combine_split if tuning.combine_split is None else tuning.combine_split,
    )
