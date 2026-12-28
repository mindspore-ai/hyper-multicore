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
from typing import Any
from threading import Lock

from hyper_multicore.experimental import (
    MegaMoePriorityOptions, MegaMoeSchedulerOptions, MegaMoeTuningOptions, PhaseScheduleOptions, VectorScheduleOptions,
)

from .numerics import MegaMoeNumericsOptions, SwiGLUParameters
from .spec import BASE_INDEXED, IndexedPushDefaults


@dataclass(frozen=True)
class MegaMoePreset:
    """Concrete defaults for fields inherited by the public constructor."""

    numerics_options: MegaMoeNumericsOptions
    tuning_options: MegaMoeTuningOptions
    ep32_hot_replica: IndexedPushDefaults = BASE_INDEXED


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


def _make_preset(*, numerics_options, tuning_options, ep32_hot_replica=None):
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
        IndexedPushDefaults(**(ep32_hot_replica or {})),
    )


@cache
def _load_preset(name: str) -> MegaMoePreset:
    """Read a packaged preset once, without loading YAML on import."""
    import yaml  # pylint: disable=import-outside-toplevel

    path = Path(__file__).with_name("presets") / f"{name}.yaml"
    return _make_preset(**yaml.safe_load(path.read_text(encoding="utf-8")))


def resolve_preset(name: str | None, *, indexed: bool, whole_expert: bool) -> MegaMoePreset:
    """A preset never enables indexed transport or changes the requested compute policy."""
    if name is not None and name != DEFAULT_PRESET:
        raise ValueError(f"Unknown MegaMoE preset {name!r}. Expected {DEFAULT_PRESET!r} or None")
    if name is None or not indexed or not whole_expert:
        return BASE_PRESET
    # functools.cache alone can execute concurrent first calls more than once.
    with _LOAD_LOCK:
        return _load_preset(name)


def resolve_indexed_defaults(spec: dict[str, Any], defaults: IndexedPushDefaults) -> IndexedPushDefaults:
    """Match the bounded EP32 training layout after resolving the physical slot budget."""
    expected = {
        "dispatch_mode": "push", "fuse_route_metadata": True, "compute_split": None, "indexed_moonep": False,
        "ep_size": 32, "num_experts": 256, "top_k": 8, "replica_slots_per_rank": 5,
        "device_route_token_bound": 8192, "device_route_receive_factor": 1.25,
        "dispatch_split": 4096, "combine_split": 4096, "hidden_size": 3584, "intermediate_size": 1792,
        "shared_intermediate_size": 1792, "apply_probs_before_fc2": True,
    }
    activation = spec["activation_parameters"]
    if (spec.get("auto_indexed_schedule") and isinstance(activation, SwiGLUParameters) and activation.fp32
            and spec["recompute"].permute and spec["recompute"].activation
            and all(spec[key] == value for key, value in expected.items())):
        return defaults
    return BASE_INDEXED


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
    if bounded and factor is None:
        factor = defaults.device_route_receive_factor
    forward = tuning.forward_dispatch_dtype
    if forward is None:
        forward = defaults.forward_dispatch_dtype
    replay_dtype = tuning.input_replay_dtype
    if replay_dtype is None:
        replay_dtype = defaults.input_replay_dtype if replay and forward == "mxfp8" else "bf16"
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
