# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Pair candidate and control costs before aggregating across clocks, scenarios and windows."""
from collections import defaultdict
from math import isfinite
from statistics import median


def _paired_costs(windows, name):
    """Preserve the sign of each paired time and relative speed change."""
    deltas, gains = defaultdict(list), defaultdict(list)
    for row in windows:
        control = row["predictions"]["baseline"]["finish_us"]
        costs = row["predictions"][name]["finish_us"]
        if control.keys() != costs.keys() or "fixed" not in costs:
            raise ValueError("Scenario coverage differs within a window")
        for key, value in costs.items():
            if not (isfinite(value) and isfinite(control[key]) and min(value, control[key]) > 0):
                raise ValueError("Expected positive finite finish times")
            deltas[key].append(value - control[key])
            gains[key].append(control[key] / value - 1)
    return deltas, gains


def _summary(windows, name, resolution):
    rows = [w["predictions"][name] for w in windows]
    deltas, gains = _paired_costs(windows, name)
    # Never pool unequal coverage across scenarios (e.g. missing synchronization markers).
    changes = {k: median(v) for k, v in deltas.items() if len(v) == len(windows)}
    speeds = [median(gains[k]) for k in changes]
    faster = sum(x < -resolution for x in changes.values())
    slower = sum(x > resolution for x in changes.values())
    path = [r["critical_path_changed"] for r in rows if "critical_path_changed" in r]
    return {"median_delta_us": changes["fixed"], "speedup": median(gains["fixed"]),
            "speedup_range": [min(speeds), max(speeds)], "scenarios": changes,
            "incomplete_scenarios": sorted(deltas.keys() - changes.keys()),
            "faster": faster, "slower": slower, "unresolved": len(changes) - faster - slower,
            "critical_path_changes": sum(path) if len(path) == len(rows) else None,
            "changed_windows": sum(r["queues"] != w["queues"] for w, r in zip(windows, rows, strict=True))}


def _validate_layouts(windows):
    """The same physical queue within a window must have one deterministic prediction."""
    names = windows[0]["predictions"].keys()
    for row in windows:
        predictions = row["predictions"]
        if "baseline" not in names or predictions.keys() != names:
            raise ValueError("Inconsistent candidate coverage")
        if predictions["baseline"]["queues"] != row["queues"]:
            raise ValueError("Control differs from the sampled layout")
        seen = {}
        for data in predictions.values():
            costs = data["finish_us"]
            if seen.setdefault(data["queues"], costs) != costs:
                raise ValueError("Inconsistent costs for the same queue layout")


def assess(windows: list[dict], *, resolution_us: float) -> dict:
    """Keep all queue aliases and sensitivity results. Tiers use a fixed anchor, never chained ties."""
    if not windows or not isfinite(resolution_us) or resolution_us < 0:
        raise ValueError("Supply windows and a finite nonnegative timing resolution")
    _validate_layouts(windows)
    layouts = {}
    for name in windows[0]["predictions"]:
        if name == "baseline":
            continue
        signature = tuple(w["predictions"][name]["queues"] for w in windows)
        if signature not in layouts:
            layouts[signature] = {"names": [], **_summary(windows, name, resolution_us)}
        layouts[signature]["names"].append(name)
    ranked = sorted(layouts.values(), key=lambda x: x["median_delta_us"])
    tier, anchor = 0, None
    for row in ranked:
        if anchor is None or row["median_delta_us"] - anchor > resolution_us:
            tier += 1
            anchor = row["median_delta_us"]
        row["tier"] = tier
    return {"windows": len(windows), "resolution_us": resolution_us, "layouts": ranked,
            "clocks": [w.get("clock") for w in windows],
            "transfer_curves": [w["predictions"]["baseline"].get("transfer_curves") for w in windows]}
