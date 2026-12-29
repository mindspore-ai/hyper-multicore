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
"""Validate rank samples and report same-step forward/backward times on the critical rank."""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import median


def _check_phase_times(data: dict, ranks: int, i: int) -> None:
    """Validate per-rank phase timings for one sample."""
    for r in range(ranks):
        fwd, bwd = data["fwd_ms"][r][i], data["bwd_ms"][r][i]
        if not (isfinite(fwd) and isfinite(bwd) and fwd >= 0 and bwd >= 0
                and isclose(fwd + bwd, data["total_ms"][r][i], abs_tol=1e-8)):
            raise ValueError(f"Phase time mismatch on rank {r}, step {i}")


def critical_steps(row: dict) -> list[tuple[float, float, float, int]]:
    """Return (total, forward, backward, rank) per step after checking the rank matrices."""
    data = row["rank_timings"]
    ranks = len(data["total_ms"])
    samples = row["samples_ms"]
    if not ranks or not samples or len(data["critical_rank"]) != len(samples):
        raise ValueError("Invalid rank count or step count")
    for key in ("total_ms", "fwd_ms", "bwd_ms"):
        if len(data[key]) != ranks or any(len(v) != len(samples) for v in data[key]):
            raise ValueError(f"Invalid dimensions for {key}")
    steps = []
    for i, sample in enumerate(samples):
        rank = max(range(ranks), key=lambda r, step=i: data["total_ms"][r][step])
        if rank != data["critical_rank"][i] or data["total_ms"][rank][i] != sample:
            raise ValueError(f"Critical rank or total time mismatch at step {i}")
        _check_phase_times(data, ranks, i)

        steps.append((sample, data["fwd_ms"][rank][i], data["bwd_ms"][rank][i], rank))
    return steps


def summarize(steps: list[tuple[float, float, float, int]]) -> dict:
    """Select the slowest 5% of steps by total latency. Keep each step's rank and both phases."""
    ordered = sorted(steps, key=lambda x: x[0])
    tail = ordered[-ceil(len(steps) * 0.05):]
    return {
        "n": len(steps),
        "p50_ms": median(t[0] for t in steps),
        "p95_ms": ordered[ceil(0.95 * len(ordered)) - 1][0],
        "fwd_ms": median(t[1] for t in steps),
        "bwd_ms": median(t[2] for t in steps),
        "tail_fwd_ms": median(t[1] for t in tail),
        "tail_bwd_ms": median(t[2] for t in tail),
        "tail_ranks": dict(Counter(t[3] for t in tail)),
    }


def main() -> None:
    """Print one latency summary per configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="Outputs of latency.py --rank-timings")
    args = parser.parse_args()
    for path in args.files:
        groups = defaultdict(list)
        for row in json.loads(path.read_text()):
            key = (row["label"], row["mode"], row["replay"], row["B"], row["H"], row["S_local"],
                   row["S_global"], row["hidden_size"], row["decay"])
            groups[key].extend(critical_steps(row))
        for key, steps in groups.items():
            print(json.dumps({"file": str(path), "config": key, **summarize(steps)}))


if __name__ == "__main__":
    main()
