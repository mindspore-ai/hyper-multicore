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
"""Account for observed physical routing without assuming symmetric EP traffic."""
import subprocess

import numpy as np

from ..hot_replica.planner.receive import hot_replica_budget, indexed_scratch_bytes, receive_limit, receive_percent
from ..spec import _COMMUNICATION_SPLIT


def _matrix(rows, shape, name):
    data = np.asarray(rows)
    if data.shape != shape or data.dtype.kind not in "iu" or np.any(data > 2**31 - 1):
        raise ValueError(f"Invalid {name} in replica profile, expected integer shape {shape}")
    return data.astype(np.int64, copy=False)


def _routes(replica):
    """Recover counts per source and logical expert, preserving physical slot indices."""
    copies, home = replica["copies"], replica["home"]
    ep = len(copies)
    if not ep or not isinstance(home, int) or home <= 0 or not copies[0]:
        raise ValueError("Missing replica geometry")
    slots = len(copies[0])
    width = home + slots
    nodes = _matrix(replica["rank_nodes"], (ep,), "rank_nodes")
    guests = _matrix(copies, (ep, slots), "copies")
    physical = _matrix(replica["counts_by_source"], (ep, ep * width), "counts_by_source")
    if np.any(physical < 0) or np.any(guests < -1) or np.any(guests >= ep * home):
        raise ValueError("Invalid physical rows or guest expert ID")
    # Each destination stores its home experts first, then the guest slots.
    owners = np.arange(ep * home).reshape(ep, home)
    logical_ids = np.concatenate((owners, guests), axis=1).ravel()
    active = logical_ids >= 0
    if physical[:, ~active].any():
        raise ValueError("Nonzero dispatch to an unused guest slot")
    logical = np.zeros((ep, ep * home), dtype=np.int64)
    np.add.at(logical, (np.arange(ep)[:, None], logical_ids[active]), physical[:, active])
    return logical, physical.reshape(ep, ep, width), guests, nodes


def _load_metrics(replica):
    logical, physical, guests, nodes = _routes(replica)
    ep, slots = guests.shape
    before = logical.reshape(ep, ep, -1).sum(axis=2)
    after = physical.sum(axis=2)
    received = after.sum(axis=0)
    cross = nodes[:, None] != nodes[None, :]
    metrics = {
        "peak_receive_rows": int(received.max()),
        "mean_receive_rows": float(received.mean()),
        "placement_table_bytes": (guests.size + physical.size) * np.dtype(np.int32).itemsize,
        "reserved_slots_per_rank": slots,
        "active_slots_by_rank": (guests >= 0).sum(axis=1).tolist(),
        "home_rows_by_rank": before.sum(axis=0).tolist(),
        "received_rows_by_rank": received.tolist(),
        "home_cross_node_rows": int(before[cross].sum()),
        "cross_node_rows": int(after[cross].sum()),
        "max_cross_node_peer_rows": int(after[cross].max(initial=0)),
    }
    if replica.get("max_receive_rows") is not None:
        metrics["max_receive_rows"] = replica["max_receive_rows"]
        metrics["bound_headroom_rows"] = replica["max_receive_rows"] - metrics["peak_receive_rows"]
    return metrics


def replica_metrics(replica: dict) -> dict:
    """Compare home ownership with the captured dispatch. Count rows, not transfer time."""
    metrics = _load_metrics(replica)
    metrics.update({key: replica[key] for key in ("ep_rank", "queue_view", "balanced_indexed_push",
                                                 "early_replay_quant_experts", "runtime_sha256", "receive_percent")})
    metrics["min_receive_headroom_rows"] = replica["receive_capacity"] - metrics["peak_receive_rows"]
    return metrics


def bind_replica(plan: dict, workload: dict) -> dict:
    """Expose physical per-peer rows in the same order as the indexed Push descriptors."""
    replica = workload["replica"]
    metrics = replica_metrics(replica)
    rank = plan["schedule"]["ep_rank"]
    ep = plan["target"]["ep_size"]
    home = plan["geometry"]["indexed_home_experts"]
    width = home + metrics["reserved_slots_per_rank"]
    if (replica["ep_rank"] != rank or not 0 <= rank < ep or len(replica["copies"]) != ep
            or replica["home"] != home or width * ep != plan["target"]["num_experts"]
            or replica["queue_view"] != plan["queue_view"] or plan["target"]["dispatch_mode"] != "push"
            or replica["receive_capacity"] != plan["receive_capacity"]):
        raise ValueError("Replica placement does not match the captured execution plan")
    rows = replica["counts_by_source"]
    start = rank * width
    combine = [n for source in rows for n in source[start:start + width]]
    return {**workload, "replica_metrics": metrics, "dispatch_rows": rows[rank],
            "combine_rows": combine, "node": str(replica["rank_nodes"][rank])}


def _placement(helper, inputs, logical, slots, percent, capacity):
    ep = len(logical)
    home = inputs["home"]
    if not 1 <= slots <= home or indexed_scratch_bytes(ep, ep * home, slots) > 48 * 1024:
        raise ValueError("Invalid guest count or indexed replica scratch budget")
    fields = [ep, home, slots, capacity, percent, *inputs["rank_nodes"]]
    values = np.concatenate((fields, np.ravel(inputs["mte_edges"]), logical.ravel()))
    result = subprocess.run([helper], input=" ".join(map(str, values)), capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Replica planner failed")
    output = np.asarray(result.stdout.split(), dtype=np.int64)
    copies = output[:ep * slots].reshape(ep, slots)
    rows = output[ep * slots:].reshape(ep, ep * (home + slots))
    placement = {"home": home, "copies": copies.tolist(), "counts_by_source": rows.tolist(),
                 "rank_nodes": inputs["rank_nodes"], "receive_percent": percent, "max_receive_rows": capacity}
    if not np.array_equal(_routes(placement)[0], logical):
        raise ValueError("Rebuilt placement changed source or logical expert counts")
    return placement


def compare_placements(replica: dict, candidates: dict, helper) -> dict:
    """Replay a bounded indexed Push capture. No task durations are inherited across placements."""
    required = ("mte_edges", "token_bound", "top_k", "max_receive_rows", "moonep")
    if any(replica.get(key) is None for key in required) or replica["moonep"]:
        raise ValueError("Placement replay requires a bounded HotReplica capture with device topology")
    logical, _, copies, nodes = _routes(replica)
    ep, home = len(nodes), replica["home"]
    edges = _matrix(replica["mte_edges"], (ep, ep), "mte_edges")
    bound, top_k = replica["token_bound"], replica["top_k"]
    if not 0 < top_k <= ep * home or not 0 < bound * top_k * ep <= 2**31 - 1:
        raise ValueError("Invalid bounded Top-K geometry")
    tokens, remainder = np.divmod(logical.sum(axis=1), top_k)
    if (remainder.any() or np.any(tokens > bound) or np.any(logical > tokens[:, None])
            or np.any(nodes < 0) or not np.isin(edges, [0, 1]).all()):
        raise ValueError("Inconsistent source counts or replica topology")
    percent = replica["receive_percent"]
    if (not isinstance(percent, int) or percent < 100 or percent > 2**31 - 1
            or replica["max_receive_rows"] != receive_limit(percent, bound * top_k, 1)):
        raise ValueError("Inconsistent HotReplica receive bound")
    baseline = _placement(helper, replica, logical, copies.shape[1], percent, replica["max_receive_rows"])
    if any(baseline[k] != replica[k] for k in ("copies", "counts_by_source")):
        raise ValueError("CPU placement does not reproduce the captured physical rows and copies")
    reference = _load_metrics(replica)
    results = {}
    for name, options in candidates.items():
        try:
            if set(options) != {"device_route_receive_factor"} or options["device_route_receive_factor"] is None:
                raise ValueError("Specify only device_route_receive_factor for placement replay")
            requested = receive_percent(options["device_route_receive_factor"])
            slots, percent = hot_replica_budget(home, None, requested)
            capacity = receive_limit(percent, bound * top_k, 1)
            if capacity > 2**31 - _COMMUNICATION_SPLIT:
                raise ValueError("Receive bound exceeds INT32 after alignment")
            placement = _placement(helper, replica, logical, slots, percent, capacity)
            metrics = _load_metrics(placement)
            if metrics["peak_receive_rows"] > capacity:
                raise ValueError("Rebuilt placement exceeds its receive bound")
            fields = ("peak_receive_rows", "cross_node_rows", "reserved_slots_per_rank", "placement_table_bytes",
                      "max_receive_rows", "bound_headroom_rows")
            delta = {k: metrics[k] - reference[k] for k in fields}
            results[name] = {"policy": options, "metrics": metrics, "delta": delta, "placement": placement}
        except (ValueError, TypeError) as exc:
            results[name] = {"policy": options, "error": str(exc)}
    return {"baseline": reference, "candidates": results}
