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
"""Decode MegaMoE indexed PUT and GET payloads and credit ownership."""
from collections import defaultdict

from hyper_multicore.diagnostics.simulator.communication.traffic import Transfers
from .profile import Sample

DISPATCH = ("dispatch", "restore_input_dispatch")


def transport_order(queues: list, ids: set | dict) -> list[list[int]]:
    """Identify physical owners and relative order, including paired PUT followers."""
    return [[t for t in q["tasks"] if t in ids] for q in queues]


def _partitions(sample, stage, count):
    # Elided guest tasks leave holes in the peer-major physical descriptor indices.
    return sample.plan.get("transfers", {}).get(stage, {}).get("partitions", count)


def transfer_peers(sample: Sample) -> dict:
    """Transport descriptors use peer-major task_index, independent of queue rotation."""
    ep = sample.plan["target"]["ep_size"]
    stages = (*DISPATCH, "combine")
    groups = defaultdict(dict)
    for tid, task in sample.tasks.items():
        if task["stage"] in stages:
            groups[task["stage"]][tid] = task["index"]
    peers = {}
    for stage, indices in groups.items():
        size = _partitions(sample, stage, len(indices))
        width, partial = divmod(size, ep)
        slots = set(indices.values())
        if partial or len(slots) != len(indices) or min(slots) < 0 or max(slots) >= size:
            raise ValueError(f"Incomplete peer partitions for {stage}")
        peers.update((tid, index // width) for tid, index in indices.items())
    return peers


def balanced_dispatch(sample: Sample, peers: dict) -> dict:
    """Fold peer rotations onto the local expert and fragment of each Dispatch stage."""
    rank = sample.plan["schedule"]["ep_rank"]
    local = defaultdict(dict)
    for tid, dst in peers.items():
        task = sample.tasks[tid]
        if dst == rank and task["stage"] in DISPATCH:
            local[task["stage"]][task["index"]] = task["trigger_event"]
    signals = {}
    for tid in peers:
        task = sample.tasks[tid]
        if task["stage"] in DISPATCH:
            events = local[task["stage"]]
            slot = task["index"] % len(events)
            signals[tid] = events[rank * len(events) + slot]
    return signals


def bind_transfers(sample: Sample, peers: dict, *, joint_ep: bool) -> tuple[Transfers, dict, dict]:
    """Keep physical transfer metadata separate from task completion counts."""
    payloads, counts = fragments(sample, peers) if peers else ({}, {})
    stages = {i: sample.tasks[i]["stage"] for i in payloads}
    reads = frozenset()
    if sample.plan["target"].get("dispatch_mode") == "pull":
        reads = frozenset(i for i in peers if sample.tasks[i]["stage"] in DISPATCH)
    transfers = Transfers(sample.spans, payloads, stages, (sample.workload or {}).get("node"), reads)
    # Every GET completes locally. Combine is a remote PUT in either Dispatch mode.
    remote = {i: peer for i, peer in peers.items() if i not in reads} if joint_ep else {}
    return transfers, counts, remote


def fragments(sample: Sample, peers: dict) -> tuple[dict, dict]:
    """Return physical transfers per issuing task and exceptions to one credit per task."""
    plan = sample.plan
    target = plan["target"]
    if not sample.workload or not target.get("fuse_token_permute"):
        return {}, {}
    stages = defaultdict(dict)
    for tid in peers:
        task = sample.tasks[tid]
        stages[task["stage"]][task["index"]] = tid
    payloads, counts_by_task = {}, {}
    for stage, ids in stages.items():
        key = "dispatch" if stage in DISPATCH else "combine"
        transfer = plan.get("transfers", {}).get(stage)
        split = transfer["split_rows"] if transfer else plan.get("transfer_split", {}).get(key)
        if split is None:
            continue
        _fragments(sample, stage, ids, split, transfer, peers, payloads, counts_by_task)
    return payloads, counts_by_task


def _partition_rows(sample, stage, ids, split):
    """Validate the route counts against the launch partition before expanding tiles."""
    experts = sample.plan["target"]["num_experts"]
    key = "dispatch" if stage in DISPATCH else "combine"
    counts = sample.workload.get(key + "_rows", ())
    if len(counts) != experts:
        raise ValueError(f"Incomplete EP route annotations for {stage}")
    pieces, rem = divmod(_partitions(sample, stage, len(ids)), experts)
    if rem or not pieces or split <= 0:
        raise ValueError(f"Invalid fragment geometry for {stage}")
    for slot, rows in enumerate(counts):
        if not isinstance(rows, int) or isinstance(rows, bool) or not 0 <= rows <= split * pieces:
            raise ValueError(f"Invalid row count for {stage}")
        if rows and any(i not in ids for i in range(slot * pieces, (slot + 1) * pieces)):
            raise ValueError(f"Missing active transfer for {stage} slot {slot}")
    return counts, pieces


def _fragments(sample, stage, ids, split, transfer, peers, payloads, counts_by_task):
    """Only indexed Push moves empty credits to tile zero. GET completion is local per task."""
    counts, pieces = _partition_rows(sample, stage, ids, split)
    indexed_push = stage in DISPATCH and sample.plan["target"]["dispatch_mode"] == "push"
    width = _row_bytes(sample, stage, transfer) if transfer else None
    for index, tid in ids.items():
        expert, tile = divmod(index, pieces)
        rows = counts[expert]
        size = min(split, max(0, rows - tile * split))
        if indexed_push:
            empty = pieces - (rows + split - 1) // split
            counts_by_task[tid] = int(size > 0) + (empty if tile == 0 else 0)
        if transfer:
            payloads[tid] = [(peers[tid], size * width)]
    if transfer:
        _pair(payloads, ids, transfer["pairs"])


def _row_bytes(sample, stage, transfer):
    """Combine data and scale bytes with the auxiliary payload captured from the host graph."""
    target = sample.plan["target"]
    width = target["hidden_size"]
    dtype = "bf16"
    if stage == "dispatch":
        dtype = target[sample.labels["phase"] + "_dispatch_dtype"]
    elif stage == "restore_input_dispatch":
        dtype = target["input_replay_dtype"]
    data = width + (width + 31) // 32 if dtype == "mxfp8" else 2 * width
    return data + transfer["scalar_bytes"]


def _pair(payloads, ids, pairs):
    """Move the paired payload to the leader, retaining both tasks and their event ownership."""
    used = set()
    tids = set(ids.values())
    for leader, index in pairs:
        follower = ids.get(index)
        if (leader not in tids or follower is None or leader == follower
                or used.intersection((leader, follower))):
            raise ValueError("Invalid paired PUT mapping")
        used.update((leader, follower))
        payloads[leader].extend(payloads[follower])
        payloads[follower] = []
