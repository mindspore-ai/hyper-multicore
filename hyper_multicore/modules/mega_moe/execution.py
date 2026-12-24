# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Shared execution decisions. These functions never load a device or a kernel."""
from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hyper_multicore.scheduler.graph import ComputeGraph
    from .spec import MegaMoeSpec


def task_ranges(graph: "ComputeGraph") -> dict[str, range]:
    """Index logical stages in the order in which the task builder emitted them."""
    offset, ranges = 0, {}
    for op in graph.topological_sort():
        ranges[op.name] = range(offset, offset + op.task_num)
        offset += op.task_num
    return ranges


def select_graph(precision: str, indexed: bool, has_planner: bool) -> str:
    """Resolve the worker family at the configuration boundary."""
    if precision == "bf16" and not indexed:
        return "classic"
    if precision == "mxfp8" and has_planner and not indexed:
        return "packed_replica"
    return "staged"


def uses_staged_graph(graph_kind: str) -> bool:
    """Both staged workers use seven event stages, even with contiguous rows."""
    if graph_kind not in ("classic", "staged", "packed_replica"):
        raise ValueError(f"Unknown MegaMoE graph kind {graph_kind!r}")
    return graph_kind != "classic"


class InputReplay(Enum):
    """The owner of the saved-input reconstruction for dW1."""

    SAVED = auto()
    STANDALONE = auto()
    EXPERT = auto()
    WAVE = auto()


def input_replay(spec: "MegaMoeSpec") -> InputReplay:
    """Resolve once from row ownership and dependencies, independent of matrix format."""
    if not spec.recompute.permute:
        return InputReplay.SAVED
    if spec.compute_split is not None:
        fused = spec.fuse_token_permute or spec.prioritize_routed
        return InputReplay.WAVE if fused else InputReplay.STANDALONE
    if spec.fuse_token_permute or spec.dispatch_mode == "pull":
        return InputReplay.EXPERT
    return InputReplay.STANDALONE
