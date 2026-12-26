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
"""Load the private HotReplica communication and count kernels."""

from __future__ import annotations

from typing import Any
import ctypes
import importlib
import importlib.util
from functools import lru_cache
from pathlib import Path
import sys
from types import ModuleType
from weakref import WeakKeyDictionary

import torch
from hyper_multicore.shmem.runtime import collective as _collective

from hyper_multicore.runtime import query_npu_arch, validate_native_compatibility
from hyper_multicore._capability_replica import HOT_REPLICA_BF16_TARGETS
from hyper_multicore.shmem.runtime import component_resources

from ..planner.receive import load_replica_planner


_MTE_EDGES = WeakKeyDictionary()


def _local_mte_peers(tensor, rank, ranks):
    """Query the same runtime state that the A5 device prefetch uses."""
    bridge = load_native_extension("_hot_replica_shared_bridge")
    probe = getattr(bridge, "mte_peers", None)
    if probe is None:
        return (False,) * ranks
    peers = torch.empty(ranks, dtype=torch.int32, device=tensor.device)
    probe(peers, rank)
    return tuple(value == 1 for value in peers.tolist())


def a5_mte_edges(tensor: torch.Tensor, manager: Any) -> Any:
    """Agree on bidirectional replica edges once per attached heap epoch."""
    epoch = manager.epoch
    cached = _MTE_EDGES.get(manager)
    if cached is not None and cached[0] == epoch:
        return cached[1]
    group, ranks = manager.root_group, manager.root_size
    rank = torch.distributed.get_rank(group)
    failure, peers = None, ()
    try:
        peers = _local_mte_peers(tensor, rank, ranks)
    except Exception as error:  # pylint: disable=broad-exception-caught
        failure = error
    report = None if failure is None else _collective.failure_report(failure)
    results = _collective.exchange((peers, report), group=group, failure_prefix="A5 HotReplica MTE probe")
    rows, failures = zip(*results)
    if any(failures):
        details = _collective.format_collective_failures(failures)
        raise RuntimeError(f"A5 HotReplica MTE probe failed on {details}") from failure
    if len(rows) != ranks or any(len(row) != ranks for row in rows):
        raise RuntimeError("A5 HotReplica MTE probe does not match its SHMEM Root")
    edges = tuple(tuple(a == b or rows[a][b] and rows[b][a] for b in range(ranks)) for a in range(ranks))
    # The unrestricted planner can keep using its native search.
    edges = () if all(map(all, edges)) else edges
    _MTE_EDGES[manager] = epoch, edges
    return edges


@lru_cache(maxsize=None)
def _selection(npu_arch: int) -> tuple[tuple[Path, ...], dict, dict]:
    """Resolve artifacts and capabilities from the same validated variant."""
    keys = {name: key for name, (_, key) in HOT_REPLICA_BF16_TARGETS.items()}
    selected = component_resources(validate_native_compatibility(), npu_arch, keys,
                                   file_keys=("kernels", "bridge", "planner", "allocator"))
    target = HOT_REPLICA_BF16_TARGETS.get(selected.backend)
    artifacts = selected.files
    if target is None or selected.metadata.get("soc") != target[0]:
        raise RuntimeError(f"Selected HMC adapter has no {selected.backend} BF16 HotReplica capability")
    for key in ("bridge", "kernels"):
        if not artifacts[key].is_file():
            raise RuntimeError(f"Selected HotReplica artifact is missing: {key}")
    capabilities = selected.capabilities
    if capabilities is None:
        info = selected.build_info
        capabilities = {"bf16_replica_partials": info.get("a3_replica_bf16_partials", False),
                        "bf16_pull_runtime_rows": info.get("a3_bf16_pull_runtime_rows", False)}
    return selected.libraries, artifacts, capabilities


def load_replica_capabilities(npu_arch: int) -> dict[str, bool]:
    """Validate and load the optional host planner before device execution."""
    _, artifacts, capabilities = _selection(npu_arch)
    if "planner" in artifacts:
        load_replica_planner(artifacts["planner"])
    return capabilities


def native_library_path(filename: str) -> Path:
    """Resolve HotReplica from the framework variant and active SHMEM backend."""
    _, artifacts, _ = _selection(query_npu_arch())
    key = {
        "_hot_replica_shared_bridge.so": "bridge",
        "libhmc_hot_replica_kernels.so": "kernels",
    }[filename]
    return artifacts[key]


@lru_cache(maxsize=1)
def _load_kernels():
    """Load the selected private dependencies without initializing a SHMEM root."""

    libraries, _, _ = _selection(query_npu_arch())
    handles = tuple(ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL) for path in libraries)
    return handles, ctypes.CDLL(str(native_library_path("libhmc_hot_replica_kernels.so")), mode=ctypes.RTLD_GLOBAL)


def load_native_extension(name: str) -> ModuleType:
    """Load only the matching, integrity-validated framework host bridge."""
    module_name = __package__ + "." + name
    library = native_library_path(name + ".so").resolve()
    cached = sys.modules.get(module_name)
    if cached is not None:
        if Path(getattr(cached, "__file__", "")).resolve() != library:
            raise RuntimeError(f"HotReplica extension already loaded from another artifact: {module_name}")
        return cached
    _load_kernels()
    spec = importlib.util.spec_from_file_location(module_name, library)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load HotReplica extension: {module_name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[module_name] = module
    return module
