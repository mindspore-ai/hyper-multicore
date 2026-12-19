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

import ctypes
import importlib
import importlib.util
from functools import lru_cache
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
from weakref import WeakKeyDictionary

import torch
from hyper_multicore import _collective

from hyper_multicore._loader import query_npu_arch, validate_native_compatibility
from hyper_multicore._native_manifest import HOT_REPLICA_BF16_TARGETS, SHMEM_DEPENDENCIES, select_shmem_backend

from ..planner.receive import load_replica_planner


_MTE_EDGES = WeakKeyDictionary()


@lru_cache(maxsize=1)
def load_bridge() -> ModuleType:
    """Resolve the private bridge once for the loaded device variant."""
    return load_native_extension("_hot_replica_shared_bridge")


def _local_mte_peers(tensor, rank, ranks):
    """Read the active SHMEM mapping once when binding the heap."""
    bridge = load_bridge()
    probe = getattr(bridge, "mte_peers", None)
    if probe is None:
        return (False,) * ranks
    peers = torch.empty(ranks, dtype=torch.int32, device=tensor.device)
    probe(peers, rank)
    return tuple(value == 1 for value in peers.tolist())


def replica_mte_edges(tensor: torch.Tensor, manager: Any) -> tuple[tuple[bool, ...], ...]:
    """Agree on bidirectional replica edges once per attached heap epoch."""
    epoch = manager.epoch
    cached = _MTE_EDGES.get(manager)
    if cached is not None and cached[0] == epoch:
        return cached[1]
    group, ranks = manager.root_group, len(manager.members)
    rank = torch.distributed.get_rank(group)
    failure, peers = None, ()
    try:
        peers = _local_mte_peers(tensor, rank, ranks)
    except Exception as error:  # pylint: disable=broad-exception-caught
        failure = error
    report = None if failure is None else _collective.failure_report(failure)
    results = _collective.exchange((peers, report), group=group, failure_prefix="HotReplica MTE probe")
    rows, failures = zip(*results)
    if any(failures):
        details = _collective.format_collective_failures(failures)
        raise RuntimeError(f"HotReplica MTE probe failed on {details}") from failure
    if len(rows) != ranks or any(len(row) != ranks for row in rows):
        raise RuntimeError("HotReplica MTE probe does not match its SHMEM Root")
    edges = tuple(tuple(a == b or rows[a][b] and rows[b][a] for b in range(ranks)) for a in range(ranks))
    # The unrestricted planner can keep using its native search.
    edges = () if all(map(all, edges)) else edges
    _MTE_EDGES[manager] = epoch, edges
    return edges


@lru_cache(maxsize=None)
def _selection(npu_arch: int) -> tuple[Path, str, dict, dict]:
    """Resolve artifact paths and capabilities from the same validated variant."""
    selected = validate_native_compatibility()
    backend, sdk = select_shmem_backend(selected["manifest"], npu_arch)
    target = HOT_REPLICA_BF16_TARGETS.get(backend)
    artifacts = selected["variant"].get(target[1]) if target is not None else None
    if artifacts is None or artifacts.get("soc") != target[0]:
        raise RuntimeError(f"Selected HMC adapter has no {backend} BF16 HotReplica capability")
    for key in ("bridge", "kernels"):
        if not (selected["root"] / artifacts[key]).is_file():
            raise RuntimeError(f"Selected HotReplica artifact is missing: {key}")
    capabilities = sdk.get("capabilities")
    if capabilities is None:
        info = selected["build_info"]
        capabilities = {"bf16_replica_partials": info.get("a3_replica_bf16_partials", False),
                        "bf16_pull_runtime_rows": info.get("a3_bf16_pull_runtime_rows", False)}
    return selected["root"], sdk["shmem_root"], artifacts, capabilities


def load_replica_capabilities(npu_arch: int, *, host_planner: bool = True) -> dict[str, bool]:
    """Validate and load the optional host planner before device execution."""
    root, _, artifacts, capabilities = _selection(npu_arch)
    if host_planner and "planner" in artifacts:
        load_replica_planner(root / artifacts["planner"])
    return capabilities


def native_library_path(filename: str) -> Path:
    """Resolve HotReplica from the framework variant and active SHMEM backend."""
    root, _, artifacts, _ = _selection(query_npu_arch())
    key = {
        "_hot_replica_shared_bridge.so": "bridge",
        "libhmc_hot_replica_kernels.so": "kernels",
    }[filename]
    return root / artifacts[key]


@lru_cache(maxsize=1)
def _load_kernels():
    """Load the selected private dependencies without initializing a SHMEM root."""

    root, sdk, _, _ = _selection(query_npu_arch())
    root = root / sdk
    handles = tuple(ctypes.CDLL(str(root / name), mode=ctypes.RTLD_LOCAL) for name in SHMEM_DEPENDENCIES)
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
