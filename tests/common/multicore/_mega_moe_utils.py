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
"""Device evidence shared by the MegaMoe acceptance workers."""

import gc
import hashlib
import json
import os
import platform
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from hyper_multicore import shmem
from hyper_multicore._core_spec import get_device_core_spec
from hyper_multicore._loader import (
    get_multicore_paths, query_npu_arch, select_native_shmem, validate_native_compatibility,
)
from hyper_multicore.modules.mega_moe.backends.bf16 import autograd as bf16_autograd
from tests.common.multicore._evidence_helpers import source_revision
from tests.common.port_utils import allocate_port


@contextmanager
def capture_bf16_weight_grads() -> Iterator[list[tuple[torch.Tensor, ...]]]:
    """Capture native weight gradients before autograd converts them to the parameter dtype."""
    captured = []
    backward = bf16_autograd._backward_with_state  # pylint: disable=protected-access

    def _capture(*args, **kwargs):
        result = backward(*args, **kwargs)
        captured.append(tuple(gradient.detach().clone() for gradient in result[1:3]))
        return result

    with patch.object(bf16_autograd, "_backward_with_state", side_effect=_capture):
        yield captured


def start_shmem_lifetime() -> None:
    """Coordinate a fresh SHMEM endpoint for one MegaMoe scenario."""
    dist.barrier()
    endpoint = [f"tcp://127.0.0.1:{allocate_port()}" if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(endpoint, src=0)
    os.environ["HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT"] = endpoint[0]


def memory_sample() -> dict[str, int]:
    """Measure allocator usage separately from the external symmetric heap."""
    torch.npu.synchronize()
    free_bytes, total_bytes = torch.npu.mem_get_info()
    return {
        "allocated_bytes": torch.npu.memory_allocated(),
        "reserved_bytes": torch.npu.memory_reserved(),
        "device_used_bytes": total_bytes - free_bytes,
        # The external SHMEM heap is absent from Torch allocator statistics.
        "shmem_heap_bytes": (shmem.debug_state().get("config") or {}).get("heap_size_bytes", 0),
    }


def collect_memory() -> dict[str, int]:
    """Collect released graphs before sampling stable allocation usage."""
    gc.collect()
    return memory_sample()


def assert_stable_memory(samples: list[dict[str, int]]) -> None:
    """Reject retained allocation growth after fixed-shape warmup."""
    allocated = [sample["allocated_bytes"] for sample in samples]
    allowance = 1024 * 1024
    assert max(allocated) - min(allocated) <= allowance, (
        f"rank={dist.get_rank()}: live memory failed to stabilize: "
        f"samples={allocated}, allowed_variation={allowance}."
    )


def environment_identity() -> dict:
    """Record the exact software, chip and loaded vendor used by a device run."""
    root = Path(os.getenv("HP_VALIDATION_REPO", str(Path(__file__).resolve().parents[3])))
    core_spec = get_device_core_spec(torch.npu.current_device())
    vendor, adapter = get_multicore_paths()
    cann_root = Path(os.environ["ASCEND_HOME_PATH"])
    version_files = [cann_root / "version.cfg", cann_root / "version.info", cann_root / "opp/version.info"]
    versions = {
        str(path): path.read_text(encoding="utf-8")
        for path in version_files if path.is_file()
    }
    native_files = [adapter, *vendor.rglob("*.so"), *vendor.rglob("*.o")]
    selected = validate_native_compatibility()
    sdk_soc_type = shmem.debug_state()["backend_soc_type"]
    backend, spec = select_native_shmem(selected)
    if spec["sdk_soc_type"] != sdk_soc_type:
        raise RuntimeError(f"Loaded SHMEM backend {sdk_soc_type} differs from the selected backend {backend}")
    native_files.append(selected["root"] / selected["variant"]["shmem_so"][backend])
    native_files.extend((selected["root"] / spec["shmem_root"]).rglob("*.so"))
    return {
        **source_revision(root),
        "worker_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (root / "tests/torch").glob("*mega_moe*.py")
        },
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "chip": torch.npu.get_device_name(),
        "device_limits": {
            "cube_core_num": core_spec.num_cube_cores,
            "vector_core_num": core_spec.num_vector_cores,
        },
        "cann_root": str(cann_root),
        "cann_version_files": versions,
        "native_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in native_files
        },
    }


def mxfp8_test_device_supported() -> bool:
    """Record unsupported worker devices before entering any MXFP8 execution."""
    if query_npu_arch(torch.npu.current_device()) == 3510:
        return True
    result = Path(os.environ["HP_MEGA_MOE_LEVEL1_RESULT"])
    result.with_suffix(f".unsupported-{os.environ.get('RANK', '0')}").touch()
    return False


def write_evidence(result: dict) -> None:
    """Persist every rank's acceptance data and the software identity."""
    if dist.is_initialized():
        rank_results = [None] * dist.get_world_size()
        dist.all_gather_object(rank_results, result)
        writer = dist.get_rank() == 0
    else:
        # Standalone EP1 numerical replays intentionally do not create an HCCL group.
        if int(os.environ.get("WORLD_SIZE", "1")) != 1 or int(os.environ.get("RANK", "0")) != 0:
            raise RuntimeError("Multi-rank evidence requires an initialized process group")
        rank_results = [result]
        writer = True
    if writer:
        path = Path(os.environ["HP_MEGA_MOE_LEVEL1_RESULT"])
        path.parent.mkdir(parents=True, exist_ok=True)
        evidence = {"environment": environment_identity(), "ranks": rank_results}
        path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(f"MegaMoe Level1 evidence: {path}", flush=True)
