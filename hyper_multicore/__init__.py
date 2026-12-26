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
"""Torch-only Multicore business APIs and generic diagnostic integration."""

from typing import TYPE_CHECKING, Any

from hyper_multicore._automatic import mark_process_terminating
from hyper_multicore.modules.mega_moe.numerics import (
    MegaMoeNumericsOptions, SiTUGLUParameters, SwiGLUParameters,
)
from hyper_multicore.modules.mega_moe.recompute import MegaMoeRecomputeOptions
from hyper_multicore.diagnostics import (
    MegaKernelDiagnostics, prepare_mega_kernel_diagnostics, validate_mega_kernel_diagnostic_contract,
)

if TYPE_CHECKING:
    from hyper_multicore.modules.mega_gate.module import MegaGate
    from hyper_multicore.modules.mega_mhc.module import MegaMhc
    from hyper_multicore.modules.mega_moe.module import MegaMoeExperts

__all__ = [
    "SiTUGLUParameters", "SwiGLUParameters",
    "MegaGate", "MegaMhc", "MegaMoeExperts", "MegaMoeNumericsOptions", "MegaMoeRecomputeOptions",
    "MegaKernelDiagnostics", "mark_process_terminating", "reset", "abort_local", "reinitialize",
    "prepare_mega_kernel_diagnostics", "validate_mega_kernel_diagnostic_contract",
]


def abort_local(*, recovery_id: int) -> None:
    """Retire MXFP8 MegaMoE locally, after externally isolating all old device and peer writes.

    Call on every participant in its original ACL context before restarting the device.
    The controller must collect all successes independently of the retired group.
    A new recovery requires a strictly increasing nonnegative integer id.
    """
    from hyper_multicore.modules.mega_moe.recovery import retire_root  # pylint: disable=import-outside-toplevel

    retire_root(recovery_id)


def reinitialize(*, recovery_id: int) -> None:
    """Rebuild locally retired MXFP8 MegaMoE collectively after device and HCCL recovery.

    Pass the matching abort_local id on the same ordered Root. Replay only after
    every domain succeeds. Any failure requires a process restart.
    """
    from hyper_multicore.modules.mega_moe.recovery import rebuild_root  # pylint: disable=import-outside-toplevel

    rebuild_root(recovery_id)


def reset(*, recovery_id: int) -> None:
    """Collectively recover MXFP8 MegaMoE after a device restart.

    Stop submissions and isolate all old local and peer writes first. The original
    devices, memory mappings and Root group must be usable. All members pass the
    same nonnegative recovery_id, increasing it for each new recovery. Repeating
    the last completed id collectively is a no-op. Old graphs cannot run backward.

    Raises:
        RuntimeError: Recovery failed. Do not replay on a failed Root.
    """
    from hyper_multicore.modules.mega_moe.recovery import reset_root  # pylint: disable=import-outside-toplevel

    reset_root(recovery_id)


def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    """Load optional multicore modules only when their API is requested."""
    if name == "MegaMhc":
        from hyper_multicore.modules.mega_mhc.module import (  # pylint: disable=import-outside-toplevel
            MegaMhc as value,
        )
    elif name == "MegaGate":
        from hyper_multicore.modules.mega_gate.module import (  # pylint: disable=import-outside-toplevel
            MegaGate as value,
        )
    elif name == "MegaMoeExperts":
        from hyper_multicore.modules.mega_moe.module import (  # pylint: disable=import-outside-toplevel
            MegaMoeExperts as value,
        )
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value
