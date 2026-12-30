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
    "MegaKernelDiagnostics", "mark_process_terminating", "drain_local", "abort_local", "reinitialize",
    "prepare_mega_kernel_diagnostics", "validate_mega_kernel_diagnostic_contract",
]


def drain_local(*, recovery_id: int) -> None:
    """Close host admission and await natural completion of submitted MXFP8 work.

    Use the same strictly increasing nonnegative integer recovery_id on all
    participants. Return only after local drain. Peers may still be writing.
    All peers must finish matching calls. Collect every drain acknowledgement
    before stopping any participant. Missing peer submissions are unsupported.
    HYPER_MULTICORE_DRAIN_TIMEOUT_SEC sets a shared budget for admission closure,
    host calls, heap and lifecycle locks, validation and event queries.
    The default is 5 seconds. Invalid values raise ValueError before freeze.
    An expired budget raises TimeoutError at the next deadline check.
    Blocking driver calls cannot be preempted.
    Keep memory and mappings valid until all peers confirm STOP. This does not abort the
    device or prove isolation of faulty hardware. Any error requires process restart.
    """
    from hyper_multicore.modules.mega_moe.recovery import drain_root  # pylint: disable=import-outside-toplevel

    drain_root(recovery_id)


def abort_local(*, recovery_id: int) -> None:
    """Retire MXFP8 MegaMoE locally, after externally isolating all old device and peer writes.

    Call on every participant in its original ACL context before restarting the device.
    All pre-STOP host calls must have exited and returned their leases.
    The controller must collect all successes independently of the retired group.
    Only a duplicate call for the same retired generation awaiting reinitialization
    is idempotent. Never reuse old storage or a saved backward graph.
    """
    from hyper_multicore.modules.mega_moe.recovery import retire_root  # pylint: disable=import-outside-toplevel

    retire_root(recovery_id)


def reinitialize(*, recovery_id: int) -> None:
    """Rebuild locally retired MXFP8 MegaMoE collectively after device and HCCL recovery.

    Pass the matching abort_local id on the same ordered Root. Local admission
    reopens on success. Keep training paused until all domains succeed and the
    caller has restored training state. Any failure requires a process restart.
    """
    from hyper_multicore.modules.mega_moe.recovery import rebuild_root  # pylint: disable=import-outside-toplevel

    rebuild_root(recovery_id)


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
