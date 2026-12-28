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
"""Selective activation retention, independent of whole-module checkpointing."""
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class MegaMoeRecomputeOptions:
    """Discard routed input/activation axes or shared activation axes until backward.

    Permute recompute repeats token expansion, Dispatch and input column quantization.
    Activation recompute repeats SwiGLU and quantization from retained FC1 output.
    Routed replay does not run FC1/FC2. The shared mode selects retained activations
    (none), SwiGLU and quantization replay (activation), or shared FC1 and activation
    replay (full). Full uses the current forward weight axis. No replay retains a
    forward physical weight view. An omitted shared mode inherits the preset,
    falling back to "none". Explicit "none" always retains the shared activations.
    """
    permute: bool = False
    activation: bool = False
    shared: Literal["none", "activation", "full"] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.permute, bool) or not isinstance(self.activation, bool):
            raise TypeError("MegaMoE routed recompute options must be booleans")
        if self.shared not in (None, "none", "activation", "full"):
            raise ValueError("MegaMoE shared recompute must be none, activation, or full")

    def with_shared_default(self, mode: str, *, fused: bool) -> "MegaMoeRecomputeOptions":
        """Resolve shared replay once without overriding a caller's retention policy."""
        return replace(self, shared=mode if fused else "none") if self.shared is None else self
