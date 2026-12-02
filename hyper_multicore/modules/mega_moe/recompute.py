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
from dataclasses import dataclass


@dataclass(frozen=True)
class MegaMoeRecomputeOptions:
    """Discard routed input/activation axes or shared activation axes until backward.

    Permute recompute repeats token expansion, Dispatch and input dual-axis quantization.
    Activation recompute repeats SwiGLU and quantization from retained FC1 output.
    Routed replay does not run FC1/FC2. Shared full replay rebuilds FC1 using the
    current forward weight axis. No replay retains a forward physical weight view.
    """
    permute: bool = False
    activation: bool = False
    shared_activation: bool = False
    shared_full: bool = False

    def __post_init__(self) -> None:
        options = (self.permute, self.activation, self.shared_activation, self.shared_full)
        if any(not isinstance(value, bool) for value in options):
            raise TypeError('MegaMoE recompute options must be booleans')
        if self.shared_full:
            object.__setattr__(self, 'shared_activation', True)
