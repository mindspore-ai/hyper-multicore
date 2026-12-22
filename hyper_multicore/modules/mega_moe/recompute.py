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
from typing import Literal


@dataclass(frozen=True)
class MegaMoeRecomputeOptions:
    """Discard routed input/activation axes or shared activation axes until backward.

    Routed experts can replay the input permutation and Dispatch, the
    activation from retained FC1 output, or both. Replay preserves the forward
    route and does not rerun the routed FC1 or FC2. MXFP8 also regenerates
    the corresponding quantized axes.

    For a fused MXFP8 shared expert, retain activations ("none"), recompute
    SwiGLU and quantization ("activation"), or recompute FC1 and activation
    ("full"). Full replay requires the current forward FC1 weight axis.
    """
    permute: bool = False
    activation: bool = False
    shared: Literal["none", "activation", "full"] = "none"

    def __post_init__(self) -> None:
        if not isinstance(self.permute, bool) or not isinstance(self.activation, bool):
            raise TypeError("MegaMoE routed recompute options must be booleans")
        if self.shared not in ("none", "activation", "full"):
            raise ValueError("MegaMoE shared recompute must be none, activation, or full")
