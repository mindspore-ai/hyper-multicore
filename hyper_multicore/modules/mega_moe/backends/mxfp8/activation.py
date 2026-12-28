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
"""Prepare the activation parameters shared by MXFP8 forward, backward and replay."""

from hyper_multicore.modules.mega_moe.numerics import SiTUGLUParameters, SwiGLUParameters
from hyper_multicore.tasks.quantization_mxfp8 import MxActivation


def prepare_activation(
    parameters: SwiGLUParameters | SiTUGLUParameters, *, shared: bool = False,
) -> MxActivation:
    """Validate the GroupQuant contract and encode disabled bounds as zero."""
    if isinstance(parameters, SiTUGLUParameters):
        if shared:
            raise ValueError("MXFP8 SiTUGLU does not support fused shared experts")
        parameters.validate_bf16()
        return MxActivation(beta=parameters.beta, linear_beta=max(0.0, parameters.linear_beta))
    if not isinstance(parameters, SwiGLUParameters):
        raise ValueError("MXFP8 requires SwiGLU or SiTUGLU")
    if parameters.clamp_limit is not None and parameters.clamp_after_silu:
        raise ValueError("MXFP8 SwiGLU supports clamp only before SiLU")
    return MxActivation(clamp_limit=parameters.clamp_limit or 0.0)
