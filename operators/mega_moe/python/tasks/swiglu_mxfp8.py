# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Fused SwiGLU / gradient + dual-axis MXFP8 quantization task binding."""
from dataclasses import dataclass
from hyper_multicore.tasks.quantization_mxfp8 import Mxfp8QuantFillConfig, MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK

@dataclass
class Mxfp8SwiGLUFillConfig(Mxfp8QuantFillConfig):
    def __post_init__(self):
        if self.kind not in (MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK):
            raise ValueError("Fused SwiGLU quantization requires a forward or backward task kind")
