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
"""Product operation identifiers and compatibility exports for graph callers."""
from enum import Enum

from hyper_multicore._wire import legacy_enum
from hyper_multicore.scheduler._core.graph import ComputeGraph, OperatorNode, SplitSpec, TensorEffect, TensorSpec

__all__ = ["ComputeGraph", "OperatorNode", "OpType", "SplitSpec", "TensorEffect", "TensorSpec"]


OpType = legacy_enum(Enum, "OpType", "OP", {
    "ALLTOALL": "alltoall",
    "BARRIER": "barrier",
    "AIV_PIPELINE": "aiv_pipeline",
    "GMM": "gmm",
    "BMM": "bmm",
    "REDUCE": "reduce",
    "QUANTIZE": "quantize",
    "SWIGLU_QUANT": "swiglu_quant",
    "SWIGLU_GRAD_QUANT": "swiglu_grad_quant",
    "SWIGLU": "swiglu",
    "SWIGLU_GRAD": "swiglu_grad",
    "SITU_GLU": "situ_glu",
    "SITU_GLU_GRAD": "situ_glu_grad",
}, trailing={"RMS_NORM": "rms_norm"})
