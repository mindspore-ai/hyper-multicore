# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""PyTorch binding deployed next to libscale.so, independent of the build SDK."""
import ctypes
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch_npu  # pylint: disable=unused-import


@lru_cache(maxsize=1)
def _library():
    library = ctypes.CDLL(str(Path(__file__).resolve().with_name("libscale.so")))
    library.ScaleCapacity.argtypes = []
    library.ScaleCapacity.restype = ctypes.c_uint32
    for function in (library.ScaleForward, library.ScaleBackward):
        function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float]
        function.restype = ctypes.c_int
    return library


def capacity() -> int:
    """Return the maximum element count compiled into the deployed library."""
    return _library().ScaleCapacity()


def _launch(source: torch.Tensor, alpha: float, entry: str) -> torch.Tensor:
    """Validate before obtaining pointers and submit on the caller's NPU stream."""
    if source.device.type != "npu" or source.dtype != torch.float32 or source.layout != torch.strided:
        raise TypeError("Expected a dense FP32 NPU tensor")
    if source.numel() > capacity():
        raise ValueError("Input exceeds the compiled Scale capacity")
    with torch.npu.device(source.device):
        operand = source.contiguous()
        output = torch.empty_like(operand)
        if operand.numel():
            stream = torch.npu.current_stream()
            operand.record_stream(stream)
            launch = getattr(_library(), entry)
            if launch(stream.npu_stream, operand.data_ptr(), output.data_ptr(), operand.numel(), alpha):
                raise RuntimeError(f"{entry} rejected the supplied buffers")
        return output


class _Scale(torch.autograd.Function):  # pylint: disable=abstract-method
    """Save the constant factor only. The input is not needed for its derivative."""

    @staticmethod
    # pylint: disable-next=arguments-differ
    def forward(ctx: Any, x: torch.Tensor, alpha: float) -> torch.Tensor:
        """Compute alpha times the input on the current stream."""
        ctx.alpha = alpha
        return _launch(x, alpha, "ScaleForward")

    @staticmethod
    @torch.autograd.function.once_differentiable
    # pylint: disable-next=arguments-differ
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Return the input gradient, without an alpha gradient."""
        return _launch(dy, ctx.alpha, "ScaleBackward"), None


def scale(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Apply a constant FP32 factor to a tensor with first-order input gradients."""
    if isinstance(alpha, bool) or not isinstance(alpha, (float, int)):
        raise TypeError("alpha must be a scalar constant")
    return _Scale.apply(x, float(alpha))
