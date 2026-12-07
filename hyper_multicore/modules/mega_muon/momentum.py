# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Pointwise legacy Muon momentum and Nesterov update."""
from functools import lru_cache
import math

import torch

from hyper_multicore._core_spec import get_device_core_spec
from hyper_multicore.torch import ops


@lru_cache(maxsize=16)
def _is_ascend910_9382(device):
    return torch.npu.get_device_name(device).lower() == "ascend910_9382"


def _vector_cores(first, second, *, aligned_strided_update=False):
    if (first.device.type == "npu" and _is_ascend910_9382(first.device)
            and 0 < first.numel() < 2**31 and first.numel() % 16 == 0
            and first.is_contiguous() and (second.is_contiguous() or aligned_strided_update)
            and all(x.data_ptr() % 32 == 0 for x in (first, second))):
        import torch_npu

        if all(torch_npu.get_npu_format(x) in (0, 2) for x in (first, second)):
            return min(48, get_device_core_spec(first.device.index).num_vector_cores)
    return 0


def _aligned_expert_rows(update):
    if update.ndim != 3 or update.stride(2) != 1 or update.stride(1) != update.size(2):
        return False
    span = update.size(1) * update.size(2)
    stride = update.stride(0)
    return span > 0 and span % 8192 == 0 and span <= stride < 2**31 and stride % 16 == 0


@torch.no_grad()
def muon_nesterov_step(grad: torch.Tensor, state: torch.Tensor, first: float, second: float,
                       *, out: torch.Tensor | None = None, grad_scale: float = 1.0) -> torch.Tensor:
    """Update an independent FP32 momentum buffer in place and return the BF16 NS input.

    For old momentum m and gradient g, store second*m + g and return
    BF16(first*(g + first*m) + g). Each FP32 multiply and addition in the
    buffer update rounds separately. Input gradient and state must be disjoint.
    Supply independent, contiguous BF16 storage in `out` to write directly into
    an existing dispatch buffer.
    `grad_scale` multiplies the input in FP32 before both recurrences without
    changing the gradient tensor.
    """
    if not math.isfinite(grad_scale):
        raise ValueError("grad_scale must be finite")
    if grad.shape != state.shape or grad.device != state.device or grad.dtype != torch.float32 or state.dtype != grad.dtype:
        raise ValueError("expected FP32 gradient and momentum with matching shape and device")
    if grad.numel() and grad.untyped_storage().data_ptr() == state.untyped_storage().data_ptr():
        raise ValueError("gradient and momentum must have independent storage")
    if out is not None and (out.shape != grad.shape or out.device != grad.device or out.dtype != torch.bfloat16
                            or not out.is_contiguous() or torch._C._is_alias_of(out, grad)
                            or torch._C._is_alias_of(out, state)):
        raise ValueError("expected independent, contiguous BF16 output with matching shape and device")
    cores = _vector_cores(grad, state)
    if cores:
        ops._load_native()
        if out is not None and out.data_ptr() % 32 == 0:
            import torch_npu

            native_out = getattr(torch.ops.hyper_multicore, "_muon_nesterov_out", None)
            if native_out is not None and torch_npu.get_npu_format(out) in (0, 2):
                native_out(grad, state, out, first, second, cores, grad_scale)
                return out
        update = torch.ops.hyper_multicore._muon_nesterov(grad, state, first, second, cores, grad_scale)
    else:
        if grad_scale != 1.0:
            grad = grad.mul(grad_scale)
        (update,) = torch._foreach_add([grad], [state], alpha=first)
        state.mul_(second).add_(grad)
        update = update.mul_(first).add_(grad).bfloat16()
    if out is not None:
        out.copy_(update)
        return out
    return update


@torch.no_grad()
def apply_muon_update_(param: torch.Tensor, update: torch.Tensor, scale: float, decay: float, alpha: float,
                       *, update_on_current_stream: bool = False, allow_strided_update: bool = False) -> None:
    """Scale the BF16 update and add it to the decayed FP32 parameter.

    Set update_on_current_stream only for a temporary allocated and consumed
    exclusively on the current NPU stream. The default retains external inputs.
    Set allow_strided_update to use the native A3 path for aligned expert rows
    when the native adapter provides it.
    """
    if (param.shape != update.shape or param.device != update.device
            or param.dtype != torch.float32 or update.dtype != torch.bfloat16):
        raise ValueError("expected matching FP32 parameter and BF16 update")
    if param.numel() and param.untyped_storage().data_ptr() == update.untyped_storage().data_ptr():
        raise ValueError("parameter and update must have independent storage")
    if not update.is_contiguous():
        if allow_strided_update and _aligned_expert_rows(update):
            cores = _vector_cores(param, update, aligned_strided_update=True)
            if cores:
                ops._load_native()
                native = getattr(torch.ops.hyper_multicore, "_apply_muon_strided_update_", None)
                if native is not None:
                    native(param, update, scale, decay, alpha, cores, update_on_current_stream)
                    return
        if update.device.type == "npu" and not update_on_current_stream:
            update.record_stream(torch.npu.current_stream(update.device))
        update = update.contiguous()
        update_on_current_stream = True
    cores = _vector_cores(param, update)
    if cores:
        ops._load_native()
        torch.ops.hyper_multicore._apply_muon_update_(param, update, scale, decay, alpha, cores, update_on_current_stream)
    else:
        torch._foreach_mul_([param], decay)
        torch._foreach_add_([param], [update * scale], alpha=alpha)
