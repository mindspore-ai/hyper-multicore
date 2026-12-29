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
"""Zero-error (0-ULP Token Bit-Exact) Incremental Chunk-Cache Pool & Engine for MegaKda."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from hyper_multicore.modules.mega_kda.module import (
    MegaKda,
    _ensure_zero_offset_contiguous,
    _kernel_norm_weight,
    _require_arch22,
)
from hyper_multicore.modules.mega_kda.resources import normalize_device
from hyper_multicore.torch.ops import mega_kda_decode

CHUNK_CACHE_FLOATS = 57344  # 224 KB per (slot, head) incremental chunk-replay state


class KdaChunkReplayPool:
    """Pinned head-major state & incremental chunk-cache pool for batched zero-error KDA decode.

    Memory per slot (H=32, d=128):
      - h_pool:      [max_slots, H, 128, 128] FP32   (2.00 MB) -- exact 64-chunk boundary H_ckpt
      - tail_qkv:    [max_slots, H, 3, 67, 128] BF16 (1.65 MB) -- [0..2]=rolling 3-row raw conv window,
                                                                  [3..66]=cached post-conv/norm q/k/v
      - chunk_cache: [max_slots, H, 57344] FP32      (7.00 MB) -- exact incremental chunk state
    """

    def __init__(
        self,
        max_slots: int,
        num_heads: int,
        head_dim: int = 128,
        chunk_size: int = 64,
        *,
        device: torch.device | str = "npu",
    ) -> None:
        """Allocate pinned decode state tensors for max_slots concurrent requests.

        Args:
            max_slots: Maximum number of concurrent request slots.
            num_heads: Number of attention heads (must be positive and even).
            head_dim: Head dimension (must be 128).
            chunk_size: Recurrence chunk length (must be 64).
            device: Target device for the state pool.
        """
        if max_slots <= 0:
            raise ValueError(f"max_slots must be positive, got {max_slots}")
        if num_heads <= 0 or num_heads % 2 != 0:
            raise ValueError(f"num_heads must be positive and even, got {num_heads}")
        if head_dim != 128 or chunk_size != 64:
            raise ValueError(f"Only head_dim=128, chunk_size=64 supported, got {head_dim}, {chunk_size}")
        self.max_slots = int(max_slots)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.chunk_size = int(chunk_size)
        self.device = normalize_device(device)

        with torch.inference_mode(False):
            self.h_pool = torch.zeros(
                (self.max_slots, self.num_heads, self.head_dim, self.head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            self.tail_qkv = torch.zeros(
                (self.max_slots, self.num_heads, 3, 3 + self.chunk_size, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.chunk_cache = torch.zeros(
                (self.max_slots, self.num_heads, CHUNK_CACHE_FLOATS),
                dtype=torch.float32,
                device=self.device,
            )
        self.chunk_pos_cpu: list[int] = [0] * self.max_slots
        self._dirty_slots: set[int] = set()

    def _validate_slot_id(self, slot_id: int) -> int:
        """Validate slot_id is within [0, max_slots)."""
        slot = int(slot_id)
        if not 0 <= slot < self.max_slots:
            raise IndexError(f"slot_id {slot} out of range [0, {self.max_slots})")
        return slot

    def reset_slot(self, slot_id: int) -> None:
        """Reset one request slot to zero initial state.

        Args:
            slot_id: Slot index in [0, max_slots).
        """
        slot = self._validate_slot_id(slot_id)
        self.h_pool[slot].zero_()
        self.tail_qkv[slot].zero_()
        self.chunk_cache[slot].zero_()
        self.chunk_pos_cpu[slot] = 0
        self._dirty_slots.discard(slot)

    def set_chunk_pos(self, slot_id: int, pos: int) -> None:
        """Set the intra-chunk token position modulo chunk_size for one slot.

        Args:
            slot_id: Slot index in [0, max_slots).
            pos: Non-negative token position.
        """
        slot = self._validate_slot_id(slot_id)
        if pos < 0:
            raise ValueError(f"chunk_pos must be non-negative, got {pos}")
        self.chunk_pos_cpu[slot] = int(pos) % self.chunk_size
        self._dirty_slots.discard(slot)

    def get_chunk_pos(self, slot_id: int) -> int:
        """Return the current intra-chunk token position for one slot.

        Args:
            slot_id: Slot index in [0, max_slots).

        Returns:
            Current intra-chunk offset in [0, chunk_size).
        """
        return self.chunk_pos_cpu[self._validate_slot_id(slot_id)]

    def mark_chunk_pos_dirty(self, slot_ids: Sequence[int] | None = None) -> None:
        """Mark CPU chunk positions stale for specified slots (or all slots when omitted)."""
        if slot_ids is None:
            self._dirty_slots.update(range(self.max_slots))
            return
        for slot_id in slot_ids:
            self._dirty_slots.add(self._validate_slot_id(slot_id))

    def is_slot_dirty(self, slot_id: int) -> bool:
        """Return whether one slot has unsynced device-side chunk_pos mutations."""
        return self._validate_slot_id(slot_id) in self._dirty_slots

    def assert_slots_clean(self, slots: Sequence[int]) -> None:
        """Raise RuntimeError if any requested slot has unsynced device-side chunk_pos mutations."""
        dirty = [slot for slot in slots if self.is_slot_dirty(slot)]
        if dirty:
            raise RuntimeError(
                f"pool.chunk_pos_cpu for slots {dirty} is out of sync after decode_step_device(); "
                "call pool.sync_chunk_pos_from_device(...) before decode_step()"
            )

    @property
    def chunk_pos_dirty(self) -> bool:
        """Return whether any slot has unsynced device-side chunk_pos mutations."""
        return bool(self._dirty_slots)

    def sync_chunk_pos_from_device(
        self,
        slot_indices: Sequence[int] | torch.Tensor,
        chunk_pos: Sequence[int] | torch.Tensor,
    ) -> None:
        """Synchronize CPU chunk cursors for the specified slots and clear their dirty flags.

        Args:
            slot_indices: Slot indices updated on device.
            chunk_pos: Updated intra-chunk positions for those slots.
        """
        slots = (
            [int(v) for v in slot_indices.detach().to("cpu").reshape(-1).tolist()]
            if isinstance(slot_indices, torch.Tensor)
            else [int(v) for v in slot_indices]
        )
        positions = (
            [int(v) for v in chunk_pos.detach().to("cpu").reshape(-1).tolist()]
            if isinstance(chunk_pos, torch.Tensor)
            else [int(v) for v in chunk_pos]
        )
        if len(slots) != len(positions):
            raise ValueError(f"slot_indices length ({len(slots)}) must match chunk_pos length ({len(positions)})")
        for slot, pos in zip(slots, positions):
            self.set_chunk_pos(slot, pos)


class KdaChunkReplayEngine:
    """Zero-error (0-ULP Token Bit-Exact) Prefill + Batched Incremental Decode engine for one MegaKda core."""

    def __init__(
        self,
        module: MegaKda,
        pool: KdaChunkReplayPool | None = None,
        *,
        max_slots: int | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        """Bind a MegaKda core to an existing or newly allocated KdaChunkReplayPool.

        Args:
            module: MegaKda core whose conv/gate/norm weights are used for prefill and decode.
            pool: Optional pre-allocated KdaChunkReplayPool.
            max_slots: Slot capacity when allocating a pool automatically (required if pool is None).
            device: Optional device override when allocating a pool automatically.
        """
        if module.backend != "native":
            raise ValueError("Chunk replay requires the native MegaKda backend")
        if module.cp_size != 1:
            raise ValueError(f"KdaChunkReplayEngine requires module.cp_size == 1, got {module.cp_size}")
        self.module = module
        if pool is None:
            if max_slots is None:
                raise ValueError("Provide either pool or max_slots when constructing KdaChunkReplayEngine")
            pool_device = device if device is not None else module.q_conv1d_weight.device
            pool = KdaChunkReplayPool(
                max_slots=max_slots,
                num_heads=module.num_heads,
                head_dim=module.head_dim,
                chunk_size=module.chunk_size,
                device=pool_device,
            )
        self.pool = pool
        if module.num_heads != pool.num_heads or module.head_dim != pool.head_dim:
            raise ValueError("MegaKda module and KdaChunkReplayPool shape mismatch")

    def _decode_kernel_weights(self) -> tuple[torch.Tensor, ...]:
        """Prepare contiguous 2D conv weights and FP32 gate/norm tensors for mega_kda_decode."""
        return (
            _ensure_zero_offset_contiguous(self.module.q_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.module.k_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.module.v_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.module.A_log),
            _ensure_zero_offset_contiguous(self.module.dt_bias),
            _kernel_norm_weight(self.module.o_norm_weight),
        )

    def _run_decode_core(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
        slot_indices: torch.Tensor,
        chunk_pos: torch.Tensor,
        token_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Launch mega_kda_decode and return normalized gated attention output [T_total, H*d]."""
        w_cq, w_ck, w_cv, a_log, dt_bias, o_nw = self._decode_kernel_weights()
        has_lb = self.module.gate_lower_bound is not None
        lb = self.module.gate_lower_bound if has_lb else -5.0
        return mega_kda_decode(
            q, k, v, g, beta, g_out,
            w_cq, w_ck, w_cv, a_log, dt_bias, o_nw,
            self.pool.h_pool, self.pool.tail_qkv, self.pool.chunk_cache,
            slot_indices, chunk_pos, token_offsets,
            num_heads=self.module.num_heads,
            head_dim=self.module.head_dim,
            has_lower_bound=has_lb,
            lower_bound=lb,
            norm_eps=self.module.rms_norm_eps,
            scale=self.module.scale,
        )

    def _normalize_prefill_slots(self, slot_id: int | Sequence[int] | torch.Tensor, batch_size: int) -> list[int]:
        """Validate and normalize prefill slot identifiers."""
        if isinstance(slot_id, torch.Tensor):
            slots = [int(v) for v in slot_id.detach().to("cpu").reshape(-1).tolist()]
        elif isinstance(slot_id, Sequence) and not isinstance(slot_id, (str, bytes)):
            slots = [int(v) for v in slot_id]
        else:
            slots = [int(slot_id)]
        if len(slots) != batch_size:
            raise ValueError(f"Expected {batch_size} slot_id(s) for B={batch_size}, got {len(slots)}")
        if len(set(slots)) != len(slots):
            raise ValueError(f"Duplicate slot_ids in batched prefill: {slots}")
        for slot in slots:
            if not 0 <= slot < self.pool.max_slots:
                raise IndexError(f"slot_id {slot} out of range [0, {self.pool.max_slots})")
        return slots

    def _populate_slot_from_ckpt(self, slot: int, h_ckpt: torch.Tensor, conv_ckpt: torch.Tensor) -> None:
        """Copy exact 64-chunk boundary state and rolling 3-token conv tail into a pool slot."""
        num_heads, head_dim = self.module.num_heads, self.module.head_dim
        self.pool.h_pool[slot].copy_(h_ckpt)
        self.pool.tail_qkv[slot].zero_()
        self.pool.chunk_cache[slot].zero_()
        self.pool.tail_qkv[slot, :, :, :3, :].copy_(
            conv_ckpt.view(3, 3, num_heads, head_dim).permute(2, 0, 1, 3)
        )
        self.pool.set_chunk_pos(slot, 0)

    @torch.no_grad()
    def _prefill_batched(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
        slots: list[int],
    ) -> torch.Tensor:
        """Prefill fixed-length B>1 prompts with per-slot state commit."""
        bsz, prompt_len, proj_dim = q.shape
        chunk_size = self.pool.chunk_size
        num_heads = self.module.num_heads
        dev = q.device

        if prompt_len == 0:
            for slot in slots:
                self.pool.reset_slot(slot)
            return q.new_empty(q.shape)

        if prompt_len < chunk_size:
            for slot in slots:
                self.pool.reset_slot(slot)
            offsets = [b * prompt_len for b in range(bsz + 1)]
            out_2d = self.decode_step(
                q.contiguous().view(bsz * prompt_len, proj_dim),
                k.contiguous().view(bsz * prompt_len, proj_dim),
                v.contiguous().view(bsz * prompt_len, proj_dim),
                g.contiguous().view(bsz * prompt_len, proj_dim),
                beta.contiguous().view(bsz * prompt_len, num_heads),
                g_out.contiguous().view(bsz * prompt_len, proj_dim),
                slots,
                token_offsets=offsets,
            )
            return out_2d.view(bsz, prompt_len, proj_dim)

        full_chunks = prompt_len // chunk_size
        full_len = full_chunks * chunk_size
        rem = prompt_len % chunk_size

        o_norm_full = torch.empty((bsz, full_len, proj_dim), device=dev, dtype=q.dtype)
        for b_idx, slot in enumerate(slots):
            o_b, h_ckpt, conv_ckpt = self.module._run_cp1_stateful_core(  # pylint: disable=protected-access
                _ensure_zero_offset_contiguous(q[b_idx, :full_len]),
                _ensure_zero_offset_contiguous(k[b_idx, :full_len]),
                _ensure_zero_offset_contiguous(v[b_idx, :full_len]),
                _ensure_zero_offset_contiguous(g[b_idx, :full_len]),
                _ensure_zero_offset_contiguous(beta[b_idx, :full_len]),
                _ensure_zero_offset_contiguous(g_out[b_idx, :full_len]),
                return_final_state=True,
                ckpt_chunk_idx=full_chunks - 1,
            )
            assert h_ckpt is not None and conv_ckpt is not None
            o_norm_full[b_idx].copy_(o_b.squeeze(0))
            self._populate_slot_from_ckpt(slot, h_ckpt, conv_ckpt)

        if rem == 0:
            return o_norm_full

        slot_t = torch.tensor(slots, dtype=torch.int32, device=dev)
        pos_t = torch.zeros((bsz,), dtype=torch.int32, device=dev)
        off_t = torch.tensor([b * rem for b in range(bsz + 1)], dtype=torch.int32, device=dev)
        out_tail = self._run_decode_core(
            _ensure_zero_offset_contiguous(q[:, full_len:prompt_len, :].reshape(bsz * rem, proj_dim)),
            _ensure_zero_offset_contiguous(k[:, full_len:prompt_len, :].reshape(bsz * rem, proj_dim)),
            _ensure_zero_offset_contiguous(v[:, full_len:prompt_len, :].reshape(bsz * rem, proj_dim)),
            _ensure_zero_offset_contiguous(g[:, full_len:prompt_len, :].reshape(bsz * rem, proj_dim)),
            _ensure_zero_offset_contiguous(beta[:, full_len:prompt_len, :].reshape(bsz * rem, num_heads)),
            _ensure_zero_offset_contiguous(g_out[:, full_len:prompt_len, :].reshape(bsz * rem, proj_dim)),
            slot_t, pos_t, off_t,
        ).view(bsz, rem, proj_dim)
        for slot in slots:
            self.pool.set_chunk_pos(slot, rem)
        return torch.cat([o_norm_full, out_tail], dim=1)

    @torch.no_grad()
    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
        slot_id: int | Sequence[int] | torch.Tensor,
    ) -> torch.Tensor:
        """Prefill fixed-length prompt(s) of arbitrary length (L_p >= 0) and initialize pool slot(s).

        Args:
            q: Pre-projected queries [L_p, H*d] or [B, L_p, H*d].
            k: Pre-projected keys [L_p, H*d] or [B, L_p, H*d].
            v: Pre-projected values [L_p, H*d] or [B, L_p, H*d].
            g: Pre-projected decay gate logits [L_p, H*d] or [B, L_p, H*d].
            beta: Pre-projected beta logits [L_p, H] or [B, L_p, H].
            g_out: Pre-projected output gate logits [L_p, H*d] or [B, L_p, H*d].
            slot_id: Target slot index (int for B=1) or sequence/tensor of B distinct slot indices.

        Returns:
            Normalized gated output matching q shape ([L_p, H*d] or [B, L_p, H*d]).
        """
        self._validate_decode_inputs(q, k, v, g, beta, g_out)
        was_3d = q.dim() == 3
        if was_3d:
            bsz = q.shape[0]
            if bsz < 1:
                raise ValueError(f"prefill expects B >= 1, got {tuple(q.shape)}")
            if bsz > 1:
                slots = self._normalize_prefill_slots(slot_id, bsz)
                return self._prefill_batched(q, k, v, g, beta, g_out, slots)
            q2d, k2d, v2d = q.squeeze(0).contiguous(), k.squeeze(0).contiguous(), v.squeeze(0).contiguous()
            g2d = g.squeeze(0).contiguous()
            beta2d = beta.squeeze(0).contiguous()
            g_out2d = g_out.squeeze(0).contiguous()
        else:
            q2d, k2d, v2d = q.contiguous(), k.contiguous(), v.contiguous()
            g2d, beta2d, g_out2d = g.contiguous(), beta.contiguous(), g_out.contiguous()

        prompt_len = q2d.shape[0]
        chunk_size = self.pool.chunk_size
        slot = self._normalize_prefill_slots(slot_id, 1)[0]

        if prompt_len == 0:
            self.pool.reset_slot(slot)
            return q.new_empty(q.shape)

        if prompt_len < chunk_size:
            self.pool.reset_slot(slot)
            out_2d = self.decode_step(
                q2d, k2d, v2d, g2d, beta2d, g_out2d, [slot], token_offsets=[0, prompt_len],
            )
            return out_2d.unsqueeze(0) if was_3d else out_2d

        full_chunks = prompt_len // chunk_size
        full_len = full_chunks * chunk_size
        rem = prompt_len % chunk_size

        o_full_3d, h_ckpt, conv_ckpt = self.module._run_cp1_stateful_core(  # pylint: disable=protected-access
            _ensure_zero_offset_contiguous(q2d[:full_len]),
            _ensure_zero_offset_contiguous(k2d[:full_len]),
            _ensure_zero_offset_contiguous(v2d[:full_len]),
            _ensure_zero_offset_contiguous(g2d[:full_len]),
            _ensure_zero_offset_contiguous(beta2d[:full_len]),
            _ensure_zero_offset_contiguous(g_out2d[:full_len]),
            return_final_state=True,
            ckpt_chunk_idx=full_chunks - 1,
        )
        assert h_ckpt is not None and conv_ckpt is not None
        out_full = o_full_3d.squeeze(0)
        self._populate_slot_from_ckpt(slot, h_ckpt, conv_ckpt)

        if rem == 0:
            return out_full.unsqueeze(0) if was_3d else out_full

        dev = q2d.device
        slot_t = torch.tensor([slot], dtype=torch.int32, device=dev)
        pos_t = torch.tensor([0], dtype=torch.int32, device=dev)
        off_t = torch.tensor([0, rem], dtype=torch.int32, device=dev)
        out_tail = self._run_decode_core(
            _ensure_zero_offset_contiguous(q2d[full_len:prompt_len]),
            _ensure_zero_offset_contiguous(k2d[full_len:prompt_len]),
            _ensure_zero_offset_contiguous(v2d[full_len:prompt_len]),
            _ensure_zero_offset_contiguous(g2d[full_len:prompt_len]),
            _ensure_zero_offset_contiguous(beta2d[full_len:prompt_len]),
            _ensure_zero_offset_contiguous(g_out2d[full_len:prompt_len]),
            slot_t, pos_t, off_t,
        )
        self.pool.set_chunk_pos(slot, rem)
        out_2d = torch.cat([out_full, out_tail], dim=0)
        return out_2d.unsqueeze(0) if was_3d else out_2d

    @staticmethod
    def _validate_decode_meta_tensors(
        pool_dev: torch.device,
        slot_indices: torch.Tensor,
        chunk_pos: torch.Tensor,
        token_offsets: torch.Tensor,
    ) -> None:
        """Validate 1D int32 contiguous zero-offset decode metadata tensors on pool_dev."""
        if slot_indices.ndim != 1 or slot_indices.numel() == 0:
            raise ValueError(f"slot_indices must be non-empty 1D tensor, got shape {tuple(slot_indices.shape)}")
        bsz = slot_indices.shape[0]
        if chunk_pos.ndim != 1 or chunk_pos.shape[0] != bsz:
            raise ValueError(f"chunk_pos shape {tuple(chunk_pos.shape)} must match slot_indices ({bsz},)")
        if token_offsets.ndim != 1 or token_offsets.shape[0] != bsz + 1:
            raise ValueError(f"token_offsets shape {tuple(token_offsets.shape)} must be ({bsz + 1},)")
        for name, meta in (
            ("slot_indices", slot_indices),
            ("chunk_pos", chunk_pos),
            ("token_offsets", token_offsets),
        ):
            if meta.dtype != torch.int32:
                raise TypeError(f"{name} must have dtype torch.int32, got {meta.dtype}")
            if meta.device != pool_dev:
                raise RuntimeError(f"{name} device {meta.device} does not match pool device {pool_dev}")
            if not meta.is_contiguous() or meta.storage_offset() != 0:
                raise ValueError(f"{name} must be contiguous with storage_offset() == 0")

    def _validate_decode_inputs(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
    ) -> None:
        """Validate decode pre-projected tensors' shapes, dtypes, device match, and arch22."""
        if q.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D inputs, got shape {tuple(q.shape)}")
        lead_shape = q.shape[:-1]
        pool_dev = self.pool.device
        mod_dev = self.module.q_conv1d_weight.device
        if mod_dev != pool_dev:
            raise RuntimeError(f"Device mismatch: pool={pool_dev}, module={mod_dev}")
        expected = (
            ("q", q, self.module.proj_dim),
            ("k", k, self.module.proj_dim),
            ("v", v, self.module.proj_dim),
            ("g", g, self.module.proj_dim),
            ("beta", beta, self.module.num_heads),
            ("g_out", g_out, self.module.proj_dim),
        )
        for name, tensor, last_dim in expected:
            if tensor.device != pool_dev:
                raise RuntimeError(f"Device mismatch: {name}={tensor.device}, pool={pool_dev}")
            if tensor.dtype != torch.bfloat16:
                raise TypeError(f"MegaKda decode requires bfloat16 {name}, got {tensor.dtype}")
            if tensor.shape[:-1] != lead_shape or tensor.shape[-1] != last_dim:
                raise ValueError(
                    f"Expected {name} shape {(*lead_shape, last_dim)}, got {tuple(tensor.shape)}"
                )
        _require_arch22(q.device)

    def _run_decode_step_device(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
        slot_indices: torch.Tensor,
        chunk_pos: torch.Tensor,
        token_offsets: torch.Tensor,
        *,
        mark_dirty: bool,
        validate_meta: bool = True,
    ) -> torch.Tensor:
        """Internal device-tensor decode helper."""
        if validate_meta:
            self._validate_decode_inputs(q, k, v, g, beta, g_out)
            self._validate_decode_meta_tensors(self.pool.device, slot_indices, chunk_pos, token_offsets)
        proj_dim = self.module.proj_dim
        num_heads = self.module.num_heads
        out = self._run_decode_core(
            _ensure_zero_offset_contiguous(q.reshape(-1, proj_dim)),
            _ensure_zero_offset_contiguous(k.reshape(-1, proj_dim)),
            _ensure_zero_offset_contiguous(v.reshape(-1, proj_dim)),
            _ensure_zero_offset_contiguous(g.reshape(-1, proj_dim)),
            _ensure_zero_offset_contiguous(beta.reshape(-1, num_heads)),
            _ensure_zero_offset_contiguous(g_out.reshape(-1, proj_dim)),
            slot_indices, chunk_pos, token_offsets,
        )
        if mark_dirty:
            self.pool.mark_chunk_pos_dirty()
        return out

    @torch.no_grad()
    def decode_step_device(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
        slot_indices: torch.Tensor,
        chunk_pos: torch.Tensor,
        token_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync device-tensor fast path for batched decode (all requests satisfy r0 + m <= 64).

        On-device kernel validation checks slot bounds, slot uniqueness across the batch,
        full ``token_offsets`` coverage (``token_offsets[0] == 0`` and ``token_offsets[B] == T_total``),
        and per-request ``r0 + m <= 64`` before any state write, trapping on invalid metadata without
        host synchronization.

        Args:
            q: Pre-projected queries [T_total, H*d] or [B, m, H*d].
            k: Pre-projected keys [T_total, H*d] or [B, m, H*d].
            v: Pre-projected values [T_total, H*d] or [B, m, H*d].
            g: Pre-projected decay gate logits [T_total, H*d] or [B, m, H*d].
            beta: Pre-projected beta logits [T_total, H] or [B, m, H].
            g_out: Pre-projected output gate logits [T_total, H*d] or [B, m, H*d].
            slot_indices: 1D int32 tensor [B] of distinct target slots in ``[0, max_slots)``.
            chunk_pos: 1D int32 tensor [B] of intra-chunk positions in ``[0, 64)``.
            token_offsets: 1D int32 tensor [B+1] of packed token boundaries covering ``[0, T_total]``.

        Returns:
            Decoded normalized gated output tensor [T_total, H*d].
        """
        return self._run_decode_step_device(
            q, k, v, g, beta, g_out, slot_indices, chunk_pos, token_offsets, mark_dirty=True,
        )

    def _validate_decode_batch(
        self,
        slot_indices: Sequence[int],
        token_offsets: Sequence[int] | None,
        total_tokens: int,
    ) -> tuple[list[int], list[int], list[int]]:
        """Validate slot bounds, uniqueness, monotonic offsets, and positive token counts."""
        slots = [int(s) for s in slot_indices]
        bsz = len(slots)
        if bsz == 0:
            raise ValueError("decode_step requires at least one slot index")
        if len(set(slots)) != bsz:
            raise ValueError(f"Duplicate slot_indices in decode_step: {slots}")
        for slot in slots:
            if not 0 <= slot < self.pool.max_slots:
                raise IndexError(f"slot_id {slot} out of range [0, {self.pool.max_slots})")

        if token_offsets is None:
            if total_tokens != bsz:
                raise ValueError(f"Expected T_total==B ({bsz}) when token_offsets is None, got {total_tokens}")
            offsets = list(range(bsz + 1))
        else:
            offsets = [int(v) for v in token_offsets]
            if len(offsets) != bsz + 1 or offsets[0] != 0 or offsets[-1] != total_tokens:
                raise ValueError(f"Invalid token_offsets {offsets} for B={bsz}, T_total={total_tokens}")

        counts = [offsets[b + 1] - offsets[b] for b in range(bsz)]
        for b_idx, cnt in enumerate(counts):
            if cnt <= 0:
                raise ValueError(
                    f"Each request in decode_step must have m >= 1 tokens, got m={cnt} for batch item {b_idx}"
                )
        return slots, offsets, counts

    def _decode_cross_boundary(
        self,
        q_all: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        g_all: torch.Tensor,
        beta_all: torch.Tensor,
        g_out_all: torch.Tensor,
        slots: list[int],
        offsets: list[int],
        counts: list[int],
    ) -> torch.Tensor:
        """Peel cross-boundary MTP decode batches into chunk-aligned rounds with post-call pos updates."""
        o_norm_all = torch.empty_like(q_all)
        w_cq, w_ck, w_cv, a_log, dt_bias, o_nw = self._decode_kernel_weights()
        has_lb = self.module.gate_lower_bound is not None
        lb = self.module.gate_lower_bound if has_lb else -5.0

        bsz = len(slots)
        chunk_size = self.pool.chunk_size
        cur_off = [offsets[b] for b in range(bsz)]
        rem = list(counts)
        dev = q_all.device

        while any(v > 0 for v in rem):
            active_b = [b for b in range(bsz) if rem[b] > 0]
            sub_slots, sub_pos, sub_next_pos = [], [], []
            sub_off = [0]
            idx_list: list[int] = []
            for b_idx in active_b:
                slot = slots[b_idx]
                r0 = self.pool.get_chunk_pos(slot)
                take = min(rem[b_idx], chunk_size - r0)
                sub_slots.append(slot)
                sub_pos.append(r0)
                sub_next_pos.append(r0 + take)
                idx_list.extend(range(cur_off[b_idx], cur_off[b_idx] + take))
                cur_off[b_idx] += take
                rem[b_idx] -= take
                sub_off.append(len(idx_list))

            idx_t = torch.tensor(idx_list, dtype=torch.long, device=dev)
            slot_t = torch.tensor(sub_slots, dtype=torch.int32, device=dev)
            pos_t = torch.tensor(sub_pos, dtype=torch.int32, device=dev)
            off_t = torch.tensor(sub_off, dtype=torch.int32, device=dev)

            o_sub = mega_kda_decode(
                q_all[idx_t].contiguous(),
                k_all[idx_t].contiguous(),
                v_all[idx_t].contiguous(),
                g_all[idx_t].contiguous(),
                beta_all[idx_t].contiguous(),
                g_out_all[idx_t].contiguous(),
                w_cq, w_ck, w_cv, a_log, dt_bias, o_nw,
                self.pool.h_pool, self.pool.tail_qkv, self.pool.chunk_cache,
                slot_t, pos_t, off_t,
                num_heads=self.module.num_heads,
                head_dim=self.module.head_dim,
                has_lower_bound=has_lb,
                lower_bound=lb,
                norm_eps=self.module.rms_norm_eps,
                scale=self.module.scale,
            )
            o_norm_all[idx_t] = o_sub
            for slot, next_pos in zip(sub_slots, sub_next_pos):
                self.pool.set_chunk_pos(slot, next_pos)

        return o_norm_all

    @torch.no_grad()
    def decode_step(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
        slot_indices: Sequence[int] | None = None,
        *,
        slot_ids: Sequence[int] | None = None,
        token_offsets: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """High-level batched decode step (m=1 or MTP m>=1, automatically handling chunk-64 crossings).

        Args:
            q: Pre-projected queries [T_total, H*d] or [B, m, H*d].
            k: Pre-projected keys [T_total, H*d] or [B, m, H*d].
            v: Pre-projected values [T_total, H*d] or [B, m, H*d].
            g: Pre-projected decay gate logits [T_total, H*d] or [B, m, H*d].
            beta: Pre-projected beta logits [T_total, H] or [B, m, H].
            g_out: Pre-projected output gate logits [T_total, H*d] or [B, m, H*d].
            slot_indices: Sequence of B distinct slot indices in [0, max_slots).
            slot_ids: Optional keyword alias for slot_indices.
            token_offsets: Optional B+1 cumulative token offsets for ragged MTP batches.

        Returns:
            Decoded normalized gated output ([B, m, H*d] if 3D without token_offsets, else [T_total, H*d]).
        """
        if slot_indices is None:
            if slot_ids is None:
                raise ValueError("decode_step requires slot_indices (or slot_ids)")
            slot_indices = slot_ids
        elif slot_ids is not None:
            raise ValueError("Pass either slot_indices or slot_ids, not both")

        self._validate_decode_inputs(q, k, v, g, beta, g_out)
        out_3d_shape: tuple[int, int, int] | None = None
        if q.dim() == 3:
            b_in, m_in, proj_dim = q.shape
            num_heads = self.module.num_heads
            q2d = q.contiguous().reshape(b_in * m_in, proj_dim)
            k2d = k.contiguous().reshape(b_in * m_in, proj_dim)
            v2d = v.contiguous().reshape(b_in * m_in, proj_dim)
            g2d = g.contiguous().reshape(b_in * m_in, proj_dim)
            beta2d = beta.contiguous().reshape(b_in * m_in, num_heads)
            g_out2d = g_out.contiguous().reshape(b_in * m_in, proj_dim)
            if token_offsets is None:
                out_3d_shape = (b_in, m_in, proj_dim)
                if m_in != 1:
                    token_offsets = [i * m_in for i in range(b_in + 1)]
        else:
            q2d, k2d, v2d = q.contiguous(), k.contiguous(), v.contiguous()
            g2d, beta2d, g_out2d = g.contiguous(), beta.contiguous(), g_out.contiguous()

        slots, offsets, counts = self._validate_decode_batch(slot_indices, token_offsets, q2d.shape[0])
        self.pool.assert_slots_clean(slots)
        chunk_size = self.pool.chunk_size
        r0s = [self.pool.get_chunk_pos(slot) for slot in slots]

        if all(r0 + cnt <= chunk_size for r0, cnt in zip(r0s, counts)):
            dev = q2d.device
            slot_t = torch.tensor(slots, dtype=torch.int32, device=dev)
            pos_t = torch.tensor(r0s, dtype=torch.int32, device=dev)
            off_t = torch.tensor(offsets, dtype=torch.int32, device=dev)
            out_2d = self._run_decode_step_device(
                q2d, k2d, v2d, g2d, beta2d, g_out2d,
                slot_t, pos_t, off_t, mark_dirty=False, validate_meta=False,
            )
            for slot, r0, cnt in zip(slots, r0s, counts):
                self.pool.set_chunk_pos(slot, r0 + cnt)
        else:
            out_2d = self._decode_cross_boundary(
                q2d, k2d, v2d, g2d, beta2d, g_out2d, slots, offsets, counts,
            )

        return out_2d.view(*out_3d_shape) if out_3d_shape is not None else out_2d
