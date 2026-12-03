# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Zero-error (0-ULP Token Bit-Exact) Incremental Chunk-Cache Pool & Engine for MegaKda."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from hyper_multicore.modules.mega_kda.module import MegaKda
from hyper_multicore.torch.ops import mega_kda_decode

CHUNK_CACHE_FLOATS = 57344  # 224 KB per (slot, head): g_val, vb, kbg, vn, M, A_kk, k_rhs_diag, k_rhs_off


class KdaChunkReplayPool:
    """Pinned head-major state & incremental chunk-cache pool for batched zero-error KDA decode.

    Memory per slot (H=32, d=128):
      - h_pool:      [max_slots, H, 128, 128] FP32   (2.00 MB) — exact 64-chunk boundary H_ckpt
      - tail_qkv:    [max_slots, H, 3, 67, 128] BF16 (1.65 MB) — [0..2]=rolling 3-row raw conv window,
                                                                 [3..66]=cached post-ShortConv+SiLU+L2Norm q/k/v
      - chunk_cache: [max_slots, H, 57344] FP32      (7.00 MB) — exact incremental g_val, vb, kbg, vn, M, A_kk, k_rhs
    Total: ~10.65 MB per active request slot (~1.36 GB for B=128 concurrent requests).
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
        if head_dim != 128 or chunk_size != 64:
            raise ValueError(f"Only head_dim=128, chunk_size=64 supported, got {head_dim}, {chunk_size}")
        self.max_slots = int(max_slots)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.chunk_size = int(chunk_size)
        self.device = torch.device(device)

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

    def reset_slot(self, slot_id: int) -> None:
        """Reset one request slot to zero initial state."""
        s = int(slot_id)
        self.h_pool[s].zero_()
        self.tail_qkv[s].zero_()
        self.chunk_cache[s].zero_()
        self.chunk_pos_cpu[s] = 0

    def set_chunk_pos(self, slot_id: int, pos: int) -> None:
        self.chunk_pos_cpu[int(slot_id)] = int(pos) % self.chunk_size

    def get_chunk_pos(self, slot_id: int) -> int:
        return self.chunk_pos_cpu[int(slot_id)]


class KdaChunkReplayEngine:
    """Zero-error (0-ULP Token Bit-Exact) Prefill + Batched Incremental Decode engine for one MegaKda layer.

    Guarantees 0-byte / 0-ULP BF16 identity against whole-sequence 64-chunk MegaKda training
    (CP=1 fixed, CP=1 64-aligned packed varlen, and CP>1 prefix_sum), for:
      - Arbitrary prompt lengths L_p >= 1 (including non-64 prompts and L_p < 64),
      - Heterogeneous concurrent batched decode (B requests at arbitrary chunk positions),
      - MTP / speculative multi-token decode (m = 1..64 tokens/req, including crossing 64 boundaries).
    """

    def __init__(self, module: MegaKda, pool: KdaChunkReplayPool) -> None:
        self.module = module
        self.pool = pool
        if module.num_heads != pool.num_heads or module.head_dim != pool.head_dim:
            raise ValueError("MegaKda module and KdaChunkReplayPool shape mismatch")

    def _run_decode_preprojected(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fb: torch.Tensor,
        beta: torch.Tensor,
        g: torch.Tensor,
        slot_indices: torch.Tensor,
        chunk_pos: torch.Tensor,
        token_offsets: torch.Tensor,
    ) -> torch.Tensor:
        w_cq = self.module.q_conv1d_weight.squeeze(1).contiguous()
        w_ck = self.module.k_conv1d_weight.squeeze(1).contiguous()
        w_cv = self.module.v_conv1d_weight.squeeze(1).contiguous()
        a_log = self.module.A_log.contiguous()
        dt_bias = self.module.dt_bias.contiguous()
        o_nw = self.module.o_norm_weight.contiguous()
        has_lb = self.module.gate_lower_bound is not None
        lb = self.module.gate_lower_bound if has_lb else -5.0

        o_normed = mega_kda_decode(
            q, k, v, fb, beta, g,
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
        return F.linear(o_normed, self.module.o_proj.weight)

    @torch.no_grad()
    def prefill(
        self,
        hidden_states: torch.Tensor,
        slot_id: int,
    ) -> torch.Tensor:
        """Prefill an arbitrary-length prompt (L_p >= 1) and initialize pool[slot_id] for bit-exact decode.

        Returns:
            Output tensor matching hidden_states shape ([L_p, D] or [1, L_p, D]).
        """
        was_3d = hidden_states.dim() == 3
        if was_3d:
            if hidden_states.shape[0] != 1:
                raise ValueError(f"prefill expects B=1, got {hidden_states.shape}")
            x2d = hidden_states.squeeze(0).contiguous()
        elif hidden_states.dim() == 2:
            x2d = hidden_states.contiguous()
        else:
            raise ValueError(f"Expected 2D or 3D hidden_states, got {hidden_states.shape}")

        L_p = x2d.shape[0]
        C = self.pool.chunk_size
        H = self.module.num_heads
        d = self.module.head_dim
        s = int(slot_id)

        if L_p == 0:
            self.pool.reset_slot(s)
            return hidden_states.new_empty(hidden_states.shape)

        # Short prompt (< 1 full chunk): single batched decode kernel launch handles 1..63 tokens directly.
        if L_p < C:
            self.pool.reset_slot(s)
            out_2d = self.decode_step(x2d, [s], token_offsets=[0, L_p])
            return out_2d.unsqueeze(0) if was_3d else out_2d

        # L_p >= 64: run 64-aligned HyperMegaKda on full chunks (0 padding!) to get exact H_ckpt & conv_ckpt,
        # then feed the r = L_p % 64 tail tokens through incremental decode to populate chunk_cache + rolling conv.
        full_chunks = L_p // C
        full_len = full_chunks * C
        r = L_p % C

        q_p, k_p, v_p, fb_p, beta_p, g_p = self.module.project_inputs(x2d)

        out_full, h_ckpt, conv_ckpt = self.module.forward_preprojected(
            q_p[:full_len].contiguous(),
            k_p[:full_len].contiguous(),
            v_p[:full_len].contiguous(),
            fb_p[:full_len].contiguous(),
            beta_p[:full_len].contiguous(),
            g_p[:full_len].contiguous(),
            return_final_state=True,
            ckpt_chunk_idx=full_chunks - 1,
        )

        # Populate pinned head-major pool slot at exact 64-token boundary
        self.pool.h_pool[s].copy_(h_ckpt)
        self.pool.tail_qkv[s].zero_()
        self.pool.chunk_cache[s].zero_()
        # conv_ckpt: [3, 3, H*d] -> tail_qkv[s, :, :, 0:3, :] [H, 3, 3, d]
        self.pool.tail_qkv[s, :, :, :3, :].copy_(
            conv_ckpt.view(3, 3, H, d).permute(2, 0, 1, 3)
        )
        self.pool.set_chunk_pos(s, 0)

        if r == 0:
            return out_full.unsqueeze(0) if was_3d else out_full

        dev = x2d.device
        slot_t = torch.tensor([s], dtype=torch.int32, device=dev)
        pos_t = torch.tensor([0], dtype=torch.int32, device=dev)
        off_t = torch.tensor([0, r], dtype=torch.int32, device=dev)
        out_tail = self._run_decode_preprojected(
            q_p[full_len:L_p].contiguous(),
            k_p[full_len:L_p].contiguous(),
            v_p[full_len:L_p].contiguous(),
            fb_p[full_len:L_p].contiguous(),
            beta_p[full_len:L_p].contiguous(),
            g_p[full_len:L_p].contiguous(),
            slot_t, pos_t, off_t,
        )
        self.pool.set_chunk_pos(s, r)
        out_2d = torch.cat([out_full, out_tail], dim=0)
        return out_2d.unsqueeze(0) if was_3d else out_2d

    @torch.no_grad()
    def decode_step_device(
        self,
        hidden_states: torch.Tensor,
        slot_indices: torch.Tensor,
        chunk_pos: torch.Tensor,
        token_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync device-tensor fast path for batched decode (all requests must satisfy r0 + m <= 64)."""
        x2d = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
        q_new, k_new, v_new, fb_new, beta_new, g_new = self.module.project_inputs(x2d)
        return self._run_decode_preprojected(
            q_new, k_new, v_new, fb_new, beta_new, g_new,
            slot_indices, chunk_pos, token_offsets,
        )

    @torch.no_grad()
    def decode_step(
        self,
        hidden_states: torch.Tensor,
        slot_indices: Sequence[int],
        *,
        token_offsets: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """High-level batched decode step (m=1 or MTP m>=1, automatically handling chunk-64 crossings)."""
        x2d = hidden_states.contiguous()
        if x2d.dim() == 3:
            if x2d.shape[1] != 1 and token_offsets is None:
                B_in, m_in, D_in = x2d.shape
                x2d = x2d.reshape(B_in * m_in, D_in)
                token_offsets = [i * m_in for i in range(B_in + 1)]
            else:
                x2d = x2d.reshape(-1, x2d.shape[-1])

        slots = [int(s) for s in slot_indices]
        B = len(slots)
        if token_offsets is None:
            if x2d.shape[0] != B:
                raise ValueError(f"Expected T_total==B ({B}) when token_offsets is None, got {x2d.shape[0]}")
            offsets = list(range(B + 1))
        else:
            offsets = [int(v) for v in token_offsets]
            if len(offsets) != B + 1 or offsets[0] != 0 or offsets[-1] != x2d.shape[0]:
                raise ValueError(f"Invalid token_offsets {offsets} for B={B}, T_total={x2d.shape[0]}")

        C = self.pool.chunk_size
        r0s = [self.pool.get_chunk_pos(s) for s in slots]
        ms = [offsets[b + 1] - offsets[b] for b in range(B)]

        # Fast path: no request crosses the 64-token chunk boundary -> single kernel launch!
        if all(r0s[b] + ms[b] <= C for b in range(B)):
            dev = x2d.device
            slot_t = torch.tensor(slots, dtype=torch.int32, device=dev)
            pos_t = torch.tensor(r0s, dtype=torch.int32, device=dev)
            off_t = torch.tensor(offsets, dtype=torch.int32, device=dev)
            out = self.decode_step_device(x2d, slot_t, pos_t, off_t)
            for b, s in enumerate(slots):
                self.pool.set_chunk_pos(s, r0s[b] + ms[b])
            return out

        # Cross-boundary MTP / multi-chunk path: peel up to 64-r0 tokens per round cleanly.
        q_all, k_all, v_all, fb_all, beta_all, g_all = self.module.project_inputs(x2d)
        o_norm_all = torch.empty_like(q_all)

        w_cq = self.module.q_conv1d_weight.squeeze(1).contiguous()
        w_ck = self.module.k_conv1d_weight.squeeze(1).contiguous()
        w_cv = self.module.v_conv1d_weight.squeeze(1).contiguous()
        a_log = self.module.A_log.contiguous()
        dt_bias = self.module.dt_bias.contiguous()
        o_nw = self.module.o_norm_weight.contiguous()
        has_lb = self.module.gate_lower_bound is not None
        lb = self.module.gate_lower_bound if has_lb else -5.0

        cur_off = [offsets[b] for b in range(B)]
        rem = list(ms)
        dev = x2d.device

        while any(v > 0 for v in rem):
            active_b = [b for b in range(B) if rem[b] > 0]
            sub_slots = []
            sub_pos = []
            sub_off = [0]
            idx_list = []
            for b in active_b:
                s = slots[b]
                r0 = self.pool.get_chunk_pos(s)
                take = min(rem[b], C - r0)
                sub_slots.append(s)
                sub_pos.append(r0)
                idx_list.extend(range(cur_off[b], cur_off[b] + take))
                cur_off[b] += take
                rem[b] -= take
                sub_off.append(len(idx_list))
                self.pool.set_chunk_pos(s, r0 + take)

            idx_t = torch.tensor(idx_list, dtype=torch.long, device=dev)
            slot_t = torch.tensor(sub_slots, dtype=torch.int32, device=dev)
            pos_t = torch.tensor(sub_pos, dtype=torch.int32, device=dev)
            off_t = torch.tensor(sub_off, dtype=torch.int32, device=dev)

            o_sub = mega_kda_decode(
                q_all[idx_t].contiguous(),
                k_all[idx_t].contiguous(),
                v_all[idx_t].contiguous(),
                fb_all[idx_t].contiguous(),
                beta_all[idx_t].contiguous(),
                g_all[idx_t].contiguous(),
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

        return F.linear(o_norm_all, self.module.o_proj.weight)
