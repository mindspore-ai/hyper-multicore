# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Stage R1 0-ULP Train-Inference Bit-Exact Chunk-Replay Pool & Engine for flashserve MegaKda."""
from __future__ import annotations

from collections.abc import Sequence
import torch

from hyper_multicore.modules.mega_kda.module import MegaKda


class KdaChunkReplayPool:
    """Per-slot pinned 64-chunk boundary state + raw tail ring buffer for Stage R1 0-ULP Replay.

    Stores:
      - h_pool:     [max_slots, H, 128, 128] FP32  -- exact 64-chunk boundary state H_ckpt
      - conv_pool:  [max_slots, H, 3, 3, 128] BF16 -- exact 3-row raw rolling conv window at H_ckpt
      - tail_q/k/v/g/g_out: [max_slots, 64, H*128] BF16
      - tail_beta:  [max_slots, 64, H] BF16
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
        if max_slots <= 0 or num_heads <= 0 or head_dim != 128 or chunk_size != 64:
            raise ValueError("Invalid KdaChunkReplayPool parameters")
        self.max_slots = int(max_slots)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.chunk_size = int(chunk_size)
        self.proj_dim = self.num_heads * self.head_dim
        self.device = torch.device(device)

        with torch.inference_mode(False):
            self.h_pool = torch.zeros((self.max_slots, self.num_heads, 128, 128), dtype=torch.float32, device=self.device)
            self.conv_pool = torch.zeros((self.max_slots, self.num_heads, 3, 3, 128), dtype=torch.bfloat16, device=self.device)
            self.tail_q = torch.zeros((self.max_slots, chunk_size, self.proj_dim), dtype=torch.bfloat16, device=self.device)
            self.tail_k = torch.zeros((self.max_slots, chunk_size, self.proj_dim), dtype=torch.bfloat16, device=self.device)
            self.tail_v = torch.zeros((self.max_slots, chunk_size, self.proj_dim), dtype=torch.bfloat16, device=self.device)
            self.tail_g = torch.zeros((self.max_slots, chunk_size, self.proj_dim), dtype=torch.bfloat16, device=self.device)
            self.tail_beta = torch.zeros((self.max_slots, chunk_size, self.num_heads), dtype=torch.bfloat16, device=self.device)
            self.tail_g_out = torch.zeros((self.max_slots, chunk_size, self.proj_dim), dtype=torch.bfloat16, device=self.device)
        self.chunk_pos: list[int] = [0] * self.max_slots
        self.has_ckpt: list[bool] = [False] * self.max_slots

    def reset_slot(self, slot_id: int) -> None:
        slot = int(slot_id)
        self.h_pool[slot].zero_()
        self.conv_pool[slot].zero_()
        self.chunk_pos[slot] = 0
        self.has_ckpt[slot] = False


class KdaChunkReplayEngine:
    """Stage R1 Chunk-Replay engine: replays the active 1..64 token tail via identical HyperMegaKda kernels."""

    def __init__(self, layer: MegaKda, pool: KdaChunkReplayPool) -> None:
        self.layer = layer
        self.pool = pool

    @torch.no_grad()
    def prefill_slot(
        self,
        slot_id: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill one slot [T, H*128] and commit exact 64-chunk boundary state + tail buffer."""
        slot = int(slot_id)
        self.pool.reset_slot(slot)
        seq_len = int(q.shape[0])
        c = self.pool.chunk_size
        full_len = (seq_len // c) * c
        rem = seq_len - full_len

        outs: list[torch.Tensor] = []
        if full_len > 0:
            out_full, fh, fc = self.layer(
                q[:full_len], k[:full_len], v[:full_len],
                g[:full_len], beta[:full_len], g_out[:full_len],
                return_final_state=True,
            )
            outs.append(out_full)
            self.pool.h_pool[slot].copy_(fh.squeeze(0))
            self.pool.conv_pool[slot].copy_(fc)
            self.pool.has_ckpt[slot] = True

        if rem > 0:
            self.pool.tail_q[slot, :rem].copy_(q[full_len:])
            self.pool.tail_k[slot, :rem].copy_(k[full_len:])
            self.pool.tail_v[slot, :rem].copy_(v[full_len:])
            self.pool.tail_g[slot, :rem].copy_(g[full_len:])
            self.pool.tail_beta[slot, :rem].copy_(beta[full_len:])
            self.pool.tail_g_out[slot, :rem].copy_(g_out[full_len:])
            self.pool.chunk_pos[slot] = rem
            out_tail = self.layer(
                self.pool.tail_q[slot, :rem],
                self.pool.tail_k[slot, :rem],
                self.pool.tail_v[slot, :rem],
                self.pool.tail_g[slot, :rem],
                self.pool.tail_beta[slot, :rem],
                self.pool.tail_g_out[slot, :rem],
                initial_state=(self.pool.h_pool[slot:slot + 1] if self.pool.has_ckpt[slot] else None),
                conv_state=(self.pool.conv_pool[slot] if self.pool.has_ckpt[slot] else None),
                return_final_state=False,
            )
            outs.append(out_tail)

        return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]

    @torch.no_grad()
    def decode_step(
        self,
        slot_ids: Sequence[int],
        q_tok: torch.Tensor,
        k_tok: torch.Tensor,
        v_tok: torch.Tensor,
        g_tok: torch.Tensor,
        beta_tok: torch.Tensor,
        g_out_tok: torch.Tensor,
    ) -> torch.Tensor:
        """Append 1 token per slot and replay [0..pos] through exact HyperMegaKda kernels (0-ULP)."""
        c = self.pool.chunk_size
        results: list[torch.Tensor] = []
        for idx, slot_id in enumerate(slot_ids):
            slot = int(slot_id)
            pos = self.pool.chunk_pos[slot]
            self.pool.tail_q[slot, pos].copy_(q_tok[idx])
            self.pool.tail_k[slot, pos].copy_(k_tok[idx])
            self.pool.tail_v[slot, pos].copy_(v_tok[idx])
            self.pool.tail_g[slot, pos].copy_(g_tok[idx])
            self.pool.tail_beta[slot, pos].copy_(beta_tok[idx])
            self.pool.tail_g_out[slot, pos].copy_(g_out_tok[idx])
            new_len = pos + 1
            commit_chunk = (new_len == c)

            res = self.layer(
                self.pool.tail_q[slot, :new_len],
                self.pool.tail_k[slot, :new_len],
                self.pool.tail_v[slot, :new_len],
                self.pool.tail_g[slot, :new_len],
                self.pool.tail_beta[slot, :new_len],
                self.pool.tail_g_out[slot, :new_len],
                initial_state=(self.pool.h_pool[slot:slot + 1] if self.pool.has_ckpt[slot] else None),
                conv_state=(self.pool.conv_pool[slot] if self.pool.has_ckpt[slot] else None),
                return_final_state=commit_chunk,
            )
            if commit_chunk:
                out_chunk, fh, fc = res
                self.pool.h_pool[slot].copy_(fh.squeeze(0))
                self.pool.conv_pool[slot].copy_(fc)
                self.pool.has_ckpt[slot] = True
                self.pool.chunk_pos[slot] = 0
                results.append(out_chunk[-1])
            else:
                self.pool.chunk_pos[slot] = new_len
                results.append(res[-1])
        return torch.stack(results, dim=0)
