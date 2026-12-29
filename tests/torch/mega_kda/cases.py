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
"""Fixtures for the MegaKda native regression suite."""

from collections.abc import Sequence

from itertools import accumulate, cycle
import json
import torch
import torch.distributed as dist
from hyper_multicore.modules.mega_kda import MegaKda, KdaChunkReplayEngine, KdaChunkReplayPool

HEAD_DIM = 128
CHUNK = 64


def inputs_for(shape: tuple[int, ...], heads: int, device: torch.device, seed: int) -> tuple[torch.Tensor, ...]:
    """Generate the six BF16 projections from a reproducible host seed."""
    generator = torch.Generator().manual_seed(seed)
    widths = (heads * HEAD_DIM,) * 4 + (heads, heads * HEAD_DIM)
    return tuple(
        (torch.randn((*shape, width), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16)
        for width in widths
    )


def make_model(heads: int, device: torch.device, *, mode: str = "auto", size: int = 1,
               rank: int = 0, lower_bound: float | None = -5.0) -> MegaKda:
    """Initialize identical parameters for CP1 and distributed comparisons."""
    model = MegaKda(
        num_heads=heads,
        head_dim=HEAD_DIM,
        gate_lower_bound=lower_bound,
        dtype=torch.bfloat16,
        device="cpu",
        cp_mode=mode,
        cp_size=size,
        cp_rank=rank,
        cp_group=dist.group.WORLD if size > 1 else None,
        share_pool=False,
    )
    rng = torch.Generator().manual_seed(44388 + heads)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name == "A_log":
                value = (torch.rand(param.shape, generator=rng) * 3 + 1).log()
            elif name == "o_norm_weight":
                value = torch.ones(param.shape)
            else:
                value = torch.randn(param.shape, generator=rng) * (0.1 if name == "dt_bias" else 0.02)
            param.copy_(value)
    return model.to(device)


def compare(actual: torch.Tensor, expected: torch.Tensor, **labels: object) -> bool:
    """Report bit differences and reject non-finite or empty reference signals."""
    a = actual.detach().cpu().contiguous()
    b = expected.detach().cpu().contiguous()
    assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
    ab = a.view(torch.int16).int()
    bb = b.view(torch.int16).int()

    def ordered(bits: torch.Tensor) -> torch.Tensor:
        """Map BF16 bit patterns to monotonically ordered integers."""
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    differing = ab != bb
    count = torch.count_nonzero(differing).item()
    active_tokens = torch.any(differing, dim=-1).count_nonzero().item()
    ulp = (ordered(ab) - ordered(bb)).abs().max().item() if a.numel() else 0
    max_abs = (a.float() - b.float()).abs().max().item() if a.numel() else 0.0
    finite_nonzero = bool(a.isfinite().all() and b.isfinite().all() and (not a.numel() or b.count_nonzero().item()))
    row = dict(
        labels,
        elements=a.numel(),
        bit_diff=count,
        tokens_with_diff=active_tokens,
        max_ulp=ulp,
        max_abs=max_abs,
        passed=finite_nonzero and count == 0,
    )
    print(json.dumps(row, sort_keys=True), flush=True)
    return row["passed"]


def slice_inputs(values: Sequence[torch.Tensor], start: int, end: int) -> tuple[torch.Tensor, ...]:
    """Clone the same token interval from every projection."""
    return tuple(t[start:end].clone() for t in values)


def rollout(engine: KdaChunkReplayEngine, inputs: Sequence[torch.Tensor],
            slot: int, steps: Sequence[int]) -> torch.Tensor:
    """Decode one slot with a repeating pattern of append sizes."""
    out = []
    cursor = 0
    for step in cycle(steps):
        if cursor == inputs[0].shape[0]:
            break
        end = min(cursor + step, inputs[0].shape[0])
        out.append(engine.decode_step(*slice_inputs(inputs, cursor, end), [slot], token_offsets=[0, end - cursor]))
        cursor = end
    return torch.cat(out) if out else inputs[0].new_empty(inputs[0].shape)


def transfer_state(source: KdaChunkReplayPool, target: KdaChunkReplayPool, slots: Sequence[int]) -> None:
    """Copy active replay slots between prefill and decode devices."""
    # Explicit host transport makes all mutable state independent of the Prefill pool.
    for slot in slots:
        for name in ("h_pool", "tail_qkv", "chunk_cache"):
            incoming = getattr(source, name)[slot].cpu()
            dest = getattr(target, name)[slot]
            dest.copy_(incoming.to(dest.device))
        target.set_chunk_pos(slot, source.get_chunk_pos(slot))


def pd_cases(heads: int, prefill_device: torch.device, decode_device: torch.device) -> list[bool]:
    """Compare prefill handoff with replay on the destination device."""
    prefill_core = make_model(heads, prefill_device).eval()
    decode_core = make_model(heads, decode_device).eval()
    try:
        with torch.no_grad():
            torch.npu.set_device(prefill_device)
            prefill = KdaChunkReplayEngine(prefill_core, max_slots=2)
            torch.npu.set_device(decode_device)
            decode = KdaChunkReplayEngine(decode_core, max_slots=2)
            oracle = KdaChunkReplayEngine(decode_core, max_slots=2)
            results = []
            for prompt in (0, 17, 63, 64, 65, 127, 128, 131, 317):
                host = inputs_for((prompt + 20,), heads, torch.device("cpu"), 6901 + prompt)
                torch.npu.set_device(prefill_device)
                prefix = tuple(t[:prompt].to(prefill_device) for t in host)
                pref = prefill.prefill(*prefix, slot_id=0)
                torch.npu.set_device(decode_device)
                same = tuple(t.to(decode_device) for t in host)
                oracle.pool.reset_slot(0)
                ref_prefix = rollout(oracle, slice_inputs(same, 0, prompt), 0, (64,))
                suffix = slice_inputs(same, prompt, prompt + 20)
                ref_decode = rollout(oracle, suffix, 0, (1,))
                results.append(
                    compare(pref, ref_prefix, check="pd", heads=heads, prompt=prompt, path="prefill_vs_replay")
                )
                for steps in ((1,), (4,), (1, 7, 2, 5, 3, 6, 4)):
                    transfer_state(prefill.pool, decode.pool, [0])
                    continued = rollout(decode, suffix, 0, steps)
                    results.append(
                        compare(
                            continued,
                            ref_decode,
                            check="pd",
                            heads=heads,
                            prompt=prompt,
                            path="handoff_vs_replay",
                            mtp=steps,
                        )
                    )

            prompt, lengths, slots = 131, (65, 70), [1, 0]
            host = inputs_for((2, prompt + max(lengths)), heads, torch.device("cpu"), 8301)
            torch.npu.set_device(prefill_device)
            pref = prefill.prefill(*(t[:, :prompt].to(prefill_device) for t in host), slot_id=slots)
            torch.npu.set_device(decode_device)
            transfer_state(prefill.pool, decode.pool, slots)
            tokens = tuple(
                torch.cat([t[i, prompt : prompt + length] for i, length in enumerate(lengths)]).to(decode_device)
                for t in host
            )
            actual = decode.decode_step(*tokens, slots, token_offsets=[0, *accumulate(lengths)])
            offset = 0
            for index, (slot, length) in enumerate(zip(slots, lengths)):
                oracle.pool.reset_slot(slot)
                same = tuple(t[index, : prompt + length].to(decode_device) for t in host)
                ref_pref = rollout(oracle, slice_inputs(same, 0, prompt), slot, (64,))
                ref_dec = rollout(oracle, slice_inputs(same, prompt, prompt + length), slot, (1,))
                tag = {"check": "pd", "heads": heads, "prompt": prompt, "slot": slot, "batch": 2}
                results.append(compare(pref[index], ref_pref, path="batch_prefill_vs_replay", **tag))
                results.append(
                    compare(actual[offset : offset + length], ref_dec, path="batch_handoff_vs_replay", **tag)
                )
                offset += length
            return results
    finally:
        prefill_core.release_resources()
        decode_core.release_resources()


def decode_reference(core: MegaKda, inputs: Sequence[torch.Tensor], lengths: Sequence[int], batch: int) -> torch.Tensor:
    """Replay each independent document or batch row from an empty slot."""
    engine = KdaChunkReplayEngine(core, max_slots=1)
    if batch > 1:
        rows = []
        for sample in range(batch):
            engine.pool.reset_slot(0)
            rows.append(rollout(engine, tuple(t[sample] for t in inputs), 0, (64,)))
        return torch.stack(rows)
    rows, cursor = [], 0
    for length in lengths:
        engine.pool.reset_slot(0)
        end = cursor + length
        rows.append(rollout(engine, slice_inputs(inputs, cursor, end), 0, (64,)))
        cursor = end
    return torch.cat(rows)


if __name__ == "__main__":
    import torch_npu

    torch_npu.npu.set_device(0)
    assert all(pd_cases(32, torch.device("npu", 0), torch.device("npu", 1)))
