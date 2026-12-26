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
"""Run with torchrun --standalone --nproc-per-node=2 outside the source checkout."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch_npu  # pylint: disable=unused-import

import hyper_multicore as hmc
from hyper_multicore import peer_linear, shmem


def _reference(lengths, rank):
    """Independent CPU autograd oracle for both ranks, including reverse routing."""
    generator = torch.Generator().manual_seed(1000 + sum(lengths))

    def matrix(rows: int) -> torch.Tensor:
        """Use exactly representable inputs and adjoints."""
        return torch.randint(-3, 4, (rows, 16), generator=generator).float() / 8

    x = [matrix(n).requires_grad_() for n in lengths]
    w = [matrix(16).requires_grad_() for _ in lengths]
    z = [x[1 - r] @ w[r] for r in range(2)]
    y = [(item + 1).square() for item in z]
    dy = [matrix(len(item)) for item in y]
    torch.autograd.backward(y, dy)
    expected = {"projection": z[rank], "activation": y[rank], "input_grad": x[rank].grad.half(),
                "weight_grad": w[rank].grad.half()}
    return x[rank].detach(), w[rank].detach(), dy[rank], expected


def _check(rank, mailbox, mode, lengths, directory):
    """Compare a retained context and the no-grad call sharing its mailbox."""
    host_x, host_w, dy, expected = _reference(lengths, rank)
    x = host_x.half().npu().requires_grad_()
    w = host_w.half().npu().requires_grad_()
    dump = {}
    start, middle, end = [torch.npu.Event(enable_timing=True) for _ in range(3)]
    start.record()
    y = peer_linear(x, w, mailbox=mailbox, mode=mode, observe=lambda k, t: dump.update({k: t.detach()}))
    middle.record()
    # Reuse the same symmetric storage before resolving the old autograd context.
    with torch.no_grad():
        again = peer_linear(-x, w, mailbox=mailbox, mode=mode)
    torch.testing.assert_close(again.cpu(), (1 - expected["projection"]).square(), atol=0, rtol=0)
    grad = dy.npu()
    before = torch.npu.Event(enable_timing=True)
    before.record()
    y.backward(grad)
    end.record()
    end.synchronize()
    for key, tensor in (("activation", y), ("input_grad", x.grad), ("weight_grad", w.grad)):
        torch.testing.assert_close(tensor.cpu(), expected[key], atol=0, rtol=0)
    assert dump.keys() == expected.keys()
    saved = {k: v.cpu() for k, v in dump.items()}
    for key, value in saved.items():
        torch.testing.assert_close(value, expected[key], atol=0, rtol=0)
    if directory:
        torch.save(saved, directory / f"{mode}-{lengths[0]}-rank{rank}.pt")
    return {"rank": rank, "mode": mode, "lengths": lengths, "forward_ms": start.elapsed_time(middle),
            "backward_ms": before.elapsed_time(end), "exact": True}


def _grouped(rank, mailbox, mode, signal, sizes):
    """Vary splits at constant total length and compare both sides against CPU autograd."""
    generator = torch.Generator().manual_seed(233)
    x = [torch.randint(-2, 3, (sum(parts), 16), generator=generator).float().requires_grad_() for parts in sizes]
    w = [torch.stack((torch.eye(16), -torch.eye(16))).requires_grad_() for _ in sizes]
    expected = []
    for r in range(2):
        groups = x[1 - r].split(sizes[1 - r])
        expected.append((torch.cat([group @ weight for group, weight in zip(groups, w[r])]) + 1).square())
    sum(y.sum() for y in expected).backward()
    local = x[rank].detach().half().npu().requires_grad_()
    weight = w[rank].detach().half().npu().requires_grad_()
    output = peer_linear(local, weight, group_sizes=sizes[rank], mode=mode, mailbox=mailbox, signal=signal)
    output.sum().backward()
    for actual, reference in ((output, expected[rank]), (local.grad, x[rank].grad), (weight.grad, w[rank].grad)):
        torch.testing.assert_close(actual.float().cpu(), reference, atol=0, rtol=0)
    print(json.dumps({"rank": rank, "mode": mode, "groups": sizes, "exact": True}), flush=True)


def _verify_groups(rank, mailbox):
    """Release the symmetric signal before releasing the shared mailbox."""
    signal = shmem.empty(1, dtype=torch.int32)
    try:
        for mode in ("push", "pull"):
            for sizes in (((0, 17), (33, 0)), ((8, 9), (1, 32)), ((0, 0), (16, 0)), ((1, 63), (47, 17))):
                _grouped(rank, mailbox, mode, signal, sizes)
    finally:
        torch.npu.synchronize()
        shmem.free(signal)


def main() -> None:
    """Validate deployment, collective rejection, dynamic shapes, gradients and teardown."""
    assert importlib.util.find_spec("hmc_sdk") is None
    assert Path(hmc.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    rank = dist.get_rank()
    directory = Path(sys.argv[1]) if len(sys.argv) == 2 else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    try:
        shmem.acquire(heap_size_bytes=64 * 1024**2)
        try:
            mailbox = shmem.empty(64, 16, dtype=torch.float16)
            try:
                one = torch.ones((16, 16), device="npu", dtype=torch.float16)
                for x, mode in ((one, ("push", "pull")[rank]), (one.detach().requires_grad_(bool(rank)), "push"),
                                (one[:, :15] if rank else one, "pull")):
                    try:
                        peer_linear(x, one.detach(), mailbox=mailbox, mode=mode)
                    except ValueError as error:
                        assert "inconsistent transfer mode" in str(error)
                    else:
                        raise AssertionError("Invalid inputs must be rejected collectively")
                for mode in ("push", "pull"):
                    for lengths in ((16, 16), (0, 7), (17, 47), (64, 63), (1, 0), (8, 33)):
                        result = _check(rank, mailbox, mode, lengths, directory)
                        print(json.dumps(result), flush=True)
                _verify_groups(rank, mailbox)
            finally:
                torch.npu.synchronize()
                shmem.free(mailbox)
        finally:
            shmem.release()
        state = shmem.debug_state()
        assert state["state"] == "Uninitialized" and state["reference_count"] == 0, state
        print(f"rank {rank}: SHMEM released", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
