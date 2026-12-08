# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check one-dimensional owner routing against complete-matrix Muon updates."""
import argparse
import json
import os

import torch
import torch.distributed as dist

from hyper_multicore import newton_schulz
from hyper_multicore.experimental import DistributedMegaMuon, MuonShardPlan, apply_muon_update_, muon_nesterov_step


COEFFICIENTS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
SHAPE = (128, 256)
MOMENTUM = 0.95
LR = 0.001
DECAY = 1.0 - LR * 0.01
SCALE = 0.2 * max(SHAPE) ** 0.5


def orthogonalize(matrix):
    """Use the same NS recurrence for full-matrix and owner-routed updates."""
    return newton_schulz(matrix, coefficients=COEFFICIENTS, epsilon=1e-10)


def submit_batch(pipeline, plan, weights, grads, states):
    """Bind optimizer-owned shards to one HMC dispatch and return."""
    def prepare(destinations):
        for grad, state, out in zip(grads, states, destinations, strict=True):
            muon_nesterov_step(grad, state, MOMENTUM, MOMENTUM, out=out)

    def compute(matrices):
        return [orthogonalize(matrix) for matrix in matrices]

    def apply(updates):
        for weight, update in zip(weights, updates, strict=True):
            apply_muon_update_(weight, update, SCALE, DECAY, -LR)

    pipeline.submit_prepacked(plan, weights[0].device, prepare=prepare, compute=compute, apply=apply)


@torch.no_grad()
def check_updates(device):
    """Run two optimizer steps and check both parameters and momentum on every rank."""
    group = dist.group.WORLD
    rank = dist.get_rank(group)
    generator = torch.Generator(device="cpu").manual_seed(42)

    def sample():
        return torch.randn(SHAPE, generator=generator, dtype=torch.float32).to(device)

    def shard(tensor):
        return tensor.chunk(2, dim=0)[rank]

    plan = MuonShardPlan(group, [SHAPE, SHAPE], owners=[0, 1], shard_dims=[0, 0], contiguous_shards=True)
    pipeline = DistributedMegaMuon(group, paired_exchange=True)
    full_weights = [[sample(), sample()] for _ in range(3)]
    full_states = [[torch.zeros_like(weight) for weight in batch] for batch in full_weights]
    local_weights = [[shard(weight).clone() for weight in batch] for batch in full_weights]
    local_states = [[torch.zeros_like(weight) for weight in batch] for batch in local_weights]

    for step in range(2):
        full_grads = [[sample(), sample()] for _ in full_weights]
        for index, (weights, grads, states) in enumerate(zip(local_weights, full_grads, local_states, strict=True)):
            submit_batch(pipeline, plan, weights, [shard(grad) for grad in grads], states)
            if step == 1 and index == 0:
                # Real callers can enqueue this work before an independent input wait.
                assert pipeline.precompute_ready()
        pipeline.finish()

        for full_w, full_m, grads, local_w, local_m in zip(
                full_weights, full_states, full_grads, local_weights, local_states, strict=True):
            for weight, state, grad, local_weight, local_state in zip(
                    full_w, full_m, grads, local_w, local_m, strict=True):
                nesterov = muon_nesterov_step(grad, state, MOMENTUM, MOMENTUM)
                apply_muon_update_(weight, orthogonalize(nesterov), SCALE, DECAY, -LR)
                torch.testing.assert_close(local_state, shard(state), atol=0, rtol=0)
                torch.testing.assert_close(local_weight, shard(weight), atol=0, rtol=0)

    print(json.dumps(dict(rank=rank, device=str(device), steps=2, batches_per_step=3, precomputed_batches=1,
                          parameters_bitwise=True, momentum_bitwise=True)), flush=True)


def main():
    """Run on two Ascend devices, or exercise the callbacks and fallback on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        parser.error("Launch with torchrun and exactly two ranks.")

    device = torch.device("cpu")
    if args.device == "npu":
        import torch_npu

        local_rank = int(os.environ["LOCAL_RANK"])
        torch_npu.npu.set_device(local_rank)
        device = torch.device("npu", local_rank)
    dist.init_process_group("hccl" if args.device == "npu" else "gloo")
    try:
        check_updates(device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
