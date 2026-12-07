# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual owner exchanges, including ranks with no assigned matrices."""
from datetime import timedelta
from unittest.mock import patch
from weakref import ref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hyper_multicore.experimental import DistributedMegaMuon, MuonShardPlan


def _exercise(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3, timeout=timedelta(seconds=35))
    try:
        pg = dist.group.WORLD
        pipeline = DistributedMegaMuon(pg)
        shapes = [(12, 7), (5, 9), (6, 2, 4)]
        dims = [0, 1, 0]
        order = []
        checked = []
        collective = dist.all_to_all_single

        def record(*args, **kwargs):
            assert kwargs["async_op"]
            order.append("exchange")
            return collective(*args, **kwargs)

        with patch.object(dist, "all_to_all_single", side_effect=record):
            for step in range(6):
                plan = MuonShardPlan(pg, shapes, [(step + i // 2) % 3 for i in range(3)], dims,
                                     contiguous_shards=bool(step % 2))
                values = [((torch.arange(torch.tensor(s).prod()).reshape(s) % 29) + step).bfloat16() for s in shapes]
                local = [v.chunk(3, dim=d)[rank] for v, d in zip(values, dims)]

                def compute(matrices, plan=plan, refs=values):
                    assert all(torch.equal(v, refs[i]) for v, i in zip(matrices, plan.owned))
                    # The first output can alias its dispatch slot.
                    updates = []
                    for matrix, i in zip(matrices, plan.owned):
                        value = matrix if i == 0 else matrix + matrix.flatten()[0]
                        updates.append(value.mT.contiguous().mT if i == 2 else value)
                    return updates

                def apply(updates, step=step, refs=values):
                    for i, (actual, v, dim) in enumerate(zip(updates, refs, dims)):
                        if step % 2:
                            assert actual.is_contiguous()
                        want = v if i == 0 else v + v.flatten()[0]
                        assert torch.equal(actual, want.chunk(3, dim=dim)[rank])
                    checked.append(step)

                if step % 2 and step != 3:
                    def prepare(shards, source=local):
                        for dest, value in zip(shards, source, strict=True):
                            assert dest.is_contiguous()
                            dest.copy_(value)

                    pipeline.submit_prepacked(plan, values[0].device, prepare=prepare, compute=compute, apply=apply)
                else:
                    pipeline.submit(plan, local, compute=compute, apply=apply,
                                    during_first_gather=lambda: order.append("local"))
            pipeline.finish()
        assert checked == list(range(6))
        assert order == ["exchange", "local"] + ["exchange"] * 11
        with pytest.raises(ValueError, match="equal nonempty"):
            MuonShardPlan(pg, [(2, 8)], [0], [0])
        # A failed user callback must join its submitted dispatch before releasing scratch.
        plan = MuonShardPlan(pg, [(3, 4)] * 3, [0, 1, 2], [0] * 3)
        def fail(_):
            raise RuntimeError("owner failed")
        pipeline.submit(plan, [torch.ones(1, 4, dtype=torch.bfloat16)] * 3, compute=fail, apply=lambda _: None)
        with pytest.raises(RuntimeError, match="owner failed"):
            pipeline.finish()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_owner_dispatch_compute_return(tmp_path):
    mp.start_processes(_exercise, args=((tmp_path / "store").as_uri(),), nprocs=3, start_method="fork")


def _exercise_paired(rank, rendezvous, prepacked, precompute):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        pg = dist.group.WORLD
        pipeline = DistributedMegaMuon(pg, paired_exchange=True)
        collective = dist.all_to_all_single
        checked = []
        computed = []
        submitted = []

        def record(*args, **kwargs):
            submitted.append(sum(args[3]))
            return collective(*args, **kwargs)

        with patch.object(dist, "all_to_all_single", side_effect=record):
            for i, contiguous in enumerate((True, True, True, True, False, True, True)):
                shapes, axes = [(5, 8), (2, 6, 3)], [1, 1]
                owners = [(i // 2) % 2, (i + 1) % 2]
                plan = MuonShardPlan(pg, shapes, owners, axes, contiguous_shards=contiguous)
                full = [(torch.arange(torch.tensor(shape).prod()).view(shape) + i).bfloat16() for shape in shapes]
                shards = [matrix.chunk(2, dim=axis)[rank] for matrix, axis in zip(full, axes)]

                def compute(inputs, expected=full, plan=plan, step=i):
                    assert all(torch.equal(x, expected[j]) for x, j in zip(inputs, plan.owned, strict=True))
                    computed.append(step)
                    # The return casts FP32 to BF16 on both local and remote shards.
                    return [x.float() + 0.101 for x in inputs]

                def apply(updates, step=i, expected=shards):
                    assert all(u.dtype == torch.bfloat16 and torch.equal(u, (v.float() + 0.101).bfloat16())
                               for u, v in zip(updates, expected, strict=True))
                    checked.append(step)

                if prepacked and contiguous and i != 3:
                    def prepare(views, values=shards):
                        for view, value in zip(views, values, strict=True):
                            assert view.is_contiguous()
                            view.copy_(value)

                    pipeline.submit_prepacked(plan, full[0].device, prepare=prepare, compute=compute, apply=apply)
                else:
                    pipeline.submit(plan, shards, compute=compute, apply=apply)
                if precompute:
                    before = len(submitted)
                    assert pipeline.precompute_ready() == contiguous
                    assert not pipeline.precompute_ready()
                    assert len(submitted) == before
                    if contiguous and plan.owned:
                        assert computed[-1] == i
            pipeline.finish()
            assert not pipeline.precompute_ready()
            pipeline.finish()
        assert checked == list(range(7))
        assert len(submitted) == 12
        pipeline_ref = ref(pipeline)
        del pipeline
        assert pipeline_ref() is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("prepacked", [False, True])
@pytest.mark.parametrize("precompute", [False, True])
def test_paired_owner_exchange_through_layout_transitions(tmp_path, prepacked, precompute):
    mp.start_processes(_exercise_paired, args=((tmp_path / "store").as_uri(), prepacked, precompute), nprocs=2,
                       start_method="fork")
