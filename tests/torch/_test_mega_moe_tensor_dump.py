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
"""Two-rank Torch worker for one MegaMoe forward Kernel Tensor dumper."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401  # pylint: disable=unused-import

from hyper_multicore import MegaMoeExperts
from hyper_multicore.diagnostics import profiler, schedule
from hyper_multicore.diagnostics import dumper as dump_api
from tests.common.multicore.owned_mega_moe import OwnedMegaMoeExperts as _MegaMoeExperts
from tests.torch import _test_mega_moe as common


_DUMP_TENSORS = (
    "target",
    "src",
    "up_proj_weight",
    "up_proj_glist",
    "up_proj_y",
    "swiglu_out",
    "down_proj_weight",
    "down_proj_glist",
    "down_proj_y",
    "combine_out",
)


def _build_layer(shape: common.MoeShape) -> MegaMoeExperts:
    """Construct the small representative two-rank MegaMoe layer."""
    return _MegaMoeExperts(
        hidden_size=shape.hidden_size,
        intermediate_size=shape.intermediate_size,
        num_experts=shape.num_experts,
        top_k=shape.top_k,
        dispatch_mode=os.getenv("HP_MEGA_MOE_DISPATCH_MODE", "push"),
        ep_group=dist.group.WORLD,
    ).to(device=common.DEVICE, dtype=torch.bfloat16)


def test_mega_moe_forward_tensor_dump_worker() -> None:
    """Feature: MegaKernel diagnostics.
    Description: Warm up, synchronize ranks and dump one small forward invocation.
    Expectation: Mega moe forward tensor dump worker.
    """
    shape = common.MoeShape()
    topk_ids, topk_weights, tokens_per_expert = common.make_balanced_route(shape)
    hidden_states, _ = common.make_data(shape)
    layer = _build_layer(shape)
    result_dir = os.getenv("HP_MEGA_MOE_DUMP_RESULT_DIR")
    if not result_dir:
        raise ValueError("HP_MEGA_MOE_DUMP_RESULT_DIR must name the dump output directory")
    config = dump_api.DumpConfig(
        result_dir, kernel_names="mega_moe", tensor_names=_DUMP_TENSORS, directions="forward", ranks=0,
    )
    capture_schedule = schedule(wait=0, warmup=0, active=1, repeat=1)
    try:
        with torch.no_grad():
            layer(hidden_states, topk_ids, topk_weights, tokens_per_expert=tokens_per_expert)
            torch.npu.synchronize()
            dist.barrier()
            with dump_api.dump(config, schedule=capture_schedule) as dumper:
                layer(hidden_states, topk_ids, topk_weights, tokens_per_expert=tokens_per_expert)
                dumper.step()
        if common.RANK == 0:
            manifest_path = dumper.last_manifest_paths[0]
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            tensors = manifest["invocations"][0]["tensors"]
            names = {item["name"] for item in tensors}
            assert names == set(_DUMP_TENSORS), (
                f"unexpected dump tensors: expected={set(_DUMP_TENSORS)}, got={names}"
            )
            assert manifest["schemaVersion"] == 5, (
                f"unexpected manifest schema: expected=5, got={manifest['schemaVersion']}"
            )
            assert manifest["tensorSerialization"] == "torch.save", (
                f"unexpected Tensor serialization: {manifest['tensorSerialization']}"
            )
            assert manifest["tensorFileLayout"] == "stage_only", (
                f"unexpected Tensor file layout: {manifest['tensorFileLayout']}"
            )
            assert manifest["invocations"][0]["kernelName"] == "mega_moe", (
                f"unexpected kernel name: {manifest['invocations'][0]['kernelName']}"
            )
            swiglu_ports = [
                (port["stage"], port["io"], port["index"])
                for item in tensors
                if item["name"] == "swiglu_out"
                for port in item["ports"]
            ]
            expected_swiglu_ports = [("SwiGLU", "output", 0), ("GMM2", "input", 0)]
            assert swiglu_ports == expected_swiglu_ports, (
                f"unexpected swiglu ports: expected={expected_swiglu_ports}, got={swiglu_ports}"
            )
            invocation_dir = manifest_path.parent / "invocation_000000_forward"
            assert not (invocation_dir / "before").exists(), f"unexpected before directory: {invocation_dir}"
            assert not (invocation_dir / "after").exists(), f"unexpected after directory: {invocation_dir}"
            for metadata in tensors:
                primary_path = manifest_path.parent / metadata["file"]
                assert metadata["file"] == metadata["ports"][0]["file"], (
                    f"primary file does not reference the first stage port: metadata={metadata}"
                )
                for port in metadata["ports"]:
                    stage_path = manifest_path.parent / port["file"]
                    assert stage_path.is_file(), f"missing stage file: path={stage_path}"
                    assert primary_path.samefile(stage_path), (
                        f"stage ports do not share storage: primary={primary_path}, stage={stage_path}"
                    )
                payload = torch.load(primary_path, map_location="cpu", weights_only=True)
                assert list(payload.shape) == metadata["actualShape"], (
                    f"shape mismatch for {metadata['name']}: "
                    f"expected={metadata['actualShape']}, got={list(payload.shape)}"
                )
                assert torch.isfinite(payload).all().item(), (
                    f"non-finite dump for {metadata['name']}: payload={payload}"
                )
                assert str(payload.dtype).removeprefix("torch.") == metadata["storedDtype"], (
                    f"dtype mismatch for {metadata['name']}: "
                    f"expected={metadata['storedDtype']}, got={payload.dtype}"
                )
            print(f"MEGA_KERNEL_TENSOR_DUMP={manifest_path}")
    finally:
        layer.close()
    dist.barrier()


def test_mega_moe_forward_task_tensor_dump_worker() -> None:
    """Feature: MegaKernel diagnostics.
    Description: Dump task-local SwiGLU inputs and outputs from one forward invocation.
    Expectation: Mega moe forward l1 tensor dump worker.
    """
    shape = common.MoeShape()
    topk_ids, topk_weights, tokens_per_expert = common.make_balanced_route(shape)
    hidden_states, _ = common.make_data(shape)
    layer = _build_layer(shape)
    result_dir = os.getenv("HP_MEGA_MOE_DUMP_RESULT_DIR")
    if not result_dir:
        raise ValueError("HP_MEGA_MOE_DUMP_RESULT_DIR must name the dump output directory")
    config = dump_api.DumpConfig(
        result_dir,
        level="task",
        kernel_names="mega_moe",
        stages="SwiGLU",
        directions="forward",
        ranks=0,
        io=("input", "output"),
        device_memory_budget_mb=32,
    )
    capture_schedule = schedule(wait=0, warmup=0, active=1, repeat=1)
    try:
        with torch.no_grad():
            layer(hidden_states, topk_ids, topk_weights, tokens_per_expert=tokens_per_expert)
            torch.npu.synchronize()
            dist.barrier()
            with dump_api.dump(config, schedule=capture_schedule) as dumper:
                layer(hidden_states, topk_ids, topk_weights, tokens_per_expert=tokens_per_expert)
                dumper.step()
        if common.RANK == 0:
            manifest_path = dumper.last_manifest_paths[0]
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            invocation = manifest["invocations"][0]
            tasks = invocation["tasks"]
            assert manifest["level"] == "task", f"unexpected dump level: {manifest['level']}"
            assert manifest["schemaVersion"] == 5, (
                f"unexpected manifest schema: expected=5, got={manifest['schemaVersion']}"
            )
            assert manifest["tensorSerialization"] == "torch.save", (
                f"unexpected Tensor serialization: {manifest['tensorSerialization']}"
            )
            assert manifest["tensorFileLayout"] == "stage_only", (
                f"unexpected Tensor file layout: {manifest['tensorFileLayout']}"
            )
            assert manifest["capturePhaseSemantics"] == "task_boundary", (
                f"unexpected capture semantics: {manifest['capturePhaseSemantics']}"
            )
            assert tasks, "Task dump did not export any SwiGLU tasks"
            assert len({task["taskId"] for task in tasks}) == len(tasks), (
                f"Task IDs are not unique: tasks={tasks}"
            )
            for task in tasks:
                assert task["stage"] == "SwiGLU", f"unexpected Task stage: task={task}"
                assert task["coreType"] == "AIV", f"unexpected Task core type: task={task}"
                assert (manifest_path.parent / task["metadataFile"]).is_file(), (
                    f"missing task metadata: task={task}"
                )
                tensors = {(item["io"], item["index"]): item for item in task["tensors"]}
                assert set(tensors) == {("input", 0), ("output", 0)}, (
                    f"unexpected SwiGLU task tensors: tensors={tensors}"
                )
                task_values = {}
                for (io, _), metadata in tensors.items():
                    payload = torch.load(
                        manifest_path.parent / metadata["file"],
                        map_location="cpu",
                        weights_only=True,
                    )
                    task_values[io] = payload
                    assert list(payload.shape) == metadata["storedShape"], (
                        f"stored shape mismatch: metadata={metadata}, shape={payload.shape}"
                    )
                    assert torch.isfinite(payload).all().item(), (
                        f"non-finite Task payload: metadata={metadata}, payload={payload}"
                    )
                    assert str(payload.dtype).removeprefix("torch.") == metadata["storedDtype"], (
                        f"stored dtype mismatch: metadata={metadata}, dtype={payload.dtype}"
                    )
                    expected_width = shape.intermediate_size * (2 if io == "input" else 1)
                    assert payload.shape[1] == expected_width, (
                        f"unexpected SwiGLU {io} width: expected={expected_width}, got={payload.shape[1]}"
                    )
                gate, up = task_values["input"].float().chunk(2, dim=-1)
                torch.testing.assert_close(task_values["output"].float(), torch.nn.functional.silu(gate) * up,
                                           rtol=2e-2, atol=5e-3,
                                           msg=f"rank={common.RANK}: incorrect Task SwiGLU task snapshot: {task}")
            print(f"MEGA_KERNEL_L1_TENSOR_DUMP={manifest_path}")
    finally:
        layer.close()
    dist.barrier()


def _backward_result(layer, hidden_states, topk_ids, topk_weights, tokens_per_expert, grad_output):
    """Return output and gradients from one complete training invocation."""
    source = hidden_states.detach().clone().requires_grad_()
    output = layer(source, topk_ids, topk_weights, tokens_per_expert=tokens_per_expert)
    gradients = torch.autograd.grad(output, (source, *layer.parameters()), grad_outputs=grad_output)
    return (output, *gradients)


def test_mega_moe_backward_diagnostics_worker() -> None:
    """Keep outputs and gradients unchanged while collecting backward traces and snapshots."""
    shape = common.MoeShape()
    ids, weights, counts = common.make_balanced_route(shape)
    hidden, upstream = common.make_data(shape)
    layer = _build_layer(shape)
    root = Path(os.environ["HP_MEGA_MOE_DUMP_RESULT_DIR"])
    try:
        expected = _backward_result(layer, hidden, ids, weights, counts, upstream)
        torch.npu.synchronize()
        dist.barrier()
        with profiler.profile() as capture:
            actual = _backward_result(layer, hidden, ids, weights, counts, upstream)
        trace = capture.export_chrome_trace(root / f"rank{common.RANK}-trace.json")
        assert {item["direction"] for item in trace["megaKernelCycleTrace"]["invocations"]} == {"forward", "backward"}
        assert trace["megaKernelCycleTrace"]["droppedRecordCount"] == 0
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)
        for level in dump_api.DumpLevel:
            options = {"stages": "SwiGLUGrad", "io": "output"} if level is dump_api.DumpLevel.TASK else {}
            config = dump_api.DumpConfig(
                root / level.value, level=level, directions="backward", ranks=0, tensor_names="swiglu_out", **options,
            )
            with dump_api.dump(config) as session:
                actual = _backward_result(layer, hidden, ids, weights, counts, upstream)
            for result, reference in zip(actual, expected):
                torch.testing.assert_close(result, reference)
            if common.RANK == 0:
                manifest_path, = session.last_manifest_paths
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                invocation, = manifest["invocations"]
                assert invocation["direction"] == "backward"
                tensors = (invocation["tensors"] if level is dump_api.DumpLevel.KERNEL else
                           [tensor for task in invocation["tasks"] for tensor in task["tensors"]])
                assert tensors, f"no {level.value} backward snapshots"
                for tensor in tensors:
                    payload = torch.load(manifest_path.parent / tensor["file"], weights_only=True)
                    assert torch.isfinite(payload).all().item()
    finally:
        layer.close()
    dist.barrier()
