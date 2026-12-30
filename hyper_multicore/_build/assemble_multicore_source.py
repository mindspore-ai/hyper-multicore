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
"""Assemble the isolated Multicore operator closure from pinned sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

from _hyper_multicore_bootstrap import load_module
from prepare_dependencies import dependency_revisions, load_dependency_locks, verify_git_dependency


_ALL_OPERATORS = load_module("soc_selection").operator_bases("full")
_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCK_PATH = Path(__file__).with_name("dependencies.lock.json")
_MULTICORE_OPS = _REPO_ROOT / "hyper_multicore" / "ops"
_SHMEM_CCSRC = _REPO_ROOT / "hyper_multicore" / "shmem" / "ccsrc"
_OPS_NN_PATHS = (
    "activation/swi_glu/op_kernel",
    "activation/swi_glu_grad/op_kernel",
    "norm/rms_norm/op_kernel",
    "norm/rms_norm_grad/op_kernel",
    "index/linear_index/op_host/op_api",
)
_PERMUTE_GRAD = "moe/moe_token_permute_grad/op_kernel/moe_token_permute_grad.h"
_TOKEN_PERMUTE = "moe/moe_init_routing_v2/op_kernel/arch35"
_TOKEN_UNPERMUTE = "moe/moe_init_routing_v2_grad/op_kernel/arch35"
_OPS_TRANSFORMER_PATHS = ("gmm/grouped_matmul/op_kernel", _PERMUTE_GRAD)
_KERNEL_INCLUDES = "common/inc/op_kernel"
_MX_QUANT = "dynamic_mx_quant_with_dual_axis"
_MX_QUANT_TAIL_AXIS = "dynamic_mx_quant"
_MX_ANTI_QUANT = "anti_mx_quant"
_MX_SWIGLU = "swiglu_group_quant_with_dual_axis"
_MX_SWIGLU_GRAD = "swiglu_backward_group_quant_with_dual_axis"
_MX_DENSE_SWIGLU_GRAD = "swiglu_backward_mx_quant_with_dual_axis"
_MX_BMM = "matmul/quant_batch_matmul_v3/op_kernel/arch35"
_MX_OPS_NN_PATHS = (
    _KERNEL_INCLUDES,
    f"quant/{_MX_QUANT}/op_kernel/arch35",
    f"quant/{_MX_QUANT_TAIL_AXIS}/op_kernel/arch35",
    f"quant/{_MX_ANTI_QUANT}/op_kernel/arch35",
    f"quant/{_MX_DENSE_SWIGLU_GRAD}/op_kernel/arch35",
    f"activation/{_MX_SWIGLU}/op_kernel/arch35",
    _MX_BMM,
)
_OPS_TRANSFORMER_MHC_PATHS = (
    "common/include",
    "mhc/mhc_post/op_kernel/arch22",
    "mhc/mhc_post_backward/op_kernel/arch22",
    "mhc/mhc_pre_sinkhorn/op_kernel",
    "mhc/mhc_pre_sinkhorn/op_host/op_tiling",
    "mhc/mhc_pre_sinkhorn_backward/op_kernel/arch22",
    "mhc/mhc_pre_sinkhorn_backward/op_host/op_tiling",
)
_HYPER_OPERATORS = (
    "hyper_mega_moe",
    "hyper_mega_moe_grad",
    "hyper_mega_gate",
    "hyper_mega_gate_grad",
    "hyper_mega_moe_mxfp8",
    "hyper_mega_moe_mxfp8_grad",
)


def _parse_args() -> argparse.Namespace:
    """Parse the isolated source assembly contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops-nn-source")
    parser.add_argument("--ops-transformer-source", required=True)
    parser.add_argument("--architecture", choices=("arch22", "arch35"))
    parser.add_argument("--operators", type=lambda value: tuple(value.split(",")), default=_ALL_OPERATORS)
    parser.add_argument("--route-sort-headers", action="store_true")
    parser.add_argument("--ops-tensor-source", help="Locked Blaze source for the arch35 task adapters")
    parser.add_argument("--work-dir", required=True)
    return parser.parse_args()


def _export_route_sort_headers(args: argparse.Namespace) -> None:
    """Export the common and routing headers used by the lightweight build."""
    revisions = dependency_revisions(load_dependency_locks(_LOCK_PATH)["ops_transformer"])
    source = Path(args.ops_transformer_source).resolve()
    target = Path(args.work_dir)
    for name in ("token_permute", "mhc"):
        verify_git_dependency(revisions[name], source, dependency_name=f"ops_transformer.{name}")
    _export_git_tree(source, target, revisions["token_permute"]["commit"], (_TOKEN_PERMUTE,))
    _export_git_tree(source, target / "shared", revisions["mhc"]["commit"], ("common/include",))
    shutil.move(target / _TOKEN_PERMUTE, target / "moe_init_routing_v2")


def _validate_selection(args: argparse.Namespace) -> None:
    """Require the source sets used by the selected device operators."""
    if not args.architecture or not args.ops_nn_source:
        raise ValueError("operator assembly requires --architecture and --ops-nn-source")
    if not set(args.operators).issubset(_ALL_OPERATORS):
        raise ValueError(f"Unknown operators: {args.operators}")
    moe = any(op.startswith("hyper_mega_moe") for op in args.operators)
    if (args.architecture == "arch35" and moe) != bool(args.ops_tensor_source):
        raise ValueError("--ops-tensor-source is required only for arch35 MegaMoE")


def main() -> int:
    """Verify, export, adapt, and compose the selected kernel sources."""
    args = _parse_args()
    if args.route_sort_headers:
        _export_route_sort_headers(args)
        return 0
    _validate_selection(args)
    lock = load_dependency_locks(_LOCK_PATH)
    nn_revisions = dependency_revisions(lock["ops_nn"])
    transformer_revisions = dependency_revisions(lock["ops_transformer"])
    ops_nn_source = Path(args.ops_nn_source).resolve()
    ops_transformer_source = Path(args.ops_transformer_source).resolve()
    ops_tensor_source = Path(args.ops_tensor_source).resolve() if args.ops_tensor_source else None
    work_dir = Path(args.work_dir).resolve()
    _validate_new_work_dir(
        work_dir,
        (ops_nn_source, ops_transformer_source, *((ops_tensor_source,) if ops_tensor_source else ())),
    )

    nn_common = nn_revisions["common"]
    verify_git_dependency(nn_common, ops_nn_source, dependency_name="ops_nn.common")
    verify_git_dependency(
        transformer_revisions["gmm"],
        ops_transformer_source,
        dependency_name="ops_transformer.gmm",
    )
    verify_git_dependency(
        transformer_revisions["mhc"],
        ops_transformer_source,
        dependency_name="ops_transformer.mhc",
    )
    if ops_tensor_source is not None:
        verify_git_dependency(lock["ops_tensor"], ops_tensor_source, dependency_name="ops_tensor")

    ops_nn_copy = work_dir / "adapter-inputs" / "ops-nn"
    transformer_copy = work_dir / "adapter-inputs" / "ops-transformer"
    transformer_mhc_copy = work_dir / "adapter-inputs" / "ops-transformer-mhc"
    _export_git_tree(
        ops_nn_source,
        ops_nn_copy,
        nn_common["commit"],
        _OPS_NN_PATHS + ((_KERNEL_INCLUDES,) if ops_tensor_source else ()),
    )
    _export_git_tree(
        ops_transformer_source,
        transformer_copy,
        transformer_revisions["gmm"]["commit"],
        _OPS_TRANSFORMER_PATHS,
    )
    _export_git_tree(
        ops_transformer_source,
        transformer_mhc_copy,
        transformer_revisions["mhc"]["commit"],
        _OPS_TRANSFORMER_MHC_PATHS if "hyper_mega_mhc" in args.operators else ("common/include",),
    )
    _apply_locked_adapters(ops_nn_copy, nn_common, architecture=args.architecture)
    _apply_locked_adapters(transformer_copy, transformer_revisions["gmm"], architecture=args.architecture)
    if "hyper_mega_mhc" in args.operators:
        _apply_locked_adapters(transformer_mhc_copy, transformer_revisions["mhc"])

    source_root = work_dir / "source"
    _compose_hyper_multicore_ops(
        source_root,
        ops_nn_copy,
        transformer_copy,
        transformer_mhc_copy,
        operators=args.operators,
    )
    if "hyper_mega_moe" in args.operators:
        _add_situ_sources(ops_nn_source, source_root, nn_revisions["situ"], args.architecture)
    if ops_tensor_source is not None:
        token_permute = transformer_revisions["token_permute"]
        verify_git_dependency(token_permute, ops_transformer_source, dependency_name="ops_transformer.token_permute")
        unpermute_copy = work_dir / "adapter-inputs" / "token-unpermute"
        _export_git_tree(ops_transformer_source, unpermute_copy, token_permute["commit"], (_TOKEN_UNPERMUTE,))
        _apply_locked_adapters(unpermute_copy, token_permute, architecture="arch35")
        shutil.copytree(unpermute_copy / _TOKEN_UNPERMUTE, source_root / "arch35" / "moe_init_routing_v2_grad")
        tensor_copy = work_dir / "adapter-inputs" / "ops-tensor"
        _export_git_tree(ops_tensor_source, tensor_copy, lock["ops_tensor"]["commit"], ("include/blaze",))
        _apply_locked_adapters(tensor_copy, lock["ops_tensor"], architecture="arch35")
        nn_mxfp8 = nn_revisions["mxfp8"]
        swiglu_grad = nn_revisions["mxfp8_swiglu_grad"]
        mxfp8_copy = _prepare_mxfp8_sources(ops_nn_source, work_dir / "adapter-inputs", nn_mxfp8, swiglu_grad)
        _compose_arch35_sources(source_root, ops_nn_copy, mxfp8_copy, tensor_copy, {
            "ops_nn": nn_common, "ops_nn_mxfp8": nn_mxfp8, "ops_nn_swiglu_grad": swiglu_grad,
            "ops_tensor": lock["ops_tensor"], "token_unpermute": token_permute,
        })
    _require_assembled_files(source_root, operators=args.operators)
    print(json.dumps({"source_root": str(source_root)}, sort_keys=True))
    return 0


def _add_situ_sources(ops_nn_source: Path, source_root: Path, revision: dict, architecture: str) -> None:
    """Prepare the BF16 MegaMoE activation headers only for kernels that use them."""
    verify_git_dependency(revision, ops_nn_source, dependency_name="ops_nn.situ")
    situ_copy = source_root.parent / "adapter-inputs" / "ops-nn-situ"
    situ_paths = ("activation/situ_glu/op_kernel", "activation/situ_glu_grad/op_kernel")
    _export_git_tree(ops_nn_source, situ_copy, revision["commit"], situ_paths)
    _apply_locked_adapters(situ_copy, revision, architecture=architecture)
    for operator in ("hyper_mega_moe", "hyper_mega_moe_grad"):
        kernel = source_root / operator / "op_kernel"
        for name in ("situ_glu", "situ_glu_grad"):
            (kernel / name).mkdir()
            shutil.copy2(situ_copy / "activation" / name / "op_kernel" / f"{name}.hpp", kernel / name)


def _prepare_mxfp8_sources(source: Path, inputs: Path, mxfp8: dict[str, Any], swiglu_grad: dict[str, Any]) -> Path:
    """Combine both locked ops-nn revisions before applying their shared worker and tile-order patches."""
    verify_git_dependency(mxfp8, source, dependency_name="ops_nn.mxfp8")
    verify_git_dependency(swiglu_grad, source, dependency_name="ops_nn.mxfp8_swiglu_grad")
    target = inputs / "ops-nn-mxfp8"
    grad_source = inputs / "ops-nn-swiglu-grad"
    grad_path = f"activation/{_MX_SWIGLU_GRAD}/op_kernel/arch35"
    _export_git_tree(source, target, mxfp8["commit"], _MX_OPS_NN_PATHS)
    _export_git_tree(source, grad_source, swiglu_grad["commit"], (grad_path,))
    shutil.copytree(grad_source / grad_path, target / grad_path)
    _apply_locked_adapters(target, mxfp8, architecture="arch35")
    return target


def _compose_arch35_sources(source_root: Path, ops_nn: Path, mxfp8: Path, ops_tensor: Path,
                            sources: dict[str, Any]) -> None:
    """Share upstream arch35 mathematics without vendoring a second implementation.

    The task adapters may change logical worker identity and entry boundaries;
    mathematical kernels and relative includes are exported from locked Git trees.
    The manifest describes actual build input, including any locked adapters.
    """
    target = source_root / "arch35"
    shutil.copytree(ops_tensor / "include" / "blaze", target / "include" / "blaze")
    shutil.copytree(ops_nn / "activation/swi_glu_grad/op_kernel/arch35", target / "swi_glu_grad/arch35")
    shutil.copytree(ops_nn / _KERNEL_INCLUDES, target / "swi_glu_grad" / "inc")
    for operator in (_MX_QUANT, _MX_QUANT_TAIL_AXIS, _MX_ANTI_QUANT, _MX_DENSE_SWIGLU_GRAD):
        shutil.copytree(mxfp8 / "quant" / operator / "op_kernel/arch35", target / operator / "arch35")
        shutil.copytree(mxfp8 / _KERNEL_INCLUDES, target / operator / "inc")
    for operator in (_MX_SWIGLU, _MX_SWIGLU_GRAD):
        shutil.copytree(mxfp8 / "activation" / operator / "op_kernel/arch35", target / operator / "arch35")
    bmm = target / "quant_batch_matmul_v3"
    bmm.mkdir()
    for name in ("qbmm_mx_without_batch_tensor_api_blaze.h", "qbmm_mx_l0c_pingpong.h",
                 "quant_batch_matmul_v3_tiling_data.h"):
        shutil.copy2(mxfp8 / _MX_BMM / name, bmm / name)
    # GroupQuant uses ../../inc from its arch35 headers.
    shutil.copytree(mxfp8 / _KERNEL_INCLUDES, target / "inc")
    files = {str(path.relative_to(target)): _sha256(path)
             for path in sorted(target.rglob("*")) if path.is_file()}
    manifest = {"components": {name: {"commit": source["commit"], "patches": source.get("patches", [])}
                               for name, source in sources.items()},
                "files": files}
    (target / "sources.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validate_new_work_dir(work_dir: Path, inputs: tuple[Path, ...]) -> None:
    """Reject broad, existing, or source-overlapping output paths."""
    protected = {Path("/").resolve(), _REPO_ROOT.resolve(), _REPO_ROOT.parent.resolve(), *inputs}
    if work_dir in protected or any(work_dir == path.parent for path in inputs):
        raise ValueError(f"Refusing unsafe multicore work directory: {work_dir}")
    if work_dir.exists():
        raise ValueError(f"Multicore work directory must not already exist: {work_dir}")
    work_dir.mkdir(parents=True)


def _export_git_tree(
    source_root: Path,
    destination_root: Path,
    commit: str,
    relative_paths: tuple[str, ...],
) -> None:
    """Export selected committed files from one verified dependency revision."""
    if destination_root.exists():
        raise ValueError(f"Git export destination already exists: {destination_root}")
    destination_root.mkdir(parents=True)
    command = ["git", "archive", "--format=tar", commit, *relative_paths]
    with tempfile.TemporaryFile() as archive_file:
        result = subprocess.run(
            command,
            cwd=source_root,
            check=False,
            stdout=archive_file,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            raise ValueError(
                f"Failed to export locked dependency {source_root} at {commit}: {result.stderr.strip()}"
            )
        archive_file.seek(0)
        with tarfile.open(fileobj=archive_file, mode="r:") as source:
            _validate_tar_members(source.getmembers())
            source.extractall(destination_root)


def _apply_locked_adapters(
    source_root: Path, dependency_lock: dict[str, Any], *, architecture: str | None = None,
) -> None:
    """Verify and apply fusion adapters only to the isolated source copy."""
    for adapter in dependency_lock.get("patches", []):
        if adapter.get("architectures") and architecture not in adapter["architectures"]:
            continue
        adapter_path = (_REPO_ROOT / adapter["path"]).resolve()
        actual_hash = _sha256(adapter_path)
        if actual_hash != adapter["sha256"]:
            raise ValueError(
                f"Adapter hash mismatch for {adapter_path}: expected={adapter['sha256']}, actual={actual_hash}"
            )
        allow_zero_context = adapter.get("allow_zero_context", False)
        _run_git_apply(source_root, adapter_path, check_only=True, allow_zero_context=allow_zero_context)
        _run_git_apply(source_root, adapter_path, check_only=False, allow_zero_context=allow_zero_context)
        _run_git_apply(
            source_root,
            adapter_path,
            check_only=True,
            reverse=True,
            allow_zero_context=allow_zero_context,
        )


def _run_git_apply(
    source_root: Path,
    adapter_path: Path,
    check_only: bool,
    reverse: bool = False,
    allow_zero_context: bool = False,
) -> None:
    """Run Git's patch parser against one isolated source copy."""
    command = ["git", "apply", "--ignore-space-change"]
    if allow_zero_context:
        command.append("--unidiff-zero")
    if reverse:
        command.append("--reverse")
    if check_only:
        command.append("--check")
    command.append(str(adapter_path))
    environment = os.environ.copy()
    environment["GIT_CEILING_DIRECTORIES"] = str(source_root.parent)
    result = subprocess.run(
        command,
        cwd=source_root,
        env=environment,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        phase = "reverse check" if reverse else "check" if check_only else "apply"
        raise ValueError(f"Adapter {phase} failed for {adapter_path}: {result.stdout.strip()}")


def _compose_hyper_multicore_ops(
    source_root: Path,
    ops_nn_copy: Path,
    transformer_copy: Path,
    transformer_mhc_copy: Path,
    *, operators: tuple[str, ...] = _ALL_OPERATORS,
) -> None:
    """Compose HP operator code with selected adapted upstream kernel sources."""
    shutil.copytree(_MULTICORE_OPS / "runtime", source_root / "runtime")
    shutil.copytree(_MULTICORE_OPS / "common", source_root / "common")
    shutil.copy2(transformer_copy / _PERMUTE_GRAD,
                 source_root / "common" / "mega_moe" / "adapters" / "arch35" / "moe_token_permute_grad.h")
    shmem_root = source_root / "shmem"
    shmem_root.mkdir(parents=True)
    (shmem_root / "cann").mkdir()
    shutil.copy2(_SHMEM_CCSRC / "cann" / "device.h", shmem_root / "cann" / "device.h")
    shutil.copy2(_SHMEM_CCSRC / "cann" / "signal.h", shmem_root / "cann" / "signal.h")
    shutil.copytree(_SHMEM_CCSRC / "data_plane", shmem_root / "data_plane")
    shutil.copytree(
        transformer_mhc_copy / "common" / "include",
        source_root / "ops_transformer_common",
    )
    selected = {base.removesuffix("_route") for base in operators}
    for operator_name in _HYPER_OPERATORS:
        if operator_name.removesuffix("_grad") not in selected:
            continue
        operator_root = source_root / operator_name
        shutil.copytree(_MULTICORE_OPS / operator_name, operator_root)
        if operator_name == "hyper_mega_gate":
            shutil.copytree(_MULTICORE_OPS / "runtime", operator_root / "op_kernel" / "runtime")
            continue
        if operator_name in ("hyper_mega_moe_mxfp8", "hyper_mega_moe_mxfp8_grad"):
            # Share host ABI; MX device code is registered only for arch35.
            continue
        if operator_name == "hyper_mega_gate_grad":
            shutil.copytree(_MULTICORE_OPS / "runtime", operator_root / "op_kernel" / "runtime")
            shutil.copytree(
                ops_nn_copy / "index" / "linear_index" / "op_host" / "op_api",
                operator_root / "op_host" / "op_api" / "linear_index",
            )
            continue
        shutil.copytree(_MULTICORE_OPS / "runtime", operator_root / "op_kernel" / "runtime")
        shutil.copytree(_MULTICORE_OPS / "common", operator_root / "op_kernel" / "common")
        shutil.copytree(
            ops_nn_copy / "activation" / "swi_glu" / "op_kernel",
            operator_root / "op_kernel" / "swi_glu",
        )
        shutil.copytree(
            transformer_copy / "gmm" / "grouped_matmul" / "op_kernel",
            operator_root / "op_kernel" / "grouped_matmul",
        )
    if "hyper_mega_moe" in operators:
        shutil.copytree(
            ops_nn_copy / "activation" / "swi_glu_grad" / "op_kernel",
            source_root / "hyper_mega_moe_grad" / "op_kernel" / "swi_glu_grad",
        )
    if "hyper_mega_mhc" not in operators:
        return
    mhc_root = source_root / "hyper_mega_mhc"
    shutil.copytree(_MULTICORE_OPS / "hyper_mega_mhc", mhc_root)
    shutil.copytree(_MULTICORE_OPS / "runtime", mhc_root / "op_kernel" / "runtime")
    shutil.copytree(
        ops_nn_copy / "norm" / "rms_norm" / "op_kernel",
        mhc_root / "op_kernel" / "rms_norm",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_post" / "op_kernel" / "arch22",
        mhc_root / "op_kernel" / "mhc_post",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_pre_sinkhorn" / "op_kernel",
        mhc_root / "op_kernel" / "mhc_pre_sinkhorn",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_pre_sinkhorn" / "op_host" / "op_tiling",
        mhc_root / "op_host" / "mhc_pre_sinkhorn_tiling",
    )

    mhc_grad_root = source_root / "hyper_mega_mhc_grad"
    shutil.copytree(_MULTICORE_OPS / "hyper_mega_mhc_grad", mhc_grad_root)
    shutil.copytree(_MULTICORE_OPS / "runtime", mhc_grad_root / "op_kernel" / "runtime")
    shutil.copytree(
        ops_nn_copy / "norm" / "rms_norm_grad" / "op_kernel",
        mhc_grad_root / "op_kernel" / "rms_norm_grad",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_post_backward" / "op_kernel" / "arch22",
        mhc_grad_root / "op_kernel" / "mhc_post_backward",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_pre_sinkhorn_backward" / "op_kernel",
        mhc_grad_root / "op_kernel" / "mhc_pre_sinkhorn_backward",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_pre_sinkhorn_backward" / "op_host" / "op_tiling",
        mhc_grad_root / "op_host" / "mhc_pre_sinkhorn_backward_tiling",
    )


def _require_assembled_files(source_root: Path, *, operators: tuple[str, ...] = _ALL_OPERATORS) -> None:
    """Reject incomplete source closures before invoking the CANN toolchain."""
    required_paths = (
        source_root / "hyper_mega_moe" / "op_host" / "hyper_mega_moe_def.cpp",
        source_root / "hyper_mega_moe" / "op_kernel" / "hyper_mega_moe.cpp",
        source_root / "hyper_mega_moe" / "op_kernel" / "swi_glu" / "swi_glu.cpp",
        source_root / "hyper_mega_moe" / "op_kernel" / "grouped_matmul" / "grouped_matmul.cpp",
        source_root / "hyper_mega_moe_grad" / "op_host" / "hyper_mega_moe_grad_def.cpp",
        source_root / "hyper_mega_moe_grad" / "op_kernel" / "hyper_mega_moe_grad.cpp",
        source_root / "hyper_mega_moe_grad" / "op_kernel" / "swi_glu_grad" / "swi_glu_grad.cpp",
        source_root / "hyper_mega_gate" / "op_kernel" / "route_pipeline.h",
        source_root / "hyper_mega_gate" / "op_kernel" / "runtime" / "aiv_pipeline_worker.h",
        source_root / "hyper_mega_gate" / "op_host" / "hyper_mega_gate_route_def.cpp",
        source_root / "hyper_mega_gate" / "op_kernel" / "hyper_mega_gate_route.cpp",
        source_root / "hyper_mega_gate_grad" / "op_kernel" / "route_grad_pipeline.h",
        source_root / "hyper_mega_gate_grad" / "op_kernel" / "runtime" / "aiv_pipeline_worker.h",
        source_root / "hyper_mega_gate_grad" / "op_host" / "hyper_mega_gate_route_grad_def.cpp",
        source_root / "hyper_mega_gate_grad" / "op_host" / "op_api" / "linear_index" / "linear_index.cpp",
        source_root / "hyper_mega_gate_grad" / "op_kernel" / "hyper_mega_gate_route_grad.cpp",
        source_root / "common" / "mega_moe" / "transport_task.h",
        source_root / "common" / "mega_moe" / "mxfp8_worker.h",
        source_root / "common" / "mega_moe" / "op_host" / "mxfp8_schema.h",
        source_root / "hyper_mega_moe_mxfp8" / "op_host" / "hyper_mega_moe_mxfp8_def.cpp",
        source_root / "hyper_mega_moe_mxfp8_grad" / "op_host" / "hyper_mega_moe_mxfp8_grad_def.cpp",
        source_root / "shmem" / "data_plane" / "rma.h",
        source_root / "shmem" / "data_plane" / "sync.h",
        source_root / "shmem" / "data_plane" / "dual_qp_rma.h",
        source_root / "shmem" / "data_plane" / "dual_qp_split.h",
        source_root / "hyper_mega_mhc" / "op_host" / "hyper_mega_mhc_def.cpp",
        source_root / "hyper_mega_mhc" / "op_kernel" / "hyper_mega_mhc.cpp",
        source_root / "hyper_mega_mhc" / "op_kernel" / "worker_kernel.cpp",
        source_root / "hyper_mega_mhc" / "op_kernel" / "mhc_post" / "mhc_post_arch22.h",
        source_root / "hyper_mega_mhc" / "op_kernel" / "rms_norm" / "rms_norm.h",
        source_root / "hyper_mega_mhc_grad" / "op_host" / "hyper_mega_mhc_grad_def.cpp",
        source_root / "hyper_mega_mhc_grad" / "op_kernel" / "hyper_mega_mhc_grad.cpp",
        source_root / "hyper_mega_mhc_grad" / "op_kernel" / "worker_kernel.cpp",
        source_root / "hyper_mega_mhc_grad" / "op_kernel" / "rms_norm_grad" / "rms_norm_grad_split_n_high_precision.h",
        source_root / "hyper_mega_mhc_grad" / "op_kernel" / "mhc_post_backward" / "mhc_post_backward_arch22.h",
        source_root
        / "hyper_mega_mhc_grad"
        / "op_kernel"
        / "mhc_pre_sinkhorn_backward"
        / "arch22"
        / "mhc_pre_grad_kernel.h",
    )
    selected = {base.removesuffix("_route") for base in operators} | {"common", "shmem"}
    missing = [str(path) for path in required_paths
               if path.relative_to(source_root).parts[0].removesuffix("_grad") in selected and not path.is_file()]
    if missing:
        raise ValueError(f"Incomplete Multicore operator source closure: {missing}")


def _validate_archive_names(names: Any) -> None:
    """Reject absolute or parent-traversing archive members."""
    for name in names:
        member = Path(name)
        if member.is_absolute() or ".." in member.parts:
            raise ValueError(f"Unsafe path in Git archive: {name}")


def _validate_tar_members(members: list[tarfile.TarInfo]) -> None:
    """Allow only safe regular files and directories before archive extraction."""
    _validate_archive_names(member.name for member in members)
    for member in members:
        if member.issym() or member.islnk():
            raise ValueError(
                f"Archive links are not allowed in native build inputs: {member.name} -> {member.linkname}"
            )
        if not member.isfile() and not member.isdir():
            raise ValueError(
                f"Archive special files are not allowed in native build inputs: {member.name}"
            )


def _sha256(path: Path) -> str:
    """Return the SHA256 digest for one fusion adapter."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        sys.stderr.write(f"[HP-MULTICORE-SOURCE-ERROR] {error}\n")
        raise SystemExit(1) from error
