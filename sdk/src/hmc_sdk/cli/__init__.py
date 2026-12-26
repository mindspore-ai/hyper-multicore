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
"""Command-line interface for native training components and local programs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..build.delivery import package, verify
from ..build.external import build, prepare
from ..build.native import build_native, initialize


def main() -> None:
    """Plan, compile, publish or verify trusted local components."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Read source files without executing them")
    compile_op = commands.add_parser("build", help="Run trusted component build.py scripts")
    for command in (plan, compile_op):
        command.add_argument("--component", action="append", type=Path, required=True)
        command.add_argument("--toolchain", required=True)
    plan.add_argument("--target", required=True)
    plan.add_argument("--out", type=Path, required=True)
    compile_op.add_argument("--plan", type=Path, required=True)
    compile_op.add_argument("--workdir", type=Path, required=True)
    publish = commands.add_parser("package", help="Build a platform wheel with a private C ABI")
    publish.add_argument("--workdir", type=Path, required=True)
    publish.add_argument("--name", required=True)
    publish.add_argument("--version", required=True)
    publish.add_argument("--out", type=Path, required=True)
    inspect = commands.add_parser("verify", help="Check product files without importing them")
    inspect.add_argument("--target", required=True)
    inspect.add_argument("--product", type=Path, required=True)
    init = commands.add_parser("init", help="Create an editable CANN/Torch example outside the SDK")
    init.add_argument("directory", type=Path)
    init.add_argument("--shmem", action="store_true", help="Include the one-sided communication runtime")
    native = commands.add_parser("native", help="Build trusted CANN/Torch components into one runtime wheel")
    native.add_argument("--component", action="append", type=Path, required=True)
    native.add_argument("--workdir", type=Path, required=True, help="New, disposable build directory")
    native.add_argument("--soc-list", required=True)
    native.add_argument("--jobs", type=int)
    native.add_argument("--all", action="store_true", help="Build every locked framework variant")
    native.add_argument("--deps", type=Path, help="Optional copy of prepared Git dependency mirrors")
    args = parser.parse_args()
    if args.command == "init":
        initialize(args.directory, shmem=args.shmem)
        return
    if args.command == "native":
        build_native(args)
        return
    if args.command == "plan":
        document = prepare(args.component, args.target, args.toolchain)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
    elif args.command == "build":
        roots = [path.resolve() for path in args.component]
        build(roots, json.loads(args.plan.read_text(encoding="utf-8")), args.workdir.resolve(), args.toolchain)
    elif args.command == "package":
        print(package(args.workdir, args.out, args.name, args.version))
    else:
        print(json.dumps(verify(args.product, args.target), indent=2))
