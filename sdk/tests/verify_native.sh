#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Run in a development Python environment with matching CANN, Torch and torch_npu.
set -euo pipefail
sdk=$(cd "$(dirname "$0")/.." && pwd)
soc=${1:?Usage: verify_native.sh SOC NEW_WORKSPACE [COMPONENT_DIR ...]}
root=$(realpath -m "${2:?Provide a new directory outside the source tree}")
shift 2
case "$root/" in "$sdk/"*) echo "Use a workspace outside the SDK" >&2; exit 2;; esac
mkdir "$root"
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
args=()
for project in "$@"; do
    args+=(--component "$(realpath -e "$project")")
done
# No sibling source directories are visible to the SDK build.
cp -a "$sdk" "$root/sdk-src"
cd "$root"
python -m venv --system-site-packages compiler
python -m venv --system-site-packages runtime
compiler/bin/python -m pip wheel --no-index --no-build-isolation --no-deps -w wheels ./sdk-src
compiler/bin/python -m pip install --no-index --no-deps --force-reinstall wheels/*.whl
site=$(compiler/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
installed=("$site/hmc_sdk" "$site/hmc_sdk_native")
# Use only the installed development wheel and ensure it remains byte-identical.
digest_sdk() {
    find "${installed[@]}" -type f -print0 | sort -z | xargs -0 sha256sum
}
digest_sdk > "$root/sdk.before"
trap 'chmod -R u+w "${installed[@]}"' EXIT
chmod -R a-w "${installed[@]}"
mkdir client
cd client
if [[ $# -eq 0 ]]; then
    ../compiler/bin/hmc-sdk init ./example --shmem
    args+=(--component "$PWD/example")
fi
if [[ -n "${DEPS:-}" ]]; then
    args+=(--deps "$DEPS")
fi
../compiler/bin/hmc-sdk native "${args[@]}" --workdir "$root/build" --soc-list "$soc" --jobs "${JOBS:-24}"
digest_sdk > "$root/sdk.after"
cmp "$root/sdk.before" "$root/sdk.after"
cd "$root"
runtime/bin/python -m pip install --no-index --no-deps --force-reinstall build/dist/*.whl
source runtime/bin/activate
source "$VIRTUAL_ENV/bin/hyper_multicore_set_env.bash"
launcher=()
if [[ $# -eq 0 && -n "${NPU_RUN:-}" ]]; then
    launcher=(python "$(realpath -e "$NPU_RUN")" -n 1 --)
fi
"${launcher[@]}" python -IB - "$#" <<'PY'
import importlib.util
import pathlib
import sys

assert importlib.util.find_spec("hmc_sdk") is None, "Use a base Python environment without the development SDK"
import hyper_multicore as h
from hyper_multicore import diagnostics
from hyper_multicore.diagnostics import profiler, dumper
from hyper_multicore.runtime import execute_plan, prepare_execution_plan
assert callable(profiler.profile) and callable(dumper.dump)
assert prepare_execution_plan is diagnostics.prepare_mega_kernel_diagnostics and callable(execute_plan)
assert importlib.util.find_spec("hyper_multicore.ops") is None
for name in ("MegaKernelDiagnostics", "prepare_mega_kernel_diagnostics", "validate_mega_kernel_diagnostic_contract"):
    assert not hasattr(h, name) and callable(getattr(diagnostics, name))
assert pathlib.Path(h.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix).resolve())
for name in h.__all__:
    getattr(h, name)
print("Verified exports:", h.__all__)
if int(sys.argv[1]) == 0:
    import torch
    import torch_npu
    from hyper_multicore import shmem
    assert callable(shmem.acquire) and callable(shmem.release)
    x = torch.arange(-16, 16, dtype=torch.float32, device="npu")
    torch.testing.assert_close(h.vector_double(x).cpu(), x.cpu() * 2, rtol=0, atol=0)
    print("Verified vector_double on NPU")
PY
