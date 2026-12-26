#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Run from an exported SDK. Supply two allocated devices or NPU_RUN=/path/to/npu_run.py.
set -eo pipefail
sdk=$(cd "$(dirname "$0")/.." && pwd)
soc=${1:?Usage: verify_training.sh SOC NEW_WORKSPACE}
root=$(realpath -m "${2:?Provide an unused directory outside the SDK}")
case "$root/" in "$sdk/"*) echo "Use a workspace outside the SDK" >&2; exit 2;; esac
launcher=()
if [[ -n "${NPU_RUN:-}" ]]; then
    launcher=(python "$(realpath -e "$NPU_RUN")" -n 2 --)
fi
mkdir "$root"
cp -a "$sdk/examples/peer_linear" "$root/client"
bash "$sdk/tests/verify_native.sh" "$soc" "$root/native" "$root/client"
cd "$root"
# Keep the compiler and client out of both the import path and the deployment directory.
unset PYTHONPATH
source native/runtime/bin/activate
source "$VIRTUAL_ENV/bin/hyper_multicore_set_env.bash"
mkdir deploy
cp client/verify.py deploy/
cd deploy
python -I - <<'PY'
from pathlib import Path
import hyper_multicore as hmc
from hyper_multicore.runtime import task_binding
assert task_binding("SdkPeerLinear", "Projection") == (1, 1)
assert task_binding("SdkPeerLinear", "ActivationGrad") == (2, 3)
assert set(hmc.__all__) == {"peer_linear"}
payload = Path(hmc.__file__).parent
assert {path.parent.name for path in payload.rglob("*.o")} == {"sdk_peer_linear"}
assert not any((payload / name).exists() for name in ("operators", "products", "sdk", "modules", "tasks"))
PY
"${launcher[@]}" python -m torch.distributed.run --standalone --nproc-per-node=2 verify.py dumps
