#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
tasks="$repo/hyper_multicore/tasks"
cann="${ASCEND_HOME_PATH:?source the CANN SDK environment first}"
out="${1:?specify the native payload library path}"
mkdir -p -- "$(dirname -- "$out")"

# The CANN platform library has its own C++ ABI, independent of Torch.
"${CXX:-g++}" -std=c++17 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=0 \
    -I"$cann/include" -I"$cann/pkg_inc" "$tasks/csrc/qbmm_tiling.cpp" \
    -L"$cann/lib64" -Wl,--no-undefined -Wl,-z,relro,-z,now \
    -lopp_registry -lmetadef -lregister -lgraph_base -lplatform -lc_sec -o "$out"
