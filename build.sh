#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
# Explicit native build and wheel packaging; never turn component failure into success.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export HP_BUILD_PRODUCT_FILE="$PROJECT_ROOT/packaging/product.toml"
export HP_BUILD_FRAMEWORK_LOCK="$PROJECT_ROOT/packaging/frameworks.lock.json"
export HP_BUILD_RELEASE_FILE="$PROJECT_ROOT/packaging/release.toml"
exec python "${PROJECT_ROOT}/sdk/product.py" build "$@"
