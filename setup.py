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
"""Use the same wheel builder as standalone SDK projects."""
import os
from pathlib import Path
import runpy

os.environ["HP_BUILD_PRODUCT_FILE"] = str(Path(__file__).resolve().parent / "packaging/product.toml")
os.environ["HP_BUILD_RELEASE_FILE"] = str(Path(__file__).resolve().parent / "packaging/release.toml")
runpy.run_path(str(Path(__file__).resolve().parent / "sdk/product.py"))["distribution"]()
