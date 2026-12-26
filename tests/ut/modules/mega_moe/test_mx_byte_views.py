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
"""CANN byte-list storage bounds may exceed a contiguous logical metadata view."""
import subprocess
from pathlib import Path

from tests.common.native_sources import native_source


def test_pooled_metadata_view_uses_logical_bounds_within_physical_storage(tmp_path):
    """Check launch bounds when a byte view borrows pooled storage."""
    header = native_source(Path("operators/mega_moe/native/common/mega_moe/contracts/mx_byte_tensor_list.h"), tmp_path)
    native_source(Path("operators/mega_moe/native/common/mega_moe/contracts/mx_launch_descriptor.h"), tmp_path)
    source = tmp_path / 'contract.cpp'
    source.write_text('''
#include "mx_byte_tensor_list.h"
int main() {
  using MulticoreMx::IsMxByteVectorShapeValid;
  if (!IsMxByteVectorShapeValid(0x100000001ULL, 2144, 48)) return 1;
  if (!IsMxByteVectorShapeValid(1, 48, 48)) return 2;
  if (IsMxByteVectorShapeValid(1, 40, 48)) return 3;
  if (IsMxByteVectorShapeValid(2, 2144, 48)) return 4;
  if (!IsMxByteVectorShapeValid(1, 0, 0)) return 5;
  return 0;
}
''', encoding='utf-8')
    binary = tmp_path / 'contract'
    subprocess.run(['g++', '-std=c++17', '-I', str(header.parent),
                    str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
