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
"""Exercise native launch callbacks without a CANN or NPU backend."""

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from tests.common.mark_utils import arg_mark
from tests.common.native_sources import native_source, torch_link_flags

_STUB_HEADERS = {
    "launch_test_state.h": """#pragma once
namespace launch_test {
extern int callback_status;
extern int last_status;
extern int status_reads;
extern int npu_arch;
}
""",
    "torch_npu/csrc/core/npu/NPUStream.h": """#pragma once
namespace c10_npu {
struct NPUStream { void* stream(bool) const { return nullptr; } };
inline NPUStream getCurrentNPUStream(int = -1) { return {}; }
}
""",
    "torch_npu/csrc/framework/OpCommand.h": """
#pragma once
#include <stdexcept>
#include <string>
#include "launch_test_state.h"
namespace at_npu::native {
struct OpCommand {
    template<typename Callback>
    static void RunOpApi(const char*, Callback run) {
        launch_test::callback_status = run();
        if (launch_test::callback_status != 0) {
            throw std::runtime_error("launch status " + std::to_string(launch_test::callback_status));
        }
    }
};
}
""",
    "acl/acl.h": """
#pragma once
#include <cstdint>
#include "launch_test_state.h"
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_DEVICE = 3;
inline int aclrtMemcpyAsync(void*, std::size_t, const void*, std::size_t, int, void*) { return ACL_SUCCESS; }

// Mirror an older PTA header: the attribute type exists, the arch enum name does not.
enum aclrtDevAttr { ACL_DEV_ATTR_VECTOR_CORE_NUM = 1 };
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline int aclrtGetDeviceInfo(int, aclrtDevAttr attr, int64_t* value) {
    *value = static_cast<int>(attr) == 601 ? launch_test::npu_arch : 40;
    return ACL_SUCCESS;
}
inline int aclrtPeekAtLastError(int) {
    ++launch_test::status_reads;
    return launch_test::last_status;
}
""",
}


def _compile_native_utilities(root: Path) -> Path:
    """Compile the real utility with CPU tensors and framework-independent launch stubs."""
    compiler = shutil.which("g++")
    if compiler is None:
        raise unittest.SkipTest("g++ is required for the native launch-status test")
    for name, content in _STUB_HEADERS.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    torch_root = Path(torch.__file__).resolve().parent
    source = native_source(Path("hyper_multicore/torch/csrc/mega_moe_utilities.cpp"), root)
    standard = re.search(r"C\+\+ Version: (\d+)", torch.__config__.show())
    if standard is None:
        raise RuntimeError("Torch does not report its required C++ standard")
    cpp_standard = "c++20" if int(standard[1]) >= 202002 else "c++17"
    executable = root / "native_utilities_test"
    result = subprocess.run([
        compiler, f"-std={cpp_standard}", "-O0", "-DHMC_UTILITY_ARCH2201=1", "-DHMC_UTILITY_ARCH3510=1",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        "-I", str(root), "-I", str(torch_root / "include"),
        "-I", str(torch_root / "include/torch/csrc/api/include"),
        str(Path(__file__).with_name("native_utilities_test.cpp")),
        str(source),
        *torch_link_flags(torch_root), "-o", str(executable),
    ], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stdout + result.stderr)
    return executable


@unittest.skipUnless(sys.platform == "linux", "CANN utility bindings use Linux framework libraries")
class TestNativeUtilities(unittest.TestCase):
    """Run production C++ with real CPU tensors and simulated provider and thread errors."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_native_launch_ignores_stale_thread_errors(self) -> None:
        """Feature: Native utility launch error handling.
        Description: Exercise clean launches, stale thread errors, provider failures and unsupported devices.
        Expectation: Ignore stale errors, propagate launch failures and reject unsupported devices.
        """
        with tempfile.TemporaryDirectory(prefix="hmc-native-utilities-") as directory:
            executable = _compile_native_utilities(Path(directory))
            operations = ("route", "prepare", "bounded", "capacity", "capacity_ordered",
                          "reduce", "ordered_sum", "expand", "packet")
            # Each subprocess has one device architecture and one thread error state.
            for arch in (2201, 3510, 9999):
                cases = operations + ("indexed",) if arch == 3510 else operations
                for scenario in ("clean", "stale", "reject", "throw") if arch != 9999 else ("clean",):
                    with self.subTest(arch=arch, scenario=scenario):
                        result = subprocess.run([str(executable), scenario, str(arch), *cases],
                                                check=False, capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
