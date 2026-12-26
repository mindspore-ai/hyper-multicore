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
"""Locate production sources in a checkout or a Jenkins test bundle."""

import tarfile
from pathlib import Path


def native_source(relative: Path, output: Path) -> Path:
    """Return one source file, extracting it into a test-owned directory when needed."""
    source_root = Path(__file__).resolve().parents[2]
    source = source_root / relative
    if source.is_file():
        return source

    with tarfile.open(source_root / "hyper-multicore.tar") as archive:
        members = [member for member in archive.getmembers()
                   if member.isfile() and Path(member.name).parts[-len(relative.parts):] == relative.parts]
        if len(members) != 1:
            raise RuntimeError(f"The test bundle must contain exactly one copy of {relative}")
        with archive.extractfile(members[0]) as content:
            source = output / relative.name
            source.write_bytes(content.read())
    return source


def torch_link_flags(torch_root: Path) -> list[str]:
    """Link against Torch and resolve its wheel-bundled runtime dependencies."""
    library_dirs = (torch_root / "lib", torch_root.parent / "torch.libs")
    search_path = ":".join(str(path) for path in library_dirs if path.is_dir())
    return ["-L", str(library_dirs[0]), f"-Wl,-rpath,{search_path}", f"-Wl,-rpath-link,{search_path}",
            "-Wl,--disable-new-dtags", "-ltorch", "-ltorch_cpu", "-lc10"]


MXFP8_DESCRIPTOR_STUB = r'''#pragma once
#include <ATen/ATen.h>
#include <memory>
#include <vector>
constexpr int ACL_UINT8=4, ACL_FORMAT_ND=2, ACL_FORMAT_NCHW=0;
struct TensorStruct {
  void* data_ptr;
  int acl_type, acl_format;
  size_t nbytes, itemsize;
  int64_t storage_offset;
  std::vector<int64_t> sizes, strides, storage_sizes;
};
using TensorStructPtr = std::shared_ptr<TensorStruct>;
struct aclTensorList {};
inline int native_copies=0;
inline std::vector<TensorStructPtr> CopyTypeV2(at::TensorList tensors) {
  ++native_copies;
  std::vector<TensorStructPtr> result;
  for (const auto& t:tensors) result.push_back(std::make_shared<TensorStruct>(TensorStruct{
    t.storage().mutable_data(), -1, ACL_FORMAT_ND, t.storage().nbytes(), size_t(t.element_size()),
    t.storage_offset(), t.sizes().vec(), t.strides().vec(), {int64_t(t.storage().nbytes()/t.element_size())}}));
  return result;
}
inline TensorStructPtr CopyTypeV2(const at::Tensor& t) { return CopyTypeV2(at::TensorList(&t,1))[0]; }
inline aclTensorList* ConvertTypeV2(const std::vector<TensorStructPtr>&) { return nullptr; }
inline void add_param_to_buf(int64_t) {}
inline void add_param_to_buf(at::TensorList) {}
'''


def _reader_ids(checkout, work):
    """Compile the Host ABI probe with the installed wire files, independently of the Python enum."""
    name = Path("hmc_sdk/runtime/task_ids.h")
    template = (checkout / "sdk/include" / name).read_text(encoding="utf-8")
    for kind in ("TASK", "DYNAMIC"):
        marker = f"  // HMC_LOCAL_{kind}_IDS"
        if template.count(marker) != 1:
            raise ValueError(f"Invalid production registration marker for {kind}")
        definitions = [f"#define HMC_{tag}(key, value)" + (" key = value," if tag == kind else "")
                       for tag in ("TASK", "DYNAMIC", "OP")]
        definitions.append('#include "component_ids.inc"')
        definitions.extend(f"#undef HMC_{tag}" for tag in ("TASK", "DYNAMIC", "OP"))
        template = template.replace(marker, "\n".join(definitions))
    target = work / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template, encoding="utf-8")


def native_includes(root: Path, work: Path) -> list[str]:
    """Use production headers from the matching sources and wire constants from the tested package."""
    checkout = Path(__file__).resolve().parents[2]
    directories = ("sdk/runtime/device", "sdk/include/hmc_sdk", "operators/mega_moe/native/common")
    if not all((checkout / path).is_dir() for path in directories):
        headers = work / "source-headers"
        with tarfile.open(checkout / "hyper-multicore.tar") as archive:
            for member in archive:
                path = Path(member.name)
                if not member.isfile() or path.suffix not in {".h", ".hpp", ".inc"} or ".." in path.parts:
                    continue
                # CI bundles can have a single checkout prefix. Do not extract links or unrelated files.
                for relative in (path, Path(*path.parts[1:])):
                    if any(relative.is_relative_to(directory) for directory in directories):
                        destination = headers / relative
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with archive.extractfile(member) as stream, destination.open("xb") as output:
                            output.write(stream.read())
                        break
        checkout = headers
    _reader_ids(checkout, work)
    paths = [work, checkout / "sdk/include", checkout / "sdk/runtime/device", checkout / "operators/mega_moe/native",
             Path(__file__).parent, root / "hyper_multicore"]
    return [flag for path in paths for flag in ("-I", str(path))]
