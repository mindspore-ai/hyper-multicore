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
"""Resolve build SoCs and their device architecture groups."""

import argparse
from configparser import ConfigParser, Error as ConfigError
from pathlib import Path

ARCHITECTURES = {
    "arch22": {"npu_arch": 2201, "compile_soc": "ascend910b", "sdk_soc_type": "Ascend910B",
               "soc_series": ["ascend910b", "ascend910_93"]},
    "arch35": {"npu_arch": 3510, "compile_soc": "ascend950", "sdk_soc_type": "Ascend950",
               "soc_series": ["ascend950"]},
}
SOC_ARCHITECTURES = {soc: name for name, spec in ARCHITECTURES.items() for soc in spec["soc_series"]}
SUPPORTED_SOCS = frozenset(SOC_ARCHITECTURES)
DEFAULT_SOC_LIST = ",".join(SOC_ARCHITECTURES)


def resolve_soc_selection(value: str) -> tuple[list[str], dict[str, list[str]]]:
    """Preserve requested order and group SoCs sharing one device architecture."""
    socs = [soc.strip() for soc in value.split(",")]
    if any(soc not in SUPPORTED_SOCS for soc in socs):
        raise ValueError("--soc-list must contain only ascend910b, ascend910_93, or ascend950; "
                         "empty entries are invalid")
    if len(set(socs)) != len(socs):
        raise ValueError("--soc-list must contain unique SoCs")
    groups = {}
    for soc in socs:
        groups.setdefault(SOC_ARCHITECTURES[soc], []).append(soc)
    return socs, groups


# One selection unit includes the forward and backward operators.
OPERATOR_BASES = {
    "megamoe-bf16": "hyper_mega_moe",
    "megamoe-mxfp8": "hyper_mega_moe_mxfp8",
    "megamhc": "hyper_mega_mhc",
    "megagate": "hyper_mega_gate_route",
}


def resolve_operator_profile(socs: list[str], value: str | None) -> str:
    """Canonicalize the requested operator families before naming packages or looking up caches."""
    if value is None:
        return "full"
    moe = ["megamoe-bf16"]
    if "ascend950" in socs:
        moe.append("megamoe-mxfp8")
    requested = []
    for entry in value.split(","):
        name = entry.strip().lower()
        if name == "megamoe":
            requested.extend(moe)
        elif name in OPERATOR_BASES:
            requested.append(name)
        else:
            raise ValueError(f"Invalid --ops entry {entry!r}. Choose megamoe or {', '.join(OPERATOR_BASES)}")
    if len(set(requested)) != len(requested):
        raise ValueError("--ops must not contain duplicate or overlapping operators")
    if "megamoe-mxfp8" in requested and "ascend950" not in socs:
        raise ValueError("megamoe-mxfp8 requires ascend950")
    if requested == ["megamoe-mxfp8"] and socs != ["ascend950"]:
        raise ValueError("An MXFP8-only build requires --soc-list ascend950")
    if socs == ["ascend950"] and set(requested) == set(moe):
        return "a5-megamoe"
    return ",".join(name for name in OPERATOR_BASES if name in requested)


def operator_bases(profile: str) -> tuple[str, ...]:
    """Return the shared host operator set. Only arch35 registers MXFP8 device kernels."""
    if profile == "full":
        return tuple(OPERATOR_BASES.values())
    if profile == "a5-megamoe":
        return ("hyper_mega_moe", "hyper_mega_moe_mxfp8")
    return tuple(OPERATOR_BASES[name] for name in profile.split(","))


def read_device_ub_bytes(cann_root: Path, host_arch: str) -> dict[str, dict[str, int]]:
    """Read unambiguous UB capacities keyed by NpuArch and full SoC name."""
    config_dir = cann_root / f"{host_arch}-linux/data/platform_config"
    candidates: dict[tuple[int, str], set[int]] = {}
    for path in config_dir.glob("*.ini"):
        platform = ConfigParser(interpolation=None)
        try:
            platform.read(path, encoding="utf-8")
            soc = platform.get("version", "SoC_version", fallback="").lower()
            series = platform.get("version", "Short_SoC_version", fallback="").lower()
            architecture = platform.getint("version", "NpuArch", fallback=0)
            size = platform.getint("AICoreSpec", "ub_size", fallback=0)
        except (ConfigError, ValueError):
            continue
        backend = SOC_ARCHITECTURES.get(series)
        if soc and size > 0 and backend is not None and architecture == ARCHITECTURES[backend]["npu_arch"]:
            candidates.setdefault((architecture, soc), set()).add(size)
    capacities: dict[str, dict[str, int]] = {}
    for (architecture, soc), sizes in candidates.items():
        if len(sizes) == 1:
            capacities.setdefault(str(architecture), {})[soc] = next(iter(sizes))
    return capacities


def main() -> None:
    """Print normalized selection or one backend group per line for Shell callers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("soc_list", nargs="?", default=DEFAULT_SOC_LIST)
    parser.add_argument("--groups", action="store_true")
    args = parser.parse_args()
    try:
        socs, groups = resolve_soc_selection(args.soc_list)
    except ValueError as error:
        parser.error(str(error))
    if args.groups:
        for backend, selected in groups.items():
            spec = ARCHITECTURES[backend]
            print(backend, spec["sdk_soc_type"], spec["compile_soc"],
                  ",".join(spec["soc_series"]), ",".join(selected))
    else:
        print(",".join(socs), ",".join(ARCHITECTURES[name]["sdk_soc_type"] for name in groups))


if __name__ == "__main__":
    main()
