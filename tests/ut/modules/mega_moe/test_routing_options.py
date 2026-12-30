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
"""Verify the stable device routing API and legacy configuration boundaries."""

from contextlib import closing
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, fields, replace
from pathlib import Path
import subprocess
import sys

import pytest

from hyper_multicore import (
    HotReplicaPlanner, MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions,
    MegaMoeRoutingOptions, MoonEPPlanner,
)
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import module


def _spec(layer):
    """Compare the immutable configuration passed to the resource manager."""
    return layer._resource_group.specification  # pylint: disable=protected-access


@pytest.fixture(name="topology")
def _ep_group(monkeypatch):
    """Four EP ranks sharing one group object for resource comparisons."""
    monkeypatch.setattr(module, "_resolve_ep_size", lambda _: 4)
    return {"hidden_size": 512, "intermediate_size": 256, "num_experts": 32, "top_k": 8, "ep_group": object()}


def test_route_configuration_before_runtime_import():
    """Construct the public policies without importing the framework, diagnostic graph or NPU adapter."""
    code = """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules.update(torch=None, torch_npu=None)
import hyper_multicore as hmc
from hyper_multicore.experimental import HotReplicaPlanner, MoonEPPlanner
assert set(hmc.__all__) <= set(dir(hmc))
assert hmc.HotReplicaPlanner is HotReplicaPlanner and hmc.MoonEPPlanner is MoonEPPlanner
for planner in (HotReplicaPlanner(), MoonEPPlanner()):
    hmc.MegaMoeRoutingOptions(planner=planner, receive_factor=1.25, token_bound=256)
assert "hyper_multicore.diagnostics" not in sys.modules
assert "hyper_multicore._loader" not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[4])],
                   check=True, timeout=30)


def test_route_planner_value_semantics():
    """A frozen route keeps its identity under config copies and distinguishes different placements."""
    hot = HotReplicaPlanner(replica_slots_per_rank=2, preserve_token_order=True)
    for planner in (hot, MoonEPPlanner()):
        route = MegaMoeRoutingOptions(planner=planner)
        assert deepcopy(route) == route
        assert hash(deepcopy(route)) == hash(route)
    assert hot != replace(hot, replica_slots_per_rank=1)
    assert hot != replace(hot, preserve_token_order=False)
    with pytest.raises(FrozenInstanceError):
        hot.replica_slots_per_rank = 1


def test_planner_fields_and_legacy_properties():
    """Keep class descriptors, instance values, defaults and serialized state consistent."""
    settings = {"replica_slots_per_rank": 2, "cross_node_cost": 1.5, "preserve_token_order": False}
    planner = HotReplicaPlanner(**settings)
    assert asdict(planner) == settings
    assert {field.name: field.default for field in fields(planner)} == asdict(HotReplicaPlanner())
    for name, value in settings.items():
        descriptor = getattr(HotReplicaPlanner, name)
        assert isinstance(descriptor, property) and descriptor.fset is None
        assert descriptor.fget(planner) == value
        assert vars(planner)["_" + name] == value
    restored = HotReplicaPlanner.__new__(HotReplicaPlanner)
    restored.__setstate__(settings)
    assert restored == planner and replace(restored) == planner


def test_restore_experimental_planner_state():
    """Preserve settings saved before the public dataclass and round-trip them for an older reader."""
    state = {"_cross_node_cost": None, "_replica_slots_per_rank": 2, "_preserve_token_order": True}
    planner = HotReplicaPlanner.__new__(HotReplicaPlanner)
    planner.__setstate__(state)
    assert planner == HotReplicaPlanner(replica_slots_per_rank=2, preserve_token_order=True)
    assert deepcopy(planner) == planner
    planner.__setstate__({**state, "_cross_node_cost": 1.5})
    assert planner.cross_node_cost == 1.5 and deepcopy(planner) == planner
    with pytest.raises(ValueError, match="cross_node_cost"):
        planner.__setstate__({**state, "_cross_node_cost": 0.0})


def test_receive_factor_is_normalized():
    """Keep a consistent floating-point resource multiplier at the public boundary."""
    route = MegaMoeRoutingOptions(planner=HotReplicaPlanner(), receive_factor=2)
    assert isinstance(route.receive_factor, float)
    assert route.receive_factor == 2.0


def test_routing_immutable():
    """Reject ambiguous planner types and invalid bounds before loading a backend."""
    routing = MegaMoeRoutingOptions(planner=HotReplicaPlanner())
    with pytest.raises(FrozenInstanceError):
        routing.token_bound = 256
    with pytest.raises(TypeError, match="planner"):
        MegaMoeRoutingOptions(planner=object())
    for bound in (True, -1, 0, 16.5):
        with pytest.raises(ValueError, match="token_bound"):
            MegaMoeRoutingOptions(token_bound=bound)


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
@pytest.mark.parametrize("planner", [HotReplicaPlanner(), MoonEPPlanner()])
def test_route_normalization(topology, planner, precision, mode):
    """Both entrances produce identical capacities, task flags and resource keys."""
    topology.update(
        precision=precision,
        numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32"),
        recompute_options=MegaMoeRecomputeOptions(activation=True, permute=True),
    )
    transport = {"dispatch_mode": mode, "forward_dispatch_dtype": precision,
                 "backward_dispatch_dtype": "bf16", "input_replay_dtype": "bf16"}
    legacy = MegaMoeTuningOptions(
        expert_placement=planner, route_mode="bounded_device", device_route_token_bound=911,
        device_route_receive_factor=1.25, **transport,
    )
    stable = MegaMoeRoutingOptions(planner=planner, token_bound=911, receive_factor=1.25, **transport)
    with closing(MegaMoeExperts(**topology, routing_options=stable)) as new, \
            closing(MegaMoeExperts(**topology, tuning_options=legacy)) as old:
        actual = _spec(new)
        assert actual == _spec(old)
        assert actual["ordered_replica"] == isinstance(planner, MoonEPPlanner)
        assert actual["device_replica_planner"]
        assert actual["max_local_num_tokens"] == 911
        assert actual["max_receive_rows"] == 911 * 10


def test_route_exact_device(topology):
    """An explicit new BF16 route always uses the device, even with exact capacity."""
    routing = MegaMoeRoutingOptions(planner=HotReplicaPlanner())
    tuning = MegaMoeTuningOptions(replica_bank="dedicated")
    with closing(MegaMoeExperts(**topology, routing_options=routing, tuning_options=tuning)) as new:
        spec = _spec(new)
        assert spec["route_mode"] == "exact"
        assert spec["device_replica_planner"]
        assert spec["replica_bank"] == "dedicated"
        assert spec["dispatch_mode"] == "push"
    legacy = MegaMoeTuningOptions(expert_placement=routing.planner)
    with closing(MegaMoeExperts(**topology, tuning_options=legacy)) as old:
        assert _spec(old)["host_replica_planner"] and not _spec(old)["device_replica_planner"]
    with pytest.raises(ValueError, match="cross_node_cost"):
        MegaMoeExperts(**topology, routing_options=replace(routing, planner=HotReplicaPlanner(cross_node_cost=1.5)))


def test_ordinary_routing_keeps_defaults(topology):
    """No planner and no bounds preserve the original BF16 route."""
    with closing(MegaMoeExperts(**topology)) as old, \
            closing(MegaMoeExperts(**topology, routing_options=MegaMoeRoutingOptions())) as new:
        assert _spec(new) == _spec(old)


def test_default_legacy_mode_allows_new_bound(topology):
    """An explicit legacy default is equivalent to omitting that tuning field."""
    tuning = MegaMoeTuningOptions(route_mode="exact")
    route = MegaMoeRoutingOptions(planner=HotReplicaPlanner(), token_bound=512)
    with closing(MegaMoeExperts(**topology, routing_options=route, tuning_options=tuning)) as layer:
        spec = _spec(layer)
        assert spec["route_mode"] == "bounded_device"
        assert spec["device_route_token_bound"] == 512
    assert tuning.route_mode == "exact"


@pytest.mark.parametrize("key,value", [
    ("expert_placement", HotReplicaPlanner()), ("route_mode", "bounded_device"),
    ("dispatch_mode", "pull"), ("device_route_token_bound", 256), ("device_route_receive_factor", 1.25),
    ("forward_dispatch_dtype", "bf16"), ("backward_dispatch_dtype", "bf16"), ("input_replay_dtype", "bf16"),
])
def test_reject_duplicate_routing(topology, key, value):
    """A preset must never silently override either caller-owned configuration."""
    with pytest.raises(ValueError, match=key):
        MegaMoeExperts(**topology, routing_options=MegaMoeRoutingOptions(),
                       tuning_options=MegaMoeTuningOptions(**{key: value}))
    with pytest.raises(TypeError, match="routing_options"):
        MegaMoeExperts(**topology, routing_options=MoonEPPlanner())


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("bound", [None, 512])
@pytest.mark.parametrize("planner", [HotReplicaPlanner(), MoonEPPlanner()])
@pytest.mark.parametrize("wire", [None, "bf16"])
def test_route_uses_transport_preset(monkeypatch, topology, mode, bound, planner, wire):
    """Stable built-ins use the selected preset in both directions without changing BF16 legacy calls."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    topology.update(
        precision="mxfp8",
        numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32"),
        routing_options=MegaMoeRoutingOptions(planner=planner, token_bound=bound, dispatch_mode=mode,
                                             forward_dispatch_dtype=wire),
    )
    with closing(MegaMoeExperts(**topology)) as presets, closing(MegaMoeExperts(**topology, preset=None)) as base:
        spec = _spec(presets)
        assert spec["forward_dispatch_dtype"] == (wire or "mxfp8")
        assert spec["backward_dispatch_dtype"] == "bf16"
        assert spec["fuse_token_permute"] and spec["dispatch_mode"] == mode
        assert spec["fuse_route_metadata"] is (bound is not None)
        assert _spec(base)["forward_dispatch_dtype"] == "bf16" and not _spec(base)["fuse_token_permute"]


@pytest.mark.parametrize("key,value", [
    ("receive_factor", True), ("receive_factor", 0.99), ("receive_factor", float("inf")),
    ("dispatch_mode", "auto"), ("input_replay_dtype", "fp16"),
    ("forward_dispatch_dtype", "int8"), ("backward_dispatch_dtype", "fp32"),
])
def test_routing_rejects_invalid_fields(key, value):
    """Report the caller's field name even before a module is constructed."""
    with pytest.raises(ValueError, match=key):
        MegaMoeRoutingOptions(planner=HotReplicaPlanner(), **{key: value})


def test_fx_rejects_selective_replay(topology):
    """FX carries a fixed list of saved states, regardless of the eager replay policy."""
    with closing(MegaMoeExperts(**topology, recompute_options=MegaMoeRecomputeOptions(permute=True))) as layer:
        with pytest.raises(ValueError, match="selective recomputation"):
            layer.forward_fx(None, None, None, expert_weights=(None, None))


@pytest.mark.parametrize("planner", [HotReplicaPlanner(), MoonEPPlanner()])
def test_mxfp8_route_resolves_fp32_without_overriding_an_explicit_request(topology, planner):
    """Only the stable replica route infers the required partial precision for MXFP8."""
    topology.update(precision="mxfp8")
    numeric = MegaMoeNumericsOptions(apply_probs_before_fc2=True)
    route = MegaMoeRoutingOptions(planner=planner, token_bound=512)
    with closing(MegaMoeExperts(**topology, routing_options=route, numerics_options=numeric)) as layer:
        assert _spec(layer)["partial_weight_grad_dtype"] == "float32"
    assert numeric.partial_weight_grad_dtype is None
    with pytest.raises(ValueError, match="float32 partial"):
        MegaMoeExperts(**topology, routing_options=route, numerics_options=MegaMoeNumericsOptions(
            apply_probs_before_fc2=True, partial_weight_grad_dtype="native"))
    with pytest.raises(ValueError, match="float32 partial"):
        MegaMoeExperts(**topology, tuning_options=MegaMoeTuningOptions(expert_placement=planner),
                       numerics_options=numeric)


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("bound", [None, 512])
@pytest.mark.parametrize("planner,order", [
    (HotReplicaPlanner(), None), (MoonEPPlanner(), None), (HotReplicaPlanner(), "expert_order_fp32"),
])
def test_indexed_request_with_bf16_transfers_matches_both_apis(topology, monkeypatch, mode, bound, planner, order):
    """A wave schedule or an explicit ordered reduction needs indexing even on a BF16 wire."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    topology.update(precision="mxfp8", preset=None, shared_intermediate_size=128,
                    recompute_options=MegaMoeRecomputeOptions(activation=True, permute=True, shared="full"),
                    numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True,
                                                           partial_weight_grad_dtype="float32",
                                                           token_reduction=order))
    schedule = {} if order else {"scheduler": MegaMoeSchedulerOptions(policy="token_wave")}
    options = MegaMoeRoutingOptions(planner=planner, token_bound=bound, dispatch_mode=mode)
    legacy = MegaMoeTuningOptions(expert_placement=planner, device_route_token_bound=bound, dispatch_mode=mode,
                                  route_mode="bounded_device" if bound else "exact", **schedule)
    with closing(MegaMoeExperts(**topology, tuning_options=legacy)) as old, \
            closing(MegaMoeExperts(**topology, routing_options=options,
                                   tuning_options=MegaMoeTuningOptions(**schedule))) as new:
        spec = _spec(old)
        assert spec == _spec(new)
        assert spec["fuse_token_permute"] and not spec["fuse_route_metadata"]
        assert spec["forward_dispatch_dtype"] == spec["backward_dispatch_dtype"] == "bf16"
        assert spec["input_replay_dtype"] == "bf16" and spec["token_reduction"] == (order or "default")


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("bound", [None, 512])
def test_explicit_order_enables_indexing_without_changing_wire_precision(topology, mode, bound, monkeypatch):
    """An explicit indexed reduction is sufficient even when no performance preset is selected."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    options = MegaMoeRoutingOptions(planner=HotReplicaPlanner(), token_bound=bound, dispatch_mode=mode)
    numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, token_reduction="expert_order_fp32")
    with closing(MegaMoeExperts(**topology, preset=None, routing_options=options, precision="mxfp8",
                                numerics_options=numerics)) as layer:
        spec = _spec(layer)
        assert spec["token_reduction"] == "expert_order_fp32"
        assert spec["fuse_token_permute"] and not spec["fuse_route_metadata"]
        assert spec["forward_dispatch_dtype"] == spec["backward_dispatch_dtype"] == "bf16"
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    with pytest.raises(ValueError, match="expert_order_fp32"):
        MegaMoeExperts(**topology, preset=None, routing_options=options, precision="mxfp8",
                       numerics_options=numerics)


@pytest.mark.parametrize("planner", [None, HotReplicaPlanner(), MoonEPPlanner()])
@pytest.mark.parametrize("bound", [None, 512])
@pytest.mark.parametrize("preset", [None, "aiv_bound"])
def test_wave_keeps_routing_semantics(topology, monkeypatch, planner, bound, preset):
    """Changing only the wave schedule keeps the planner, transfer dtypes and reduction order."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    route = MegaMoeRoutingOptions(planner=planner, token_bound=bound)
    topology.update(precision="mxfp8", routing_options=route, preset=preset,
                    numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
                    recompute_options=MegaMoeRecomputeOptions(permute=True))
    tuning = MegaMoeTuningOptions(scheduler=MegaMoeSchedulerOptions(policy="token_wave"), compute_split=256)
    with closing(MegaMoeExperts(**topology)) as whole, \
            closing(MegaMoeExperts(**topology, tuning_options=tuning)) as wave:
        baseline, candidate = _spec(whole), _spec(wave)
        for name in ("token_reduction", "dispatch_mode", "forward_dispatch_dtype", "backward_dispatch_dtype",
                     "input_replay_dtype", "device_route_receive_factor", "replica_slots_per_rank"):
            assert candidate.get(name) == baseline.get(name), name
        if preset == "aiv_bound":
            assert baseline["dispatch_mode"] == ("pull" if isinstance(planner, HotReplicaPlanner) else "push")
        elif planner is not None:
            assert baseline["dispatch_mode"] == "push"
        ordered = preset == "aiv_bound" and not isinstance(planner, MoonEPPlanner)
        assert candidate["token_reduction"] == ("expert_order_fp32" if ordered else "default")
        assert not candidate["fuse_route_metadata"]
        assert candidate["early_replay_quant_experts"] == 0


@pytest.mark.parametrize("planner", [HotReplicaPlanner(), MoonEPPlanner()])
@pytest.mark.parametrize("preset", [None, "aiv_bound"])
@pytest.mark.parametrize("mode", ["push", "pull"])
def test_exact_mxfp8_replay_selects_indexing(topology, monkeypatch, planner, preset, mode):
    """The selected payload needs indexing even without a preset or fused device planning."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    route = MegaMoeRoutingOptions(planner=planner, dispatch_mode=mode, forward_dispatch_dtype="mxfp8",
                                  input_replay_dtype="mxfp8")
    with closing(MegaMoeExperts(**topology, routing_options=route, precision="mxfp8", preset=preset,
                                recompute_options=MegaMoeRecomputeOptions(permute=True),
                                numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True))) as layer:
        spec = _spec(layer)
        assert spec["route_mode"] == "exact" and spec["dispatch_mode"] == mode
        assert spec["fuse_token_permute"] and not spec["fuse_route_metadata"]
        assert spec["forward_dispatch_dtype"] == spec["input_replay_dtype"] == "mxfp8"


def test_moon_rejects_invalid_order_before_planner_rules(topology):
    """An unknown reduction name is an input error for any planner."""
    with pytest.raises(ValueError, match="token_reduction must be"):
        MegaMoeExperts(**topology, routing_options=MegaMoeRoutingOptions(planner=MoonEPPlanner()),
                       numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, token_reduction="typo"))


def test_legacy_wave_keeps_base_transport_and_order(topology, monkeypatch):
    """The compatibility API still uses its historical wave defaults."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    tuning = MegaMoeTuningOptions(scheduler=MegaMoeSchedulerOptions(policy="token_wave"), compute_split=256)
    with closing(MegaMoeExperts(**topology, precision="mxfp8", tuning_options=tuning,
                                numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True))) as layer:
        assert layer.token_reduction == "default"
        assert _spec(layer)["forward_dispatch_dtype"] == "bf16"
        assert _spec(layer)["dispatch_mode"] == "pull"


@pytest.mark.parametrize("key", ["hidden_size", "num_experts", "top_k"])
@pytest.mark.parametrize("planner", [HotReplicaPlanner(), MoonEPPlanner()])
def test_replica_shape_is_validated_before_planning(topology, key, planner):
    """Reject non-integer dimensions before planner-specific arithmetic."""
    topology[key] = str(topology[key])
    with pytest.raises(ValueError, match=key + " must be a positive integer"):
        MegaMoeExperts(
            **topology, numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
            routing_options=MegaMoeRoutingOptions(planner=planner),
        )
