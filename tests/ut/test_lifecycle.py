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
"""CPU regressions for retryable explicit and automatic resource ownership."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from torch import Tensor, ones
from torch.autograd import Function

from hyper_multicore import _automatic, _collective
from hyper_multicore.modules import module as module_api
from hyper_multicore.modules.mega_moe.backends.bf16.autograd import _release_completed_graph
from hyper_multicore.modules.mega_moe.workspace import MegaMoeWorkspace
from tests.common.mark_utils import arg_mark

# pylint: disable=protected-access


class _Graph(Function):  # pylint: disable=abstract-method
    """Exercise the production lease with a real CPU autograd context."""

    @staticmethod
    # pylint: disable-next=arguments-differ
    def forward(ctx: Any, tensor: Tensor, workspace: MegaMoeWorkspace) -> Tensor:
        """Attach a lease to the autograd context."""
        ctx.workspace = workspace
        workspace.track_graph(ctx)
        return tensor.clone()

    @staticmethod
    # pylint: disable-next=arguments-differ
    def backward(ctx: Any, gradient: Tensor) -> tuple[Tensor, None]:
        """Release the lease only when backward will not retain the graph."""
        _release_completed_graph(ctx, ctx.workspace)
        return gradient, None


class TestLifecycle(unittest.TestCase):
    """Exercise public cleanup using real membership and mocked native resources."""

    def setUp(self) -> None:
        """Isolate resource ownership and mock distributed initialization."""
        self.manager = module_api._MulticoreResourceManager()
        self.register = _automatic.register
        for patcher in (
            patch.object(module_api, "_RESOURCE_MANAGER", self.manager),
            patch.object(module_api.dist, "is_initialized", return_value=False),
            patch.object(_automatic, "register"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _bind(self, owner=None, scope="scope"):
        """Lazily bind a module to mocked native resources."""
        member = module_api.MulticoreModule(
            resource_specification="spec", resource_compatibility_key="key", resource_scope_key=scope)
        resources = Mock()
        resources.can_close.return_value = True
        resources.lifecycle_signature.return_value = ("test",)
        with (patch.object(member, "create_execution_resources", return_value=resources),
              patch.object(member, "runtime_owner", return_value=owner)):
            member.execution_resources(SimpleNamespace(device="cpu", dtype="float32"))
        return member, resources

    def test_rejected_binding_precedes_signature_check(self):
        """A failed peer joins the first exchange without binding native resources."""
        member = module_api.MulticoreModule(
            resource_specification="spec", resource_compatibility_key="key", resource_scope_key="scope")
        with patch.object(self.manager, "_exchange", side_effect=lambda value: [
                value, ((), None, [], ("ValueError", "invalid route"))]) as exchange:
            with self.assertRaisesRegex(ValueError, "rank=1: ValueError: invalid route"):
                member.execution_resources(SimpleNamespace(device="cpu", dtype="float32"))
        exchange.assert_called_once()
        self.assertIsNone(member._resource_group.resources)
        member.close()

    def test_fatal_device_trap_skips_collective_release(self):
        """Neither explicit close nor exit can use a trapped rank's communicator."""
        member, resources = self._bind()
        trap = RuntimeError("NPU function error: device error type 3, error code is 507015")
        with patch.object(self.manager, "_exchange") as exchange:
            try:
                raise ValueError("invalid route") from trap
            except ValueError:
                member.close()
            self.manager.close_groups()
            exchange.assert_not_called()
        resources.close.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "process restart"):
            self._bind()

    def test_failed_close_retains_handles_for_retry(self):
        """Failed explicit close keeps its finalizer, handles and retry path."""
        member, resources = self._bind()
        resources.close.side_effect = RuntimeError("busy")
        with self.assertRaisesRegex(RuntimeError, "busy"):
            member.close()
        self.assertIs(member._resource_group.resources, resources)
        self.assertTrue(member._resource_finalizer.alive)
        with self.assertRaisesRegex(RuntimeError, "closing"):
            member.execution_resources(None)
        resources.close.side_effect = None
        member.close()
        member.close()
        self.assertEqual(resources.close.call_count, 2)

    def test_collective_failure_reports_only_failed_ranks(self) -> None:
        """Callback and convergence failures omit internal payloads."""
        local_error = RuntimeError("same failure")
        failures = [
            ("RuntimeError", "same failure"),
            None,
            ("RuntimeError", "same failure"),
            ("ValueError", "different failure"),
        ]
        with (
            patch.object(_collective, "exchange", return_value=failures),
            self.assertRaises(RuntimeError) as raised,
        ):
            _automatic.collective_call(
                Mock(side_effect=local_error),
                stage="multicore test stage",
            )

        self.assertEqual(
            str(raised.exception),
            "multicore test stage failed on ranks=[0, 2]: same failure; "
            "rank=3: ValueError: different failure",
        )
        self.assertIs(raised.exception.__cause__, local_error)
        self.assertNotIn("None", str(raised.exception))

        for exchange_error, expected_summary in (
            (RuntimeError("gather unavailable"), "gather unavailable"),
            (ValueError("invalid group"), "ValueError: invalid group"),
        ):
            with (
                patch.object(_collective.dist, "is_initialized", return_value=True),
                patch.object(_collective.dist, "get_world_size", side_effect=exchange_error),
                self.assertRaises(RuntimeError) as convergence,
            ):
                _collective.collective_call(
                    Mock(side_effect=local_error),
                    stage="multicore resource construction",
                    rank_label="root_rank",
                    group=None,
                )

            self.assertEqual(
                str(convergence.exception),
                "multicore resource construction failed while converging root_rank results: "
                f"{expected_summary}",
            )
            self.assertIsInstance(convergence.exception, _collective.CollectiveConvergenceError)
            self.assertIs(convergence.exception.__cause__, exchange_error)

    def test_collective_exchange_accepts_an_explicit_group(self) -> None:
        """Automatic calls use the registered Root; shared calls use an explicit group."""
        registered_group = object()
        explicit_group = object()
        gathered_groups = []

        def gather(values: list[Any], value: Any, *, group: Any) -> None:
            """Record the selected group and return the local value."""
            gathered_groups.append(group)
            values[0] = value

        with (
            patch.object(_automatic._CLEANUP, "root_group", registered_group),
            patch.object(_collective.dist, "is_initialized", return_value=True),
            patch.object(_collective.dist, "get_world_size", return_value=1),
            patch.object(_collective.dist, "all_gather_object", side_effect=gather),
        ):
            self.assertEqual(_automatic.exchange("default"), ["default"])
            _automatic.collective_call(Mock(), stage="registered close")
            self.assertEqual(
                _collective.exchange("explicit", group=explicit_group, failure_prefix="exchange failed"), ["explicit"]
            )
            self.assertEqual(_collective.exchange("world", group=None, failure_prefix="exchange failed"), ["world"])
            _collective.collective_call(Mock(), stage="explicit close", group=explicit_group)

        self.assertEqual(gathered_groups, [registered_group, registered_group, explicit_group, None, explicit_group])
        with (
            patch.object(_collective.dist, "is_initialized", return_value=False),
            patch.object(_collective.dist, "all_gather_object") as gather_mock,
        ):
            for group in (None, explicit_group):
                observed = _collective.exchange("local", group=group, failure_prefix="exchange failed")
                self.assertEqual(observed, ["local"])
            gather_mock.assert_not_called()
        for method in ("is_initialized", "get_world_size", "all_gather_object"):
            error = ValueError("invalid communicator")
            with (
                self.subTest(method=method),
                patch.object(_collective.dist, "is_initialized", return_value=True),
                patch.object(_collective.dist, "get_world_size", return_value=1),
                patch.object(_collective.dist, method, side_effect=error),
                self.assertRaises(_collective.CollectiveConvergenceError) as raised,
            ):
                _collective.exchange("state", group=explicit_group, failure_prefix="exchange failed")
            self.assertIs(raised.exception.__cause__, error)
            self.assertIn("ValueError: invalid communicator", str(raised.exception))

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_remote_failure_keeps_successful_rank_registered(self):
        """Feature: remote failure keeps successful rank registered.
        Description: Report remote failure after local resource or runtime close succeeds.
        Expectation: Peer resource/runtime failures retain retry ownership without double release.
        """
        for stage in (1, 2):
            owner = Mock()
            member, resources = self._bind(owner)
            release = owner.detach_runtime
            failures = Mock(side_effect=[None] * (stage - 1) + [("RuntimeError", "remote failed")])
            with patch.object(_collective, "exchange", side_effect=lambda value, failures=failures, **_kwargs: [
                    value, failures() if value is None else value]):
                with self.assertRaisesRegex(RuntimeError, "remote failed"):
                    member.close()
            self.assertFalse(member._resource_closed)
            self.assertEqual(release.call_count, int(stage == 2))
            member.close()
            release.assert_called_once_with()
            resources.close.assert_called_once_with()
            self.assertFalse(self.manager._groups)
            self.assertFalse(self.manager._leases)

    def test_distinct_leases_and_shared_owner(self):
        """Each independent owner detaches exactly once, after its last workspace."""
        for reverse in (False, True):
            first, second = Mock(), Mock()
            a, _ = self._bind(first)
            b, _ = self._bind(second, "other")
            c, _ = self._bind(first)
            if reverse:
                a, c = c, a
                b.close()
                second.detach_runtime.assert_called_once_with()
            a.close()
            first.detach_runtime.assert_not_called()
            c.close()
            first.detach_runtime.assert_called_once_with()
            b.close()
            b.close()
            second.detach_runtime.assert_called_once_with()

    def test_binding_hook_failure_is_atomic(self):
        """An exception after allocation cannot poison an existing group or leak the new workspace."""
        healthy, _ = self._bind()
        candidate = module_api.MulticoreModule(
            resource_specification="new", resource_compatibility_key="new", resource_scope_key="new")
        workspace = Mock()
        tensor = SimpleNamespace(device="cpu", dtype="float32")
        with (patch.object(candidate, "create_execution_resources", return_value=workspace),
              patch.object(candidate, "runtime_owner", side_effect=ValueError("lookup failed")),
              self.assertRaisesRegex(ValueError, "lookup failed")):
            candidate.execution_resources(tensor)
        self.assertIsNone(candidate.bound_resources)
        workspace.close.assert_called_once_with()
        healthy.close()
        self.manager.close_groups()
        self.assertFalse(self.manager._groups)

    def test_owner_failure_survives_failed_rollback(self):
        """Keep the owner failure primary and retry the failed workspace only on close."""
        candidate = module_api.MulticoreModule(
            resource_specification="new", resource_compatibility_key="new", resource_scope_key="new")
        workspace = Mock()
        workspace.close.side_effect = [RuntimeError("abort failed"), None]
        first = ValueError("lookup failed")
        with (patch.object(candidate, "create_execution_resources", return_value=workspace),
              patch.object(candidate, "runtime_owner", side_effect=first),
              self.assertRaises(ValueError) as failure):
            candidate.execution_resources(SimpleNamespace(device="cpu", dtype="float32"))
        self.assertIs(failure.exception, first)
        self.assertIn("abort failed", str(first.__cause__))
        self.assertIsNone(candidate.bound_resources)
        candidate.close()
        candidate.close()
        self.assertEqual(workspace.close.call_count, 2)

    def test_remote_binding_failure_and_rollback_retry(self):
        """Do not release a live heap or repeat a successful rollback on a failed peer vote."""
        for shared in (True, False):
            current = Mock()
            healthy, _ = self._bind(current)
            owner = current if shared else Mock()
            candidate = module_api.MulticoreModule(
                resource_specification="new", resource_compatibility_key="new", resource_scope_key="new")
            workspace = Mock()
            tensor = SimpleNamespace(device="cpu", dtype="float32")

            def vote(value: tuple[Any, ...]) -> list[tuple[Any, ...]]:
                """Reject construction on the simulated peer after the initial agreement."""
                if len(value) == 2:
                    return [value, (None, ("ValueError", "peer owner failed"))]
                return [value, value]

            with (patch.object(candidate, "create_execution_resources", return_value=workspace),
                  patch.object(candidate, "runtime_owner", return_value=owner),
                  patch.object(_automatic, "exchange", side_effect=vote),
                  patch.object(_collective, "exchange", return_value=[None, ("RuntimeError", "peer rollback")]),
                  self.assertRaisesRegex(RuntimeError, "peer owner failed") as failure):
                candidate.execution_resources(tensor)
            self.assertIn("peer rollback", str(failure.exception.__cause__))
            self.assertIsNone(candidate.bound_resources)
            with self.assertRaisesRegex(RuntimeError, "pending multicore binding rollback"):
                self._bind()
            candidate.close()
            workspace.close.assert_called_once_with()
            current.detach_runtime.assert_not_called()
            healthy.close()
            current.detach_runtime.assert_called_once_with()
            if not shared:
                owner.detach_runtime.assert_not_called()

    def test_orphan_retirement_preserves_same_owner_handoff(self):
        """Repeated scope changes retain exactly the lease of the last workspace."""
        owners = [Mock() for _ in range(4)]
        for index, owner in enumerate(owners):
            member, _ = self._bind(owner, str(index))
            self.assertEqual(len(self.manager._leases), 1)
            del member
        last, _ = self._bind(owners[-1], "replacement")
        for owner in owners[:-1]:
            owner.detach_runtime.assert_called_once_with()
        owners[-1].detach_runtime.assert_not_called()
        last.close()
        owners[-1].detach_runtime.assert_called_once_with()

    def test_root_switch_requires_complete_retirement(self):
        """A rejected root must not redirect metadata or release even after a failed detach."""
        first, second = object(), object()
        cleanup = _automatic._Cleanup()
        cleanup.installed = True
        owner = Mock()
        owner.detach_runtime.side_effect = [ValueError("busy"), None]
        with (patch.object(_automatic, "_CLEANUP", cleanup),
              patch.object(_automatic, "register", self.register),
              patch.object(module_api.MulticoreModule, "resource_root", return_value=first) as root):
            member, _ = self._bind(owner)
            root.return_value = second
            with self.assertRaisesRegex(RuntimeError, "communication root"):
                self._bind()
            self.assertIs(cleanup.root_group, first)
            with self.assertRaisesRegex(RuntimeError, "busy"):
                member.close()
            with self.assertRaisesRegex(RuntimeError, "pending Runtime"):
                self._bind()
            self.assertIs(cleanup.root_group, first)
            member.close()
            replacement, _ = self._bind()
            self.assertIs(cleanup.root_group, second)
            self.assertNotIn(first, cleanup.dependencies)
            replacement.close()
            self.assertIsNone(cleanup.callback)

    def test_partial_release_retry(self):
        """Automatic cleanup resumes at the failed owner and blocks new bindings."""
        owners = [Mock() for _ in range(3)]
        members = [self._bind(owner)[0] for owner in owners]
        owners[1].detach_runtime.side_effect = [RuntimeError("retry"), None]
        with self.assertRaisesRegex(RuntimeError, "retry"):
            self.manager.close_groups()
        with self.assertRaisesRegex(RuntimeError, "pending Runtime"):
            self._bind()
        self.manager.close_groups()
        for member in members:
            member.close()
        self.assertEqual([o.detach_runtime.call_count for o in owners], [1, 2, 1])

    def test_resource_scope_and_binding_contract(self):
        """Different scopes never share and binding freezes compatibility."""
        a, b = [module_api.MulticoreModule(resource_specification={"k": 1},
                                          resource_compatibility_key="k", resource_scope_key=scope)
                for scope in ("a", "b")]
        with self.assertRaisesRegex(ValueError, "scope"):
            module_api.MulticoreModule.share_execution_resources([a, b])
        with self.assertRaises(TypeError):
            a.resource_specification["k"] = 2
        a.set_resource_compatibility_key("updated")
        a.close()
        b.close()
        member, resources = self._bind()
        self.assertIs(member.bound_resources, resources)
        with self.assertRaisesRegex(RuntimeError, "first binding"):
            member.set_resource_compatibility_key(None)
        member.close()

    def test_retained_graph_and_partial_free(self):
        """A retained graph blocks close; retry never repeats a successful free."""
        workspace = MegaMoeWorkspace(shared=False)
        output = _Graph.apply(ones(1, requires_grad=True), workspace)
        output.sum().backward(retain_graph=True)
        with self.assertRaisesRegex(RuntimeError, "backward graphs"):
            workspace.close()
        output.sum().backward()
        self.assertTrue(workspace.can_close())
        workspace.expert_buffer, workspace.routed_buffer = Mock(), Mock()
        with patch("hyper_multicore.modules.mega_moe.workspace.shmem.free",
                   side_effect=[None, RuntimeError("free failed"), None]) as free:
            with self.assertRaisesRegex(RuntimeError, "free failed"):
                workspace._free_symmetric_tensors()
            self.assertIsNone(workspace.expert_buffer)
            workspace._free_symmetric_tensors()
        self.assertEqual(free.call_count, 3)

    def test_orphan_pool_reuses_and_evicts_without_explicit_close(self):
        """Repeated model replacement reuses one slot and evicts incompatible orphans."""
        owner = Mock()
        member, resources = self._bind(owner)
        for _ in range(8):
            del member
            member, _ = self._bind()
            self.assertIs(member._resource_group.resources, resources)
            self.assertEqual(len(self.manager._groups), 1)
        member._resource_group.compatibility_key = "different"
        del member
        replacement, _ = self._bind()
        resources.close.assert_called_once_with()
        release = owner.detach_runtime
        release.assert_called_once_with()
        replacement.close()
        release.assert_called_once_with()

    def test_workspace_retry_keeps_stages_aligned_and_rejects_claim(self):
        """A local free failure retains the event and re-enters both barriers on retry."""
        root_group = object()
        workspace = MegaMoeWorkspace(
            shared=False, completion_event=Mock(), gmm_workspace=Mock(),
            heap_manager=SimpleNamespace(root_group=root_group, access=nullcontext),
        )
        workspace.gmm_workspace.untyped_storage.return_value.resize_.side_effect = [RuntimeError("busy"), None]
        with (
            patch("hyper_multicore.modules.mega_moe.workspace.torch.npu", create=True),
            patch("hyper_multicore.modules.mega_moe.workspace.shmem.host_barrier") as barrier,
            patch.object(_automatic._CLEANUP, "root_group", object()),
            patch.object(_collective.dist, "is_initialized", return_value=True),
            patch.object(_collective.dist, "get_world_size", return_value=2),
            patch.object(_collective.dist, "all_gather_object", side_effect=lambda values, value, **_kwargs:
                         values.__setitem__(slice(None), [value, value])) as gather,
        ):
            with self.assertRaisesRegex(RuntimeError, "busy"):
                workspace.close()
            self.assertIsNotNone(workspace.completion_event)
            with self.assertRaisesRegex(RuntimeError, "closing"):
                workspace.claim()
            workspace.close()
            with patch.object(_collective, "exchange", side_effect=lambda value, **_kwargs: [
                    value, False if isinstance(value, bool) else value]) as remote_exchange:
                workspace.close()
            self.assertEqual(remote_exchange.call_count, 5)
            self.assertTrue(all(call.kwargs["group"] is root_group for call in remote_exchange.call_args_list))
        self.assertEqual(gather.call_count, 10)
        self.assertTrue(all(call.kwargs["group"] is root_group for call in gather.call_args_list))
        self.assertEqual(barrier.call_count, 6)
        self.assertIsNone(workspace.completion_event)

    def test_orphan_reuse_requires_all_ranks_idle(self):
        """A remote live owner or a local graph blocks reuse without blocking allocation."""
        member, resources = self._bind()
        del member
        resources.can_close.return_value = False
        replacement, _ = self._bind()
        self.assertIsNot(replacement._resource_group.resources, resources)
        resources.can_close.return_value = True
        del replacement
        with patch.object(self.manager, "_exchange", side_effect=lambda value: [
                value, (value[0], value[1], [(False, compatible) for _, compatible in value[2]], None)]):
            replacement, _ = self._bind()
        self.assertIsNot(replacement._resource_group.resources, resources)
        resources.close.assert_not_called()

    def test_backend_hook_orders_cleanup_and_preserves_retry(self):
        """Backend interception covers aliases, unrelated groups, exit and release errors."""
        events = []
        backend = type("Backend", (), {"shutdown": Mock(side_effect=lambda *_: events.append("backend"))})
        dependency, unrelated = backend(), backend()
        cleanup = _automatic._Cleanup()
        callback = Mock(side_effect=lambda: events.append("resources"))
        with patch.object(_automatic.c10d, "ProcessGroup", backend), patch.object(_automatic.atexit, "register"):
            cleanup.install()
            cleanup.install()
            cleanup.callback = callback
            cleanup.dependencies.add(dependency)
            unrelated.shutdown()
            callback.assert_not_called()
            callback.side_effect = RuntimeError("free failed")
            with self.assertRaisesRegex(RuntimeError, "free failed"):
                dependency.shutdown()
            self.assertEqual(events, ["backend"])
            callback.side_effect = lambda: events.append("resources")
            dependency.shutdown()
            cleanup.at_exit()
            self.assertEqual(events, ["backend", "resources", "backend"])
            self.assertIsNone(cleanup.callback)
