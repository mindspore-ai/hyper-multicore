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
"""Execution-resource ownership shared by Torch multicore modules."""

from __future__ import annotations

import itertools
import pickle
import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

import torch
import torch.distributed as dist

from hyper_multicore import _automatic, _collective


class RuntimeOwner(Protocol):
    """One identity per process-local communication lease, shared by any number of groups."""

    def detach_runtime(self) -> None:
        """Release the lease or raise with ownership retained for a retry."""


@dataclass
class _Lease:
    """Use a collective binding number on the wire, never a process-local pointer."""

    owner: RuntimeOwner
    number: int
    closing: bool = False
    released: bool = False

    def release(self) -> None:
        """A successful rank only rejoins agreement if another rank has to retry."""
        if not self.released:
            self.owner.detach_runtime()
            self.released = True


class _ExecutionResourceGroup:
    """Process-owned runtime resources shared by compatible modules."""

    def __init__(
        self,
        identifier: int,
        member_token: int,
        specification: Any,
        compatibility_key: Any,
        scope_key: Any,
    ) -> None:
        """Initialize one unbound process-owned resource group."""
        self.identifier = identifier
        self.members = {member_token}
        self.specification = MappingProxyType(specification) if isinstance(specification, dict) else specification
        self.compatibility_key = compatibility_key
        self.scope_key = scope_key
        self.resources = None
        self.binding = None
        self.shared = False
        self.binding_id = None
        self.closing = False
        self.workspace_released = False
        self.closed = False
        self.module_type = None
        self.lease_number = None

    def release_workspace(self) -> None:
        """Acknowledge local completion once, even when a peer must retry."""
        if not self.workspace_released:
            self.resources.close()
            self.workspace_released = True


@dataclass
class _PendingBinding:
    """Keep unpublished workspaces reachable until commit or collective rollback."""

    group: _ExecutionResourceGroup
    abort: Callable[[], None] | None = None
    orphan: _ExecutionResourceGroup | None = None

    def close_workspace(self) -> None:
        """Do not repeat a successful local rollback on peer failure."""
        if self.abort is not None:
            self.abort()
            self.abort = None


class _MulticoreResourceManager:
    """Track lazy resources while their owning modules are alive."""

    def __init__(self) -> None:
        """Initialize empty process resource state."""
        self._next_group_id = itertools.count()
        self._next_member_token = itertools.count()
        self._next_binding_id = itertools.count()
        self._groups: dict[int, _ExecutionResourceGroup] = {}
        self._leases: dict[int, _Lease] = {}
        self.device_failed = False
        self._pending: _PendingBinding | None = None

    def bind(self, module: MulticoreModule, tensor: Any, binding: Any) -> None:
        """Publish only after every rank has constructed and agreed on lease identity."""
        group = module._resource_group  # pylint: disable=protected-access
        pending = _PendingBinding(group)
        self._pending = pending
        number = next(self._next_binding_id)
        lease = None
        error = None
        try:
            resources = module.create_execution_resources(
                tensor, shared=group.shared, active_specifications=self.active_specifications(group.scope_key))
            if resources is None:
                raise ValueError("create_execution_resources must return a workspace")
            pending.abort = lambda: module.abort_execution_resources(resources)
            owner = module.runtime_owner(resources)
            if owner is not None:
                lease = self._leases.get(id(owner))
                if lease is None:
                    lease = _Lease(owner, number)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # A local hook failure must still participate in the binding vote.
            if _automatic.unwinding_device_trap():
                self.device_failed = True
                raise
            error = exc
        lease_number = lease.number if lease is not None else None
        self._agree_binding(lease_number, error)
        if lease is not None:
            self._leases[id(lease.owner)] = lease
        group.binding = binding
        group.binding_id = number
        group.lease_number = lease_number
        group.resources = resources
        self._pending = None

    def _agree_binding(self, lease_number, error):
        """Converge factory failures and compare shared owners before publication."""
        failure = _collective.failure_report(error) if error is not None else None
        peers = _automatic.exchange((lease_number, failure))
        failures = [item[1] for item in peers]
        if not any(failures) and all(item[0] == lease_number for item in peers):
            return
        if error is None:
            if any(failures):
                details = _collective.format_collective_failures(failures)
                error = RuntimeError(f"Multicore resource construction failed on {details}")
            else:
                error = RuntimeError("multicore Runtime lease sharing differs across ranks")
        try:
            self._rollback()
        except BaseException as cleanup:
            # Keep the pending binding for close() and retain the initiating failure.
            raise error from cleanup
        self._pending = None
        raise error

    def needs_rollback(self, group: _ExecutionResourceGroup) -> bool:
        """Return whether this unbound module still owns a rollback retry."""
        return self._pending is not None and self._pending.group is group

    def _rollback(self):
        pending = self._pending
        if pending is None:
            return
        if pending.orphan is not None:
            self._close_group_collectively(pending.orphan)
            pending.orphan = None
        else:
            _automatic.collective_call(pending.close_workspace, stage="multicore workspace rollback")

    def finish_binding(self, target: _ExecutionResourceGroup) -> None:
        """Retain the initiating module's retry path until displaced leases retire."""
        if self._pending is None and not self.device_failed:
            self._pending = _PendingBinding(target)
            self._release_idle_leases()
            self._pending = None

    def _metadata_vote(self, stage: str, prepare: Callable[[], tuple]) -> list:
        """Send local preparation failures in the same exchange as successful metadata."""
        error = None
        try:
            data = prepare()
            # all_gather_object serializes locally before the first collective.
            if dist.is_initialized():
                pickle.dumps(data)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if _automatic.unwinding_device_trap():
                self.device_failed = True
                raise
            error = exc
            data = ()
        failure = _collective.failure_report(error) if error is not None else None
        peers = self._exchange((*data, failure))
        if error is not None:
            raise error
        failures = [peer[-1] for peer in peers]
        if any(failures):
            details = _collective.format_collective_failures(failures)
            raise ValueError(f"Multicore resource {stage} rejected by {details}")
        return peers

    @staticmethod
    def _manifest(bound):
        """Identify workspaces and their shared owners in collective order."""
        return tuple((group.binding_id, group.lease_number, group.closing,
                      None if group.closing else group.resources.lifecycle_signature())
                     for group in bound)

    def recycle(self, module: MulticoreModule, tensor: Any, *, error: Exception | None = None) -> Any:
        """Reconcile orphan slots on first binding, never on a local GC decision."""
        target = module._resource_group  # pylint: disable=protected-access
        bound = self._bound_groups(self._groups.values())
        binding = None

        def prepare() -> tuple:
            """Include tensor validation and every local callback in the first vote."""
            nonlocal binding
            if error is not None:
                raise error
            binding = module._execution_binding(tensor)  # pylint: disable=protected-access
            signature = module.resource_signature(tensor)
            states = []
            for group in bound:
                idle = not group.members and not group.closing and bool(group.resources.can_close())
                compatible = (
                    (group.compatibility_key, group.binding, group.scope_key, group.shared, group.module_type)
                    == (target.compatibility_key, binding, target.scope_key, target.shared, target.module_type)
                )
                states.append((idle, compatible))
            return self._manifest(bound), signature, states

        peers = self._metadata_vote("binding", prepare)
        if any(peer[:2] != peers[0][:2] for peer in peers):
            raise RuntimeError("multicore resource binding order or specifications differ across ranks")
        self._recycle_agreed(target, bound, peers)
        return binding

    def _recycle_agreed(self, target, bound, peers):
        """Move a reusable workspace only after all prior retirements succeed."""
        reusable = None
        for index, group in enumerate(bound):
            if not all(peer[2][index][0] for peer in peers):
                continue
            if reusable is None and all(peer[2][index][1] for peer in peers):
                reusable = group
            else:
                self._pending = _PendingBinding(target, orphan=group)
                self._close_group_collectively(group)
                self._pending = None
        if reusable is not None:
            target.resources, reusable.resources = reusable.resources, None
            target.binding, target.binding_id = reusable.binding, reusable.binding_id
            target.lease_number = reusable.lease_number
            reusable.closed = True
            self._groups.pop(reusable.identifier)

    def create_group(
        self,
        specification: Any,
        compatibility_key: Any,
        scope_key: Any,
    ) -> tuple[_ExecutionResourceGroup, int]:
        """Create one unbound resource group and its first membership token.

        Args:
            specification: Resource specification supplied by the owning module.
            compatibility_key: Key used to determine whether resources can be shared.
            scope_key: Execution scope that owns the resource group.
        """
        group_id = next(self._next_group_id)
        member_token = next(self._next_member_token)
        group = _ExecutionResourceGroup(
            group_id,
            member_token,
            specification,
            compatibility_key,
            scope_key,
        )
        self._groups[group_id] = group
        return group, member_token

    def add_member(self, group: _ExecutionResourceGroup) -> int:
        """Add a new membership token to an existing group.

        Args:
            group: Existing resource group receiving the member.
        """
        member_token = next(self._next_member_token)
        group.members.add(member_token)
        return member_token

    def retire(self, group_id: int, member_token: int) -> None:
        """Retire membership; native resources wait for coordinated shutdown.

        Args:
            group_id: Identifier of the resource group.
            member_token: Membership token to retire.
        """
        group = self._groups.get(group_id)
        if group is None:
            return
        group.members.discard(member_token)
        if group.members or group.resources is not None:
            return
        group.closed = True
        self._groups.pop(group_id, None)

    @staticmethod
    def _exchange(value: Any) -> list[Any]:
        """Exchange lifecycle metadata on the registered communication root."""
        return _automatic.exchange(value)

    def close_member(self, group: _ExecutionResourceGroup, token: int) -> None:
        """Agree before exiting a bound group. GC may have retired different peers locally."""
        if self.needs_rollback(group):
            self.close_groups(())
        if group.closed:
            # A prior attempt may still owe the final lease release.
            self.close_groups(())
            return
        if group.resources is not None:
            if group.shared and not self.device_failed and not _automatic.unwinding_device_trap():
                peers = self._metadata_vote("retirement", lambda: (group.binding_id, group.members == {token}))
                if any(item[0] != group.binding_id for item in peers):
                    raise RuntimeError("multicore shared resource close order differs across ranks")
                if not all(item[1] for item in peers):
                    # A later close, first binding or collective shutdown handles any orphan.
                    self.retire(group.identifier, token)
                    return
            self.close_groups((group,))
            return
        self.retire(group.identifier, token)

    def close_groups(self, groups: Iterable[_ExecutionResourceGroup] | None = None) -> None:
        """Close all automatic owners, or the last explicit member's group.

        Args:
            groups: Selected groups, or all registered groups for automatic cleanup.
        """
        # A device trap also invalidates the communicator used by release. Keep
        # ownership until process exit and never retry that collective at atexit.
        if self.device_failed or _automatic.unwinding_device_trap():
            self.device_failed = True
            return
        self._rollback()
        groups = list(self._groups.values() if groups is None else groups)
        bound = self._bound_groups(groups)
        self._validate_collective_close(bound)
        for group in bound:
            self._close_group_collectively(group)
        for group in groups:
            if group.resources is None:
                group.closed = True
                group.members.clear()
                self._groups.pop(group.identifier, None)
        self._release_idle_leases()
        self._pending = None

    def _release_idle_leases(self) -> None:
        """Retire leases in collective acquisition order after their last workspace closes."""
        live = {group.lease_number for group in self._groups.values() if group.resources is not None}
        for key, lease in tuple(self._leases.items()):
            if lease.number not in live:
                lease.closing = True
                _automatic.collective_call(lease.release, stage="multicore Runtime release")
                del self._leases[key]
        if not live and not self._leases:
            self._next_binding_id = itertools.count()
            _automatic.unregister(self.close_groups)

    def require_bindable(self) -> None:
        """Do not reattach a lease whose collective retirement is still pending."""
        if self._pending is not None:
            raise RuntimeError("Finish pending multicore binding rollback before binding new resources")
        if any(lease.closing for lease in self._leases.values()):
            raise RuntimeError("Finish pending Runtime release before binding new resources")

    @staticmethod
    def _bound_groups(groups: Iterable[_ExecutionResourceGroup]) -> list[_ExecutionResourceGroup]:
        """Order native owners by collective binding rather than local construction."""
        return sorted((group for group in groups if group.resources is not None), key=lambda group: group.binding_id)

    def _validate_collective_close(self, bound: list[_ExecutionResourceGroup]) -> None:
        """Require matching idle resources on every rank before release."""
        def prepare() -> tuple:
            """Check readiness and the leases that will survive a partial close."""
            groups = self._bound_groups(self._groups.values())
            active = tuple((group.binding_id, group.lease_number) for group in groups)
            manifest = self._manifest(bound), active, tuple(lease.number for lease in self._leases.values())
            return manifest, all(group.closing or group.resources.can_close() for group in bound)

        peers = self._metadata_vote("close", prepare)
        if any(peer[0] != peers[0][0] for peer in peers):
            raise RuntimeError("multicore resource manifests differ across ranks")
        if not all(peer[1] for peer in peers):
            raise RuntimeError("multicore cleanup requires idle workspaces and no pending backward graphs")

    def _close_group_collectively(self, group: _ExecutionResourceGroup) -> None:
        """Close group resources collectively while retaining ownership on failure."""
        group.closing = True
        _automatic.collective_call(group.release_workspace, stage="multicore resource close")
        # Ownership transfers only after every peer succeeds; retries require the same manifest.
        group.resources = None
        group.binding = None
        group.closed = True
        group.members.clear()
        self._groups.pop(group.identifier, None)

    def active_specifications(self, scope_key: Any) -> tuple[Any, ...]:
        """Return one specification per live or native-bound resource group.

        Args:
            scope_key: Execution scope whose resource groups are selected.
        """
        specifications = []
        for group in self._groups.values():
            same_scope = group.scope_key == scope_key
            is_active = bool(group.members) or group.resources is not None
            if same_scope and is_active:
                specifications.append(group.specification)
        return tuple(specifications)


_RESOURCE_MANAGER = _MulticoreResourceManager()


class MulticoreModule(torch.nn.Module):
    """Base class for Torch modules that lazily own multicore resources."""

    def __init__(
        self,
        *,
        resource_specification: Any,
        resource_compatibility_key: Any,
        resource_scope_key: Any,
    ) -> None:
        """Initialize an unbound, process-owned execution-resource group."""
        super().__init__()
        group, member_token = _RESOURCE_MANAGER.create_group(
            resource_specification,
            resource_compatibility_key,
            resource_scope_key,
        )
        self._resource_group = group
        self._resource_member_token = member_token
        self._resource_closed = False
        self._resource_finalizer = weakref.finalize(
            self,
            _RESOURCE_MANAGER.retire,
            group.identifier,
            member_token,
        )

    @classmethod
    def share_execution_resources(cls, modules: Iterable[MulticoreModule]) -> None:
        """Share one synchronous workspace among compatible serial modules.

        Sharing must be configured before any member executes. Modules retain
        independent parameters and optimizer state.

        Args:
            modules: Compatible modules that execute serially.
        """
        members = tuple(modules)
        first_group = cls._validate_shared_members(members)
        if all(
            member._resource_group is first_group  # pylint: disable=protected-access
            for member in members
        ):
            return
        cls._validate_unbound_groups(members, first_group)
        first_group.shared = True
        for member in members[1:]:
            member._move_to_resource_group(first_group)  # pylint: disable=protected-access

    @classmethod
    def _validate_shared_members(
        cls,
        members: tuple[MulticoreModule, ...],
    ) -> _ExecutionResourceGroup:
        """Validate the requested members and return the leading group."""
        if not members:
            raise ValueError("shared multicore execution requires at least one module.")
        if len({id(member) for member in members}) != len(members):
            raise ValueError("shared multicore execution cannot contain duplicate modules.")
        if any(not isinstance(member, cls) for member in members):
            actual = [type(member).__name__ for member in members]
            raise TypeError(
                f"all shared modules must be {cls.__name__} instances, got {actual}."
            )
        if any(member._resource_closed or member._resource_group.closed  # pylint: disable=protected-access
               for member in members):
            raise RuntimeError("closed multicore modules cannot share execution resources.")
        if any(member._resource_group.closing  # pylint: disable=protected-access
               for member in members):
            raise RuntimeError("closing multicore modules cannot share execution resources.")
        concrete_types = {type(member) for member in members}
        if len(concrete_types) != 1:
            raise TypeError("shared multicore execution requires one concrete module type.")
        return members[0]._resource_group  # pylint: disable=protected-access

    @staticmethod
    def _validate_unbound_groups(
        members: tuple[MulticoreModule, ...],
        first_group: _ExecutionResourceGroup,
    ) -> None:
        """Require compatible, single-member groups before merging them."""
        for member in members:
            group = member._resource_group  # pylint: disable=protected-access
            if (group.compatibility_key != first_group.compatibility_key
                    or group.scope_key != first_group.scope_key):
                raise ValueError(
                    "shared multicore modules must have identical configuration and scope."
                )
            if group.resources is not None or group.binding is not None or len(group.members) != 1:
                raise RuntimeError(
                    "execution resources must be shared before first use or previous grouping."
                )

    def _move_to_resource_group(self, target: _ExecutionResourceGroup) -> None:
        """Move this module to ``target`` without invoking native cleanup."""
        old_group = self._resource_group
        old_token = self._resource_member_token
        self._resource_finalizer.detach()
        _RESOURCE_MANAGER.retire(
            old_group.identifier,
            old_token,
        )
        member_token = _RESOURCE_MANAGER.add_member(target)
        self._resource_group = target
        self._resource_member_token = member_token
        self._resource_finalizer = weakref.finalize(
            self,
            _RESOURCE_MANAGER.retire,
            target.identifier,
            member_token,
        )

    @property
    def resource_specification(self) -> Any:
        """Return the group specification. Dictionary keys are read-only for consumers."""
        return self._resource_group.specification

    @property
    def resources_shared(self) -> bool:
        """Whether compatible serial modules share this workspace."""
        return self._resource_group.shared

    @property
    def bound_resources(self) -> Any:
        """Inspect the current resources without creating or transferring ownership."""
        return self._resource_group.resources

    def set_resource_compatibility_key(self, key: Any) -> None:
        """Finish a layout-dependent compatibility key before the first binding."""
        group = self._resource_group
        if self._resource_closed or group.closed or group.closing or group.resources is not None:
            raise RuntimeError("Resource compatibility can only change before first binding")
        group.compatibility_key = key

    def reject_execution_binding(self, error: Exception) -> None:
        """Join the existing first-use exchange even without a valid input tensor."""
        _RESOURCE_MANAGER.require_bindable()
        _automatic.register(_RESOURCE_MANAGER.close_groups, self.resource_root())
        try:
            _RESOURCE_MANAGER.recycle(self, None, error=error)
        finally:
            _RESOURCE_MANAGER.finish_binding(self._resource_group)

    def execution_resources(self, tensor: Any) -> Any:
        """Create or return resources bound to ``tensor`` device and dtype."""
        if _RESOURCE_MANAGER.device_failed:
            raise RuntimeError("NPU device trap requires a process restart")
        if self._resource_closed or self._resource_group.closed:
            raise RuntimeError("cannot execute a closed multicore module.")
        if self._resource_group.closing:
            raise RuntimeError("cannot execute a closing multicore module; finish cleanup before reuse.")
        group = self._resource_group
        if group.resources is None:
            _RESOURCE_MANAGER.require_bindable()
            group.module_type = type(self)
            _automatic.register(_RESOURCE_MANAGER.close_groups, self.resource_root())
            try:
                binding = _RESOURCE_MANAGER.recycle(self, tensor)
                if group.resources is None:
                    _RESOURCE_MANAGER.bind(self, tensor, binding)
            finally:
                _RESOURCE_MANAGER.finish_binding(self._resource_group)
        elif (binding := self._execution_binding(tensor)) != group.binding:
            raise ValueError(
                "multicore resources are bound to the first input device/dtype "
                f"{group.binding}, got {binding}."
            )
        return group.resources

    # Existing device replay runners use the original spelling.
    _get_execution_resources = execution_resources

    def resource_signature(self, tensor: Any) -> Any:
        """Identify a collective first binding without rank-local device indices."""
        return type(self).__module__, type(self).__qualname__, str(tensor.dtype)

    def abort_execution_resources(self, resources: Any) -> None:
        """Undo a completed factory on a rejected first binding, before lease transfer.

        Override when the factory also acquires a private Runtime reference. The
        default closes the workspace and leaves caller-owned leases untouched.
        """
        resources.close()

    def runtime_owner(self, resources: Any) -> RuntimeOwner | None:
        """Return the stable owner of one lease, or None for resources needing no final release."""
        del resources

    def resource_root(self) -> Any:
        """Return the communication dependency used by these resources."""
        return dist.group.WORLD

    @staticmethod
    def _execution_binding(tensor: Any) -> tuple[Any, Any]:
        """Return the tensor binding used for resource compatibility."""
        try:
            return tensor.device, tensor.dtype
        except AttributeError as error:
            raise TypeError("multicore modules require a Torch tensor input.") from error

    def create_execution_resources(
        self,
        tensor: Any,
        *,
        shared: bool,
        active_specifications: tuple[Any, ...],
    ) -> Any:
        """Create resources for the first input binding."""
        raise NotImplementedError

    def close(self) -> None:
        """Release this member, closing shared resources only after the last member.

        Call in the same order on all communication Root ranks after the last backward.
        Recoverable failures retain ownership for retry; partially closed modules
        cannot execute again. Native communication failures may require restart.
        """
        if self._resource_closed:
            return
        _RESOURCE_MANAGER.close_member(self._resource_group, self._resource_member_token)
        self._resource_closed = True
        self._resource_finalizer.detach()
