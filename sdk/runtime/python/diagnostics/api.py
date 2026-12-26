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
"""Generic MegaKernel integration without imports of concrete diagnostic tools."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from hyper_multicore.diagnostics.common.call import DiagnosticCall, LaunchContext, TraceAnnotationCapture
from hyper_multicore.diagnostics.common.graph import DiagnosticSpec, GraphDiagnosticMetadata, ProfileRecordFormatter
from hyper_multicore.diagnostics.common.runtime import PreparedDiagnosticRuntime
from hyper_multicore.diagnostics.common.session import _get_active_session
from hyper_multicore.scheduler.config import RuntimeConfigC, TaskDescC
from hyper_multicore.scheduler.graph import ComputeGraph, OperatorNode


def is_tensor_dump_active() -> bool:
    """Report whether the current diagnostic window captures tensor operands."""
    session = _get_active_session("dumper")
    return session is not None and session.should_prepare_call()


class MegaKernelDiagnostics:
    """A reusable normal runtime and optional tool-independent launch boundary."""

    def __init__(self, runtime: PreparedDiagnosticRuntime) -> None:
        """Bind a normal runtime without evaluating diagnostic graph semantics."""
        self._runtime = runtime

    @property
    def runtime_config_tensor(self) -> torch.Tensor:
        """Return the original normal execution configuration."""
        return self._runtime.runtime_config_tensor

    @property
    def requires_diagnostic_launch(self) -> bool:
        """Return whether the active session's schedule requires call preparation.

        This includes profiler warmup and Kernel dump's Host-only capture.
        Invocation-specific selection is deferred to the session's prepare_call().
        """
        session = _get_active_session()
        return session is not None and session.should_prepare_call()

    @property
    def metadata(self) -> GraphDiagnosticMetadata:
        """Resolve shared graph metadata explicitly for diagnostics or inspection."""
        return self._runtime.metadata

    def launch(
        self, parameters: Sequence[torch.Tensor | None], *, direction: str,
        event_counters: torch.Tensor | None = None,
        tags: dict[str, str] | None = None,
        capture_trace_annotation: TraceAnnotationCapture | None = None,
    ) -> DiagnosticCall:
        """Select exactly one tool, or return an ordinary no-op context.

        Standard adapters use execute_plan. This lower-level context is available to custom launchers.

        Args:
            parameters: Complete native ABI bindings for this invocation.
            direction: Forward or backward invocation direction.
            event_counters: Existing execution-owned event counters, if any.
            capture_trace_annotation: Optional snapshot of detailed trace metadata after device synchronization.
        """
        context = LaunchContext(
            self._runtime, parameters, direction, event_counters, tags, capture_trace_annotation,
        )
        session = _get_active_session()
        if session is None or not session.should_prepare_call():
            return DiagnosticCall(context.ordinary_arguments())
        return self._prepare_call(session, context)

    def _prepare_call(self, session, context: LaunchContext) -> DiagnosticCall:
        """Use the same session snapshot for selection, validation and submission."""
        parameters, direction = context.parameters, context.direction
        if len(parameters) != self._runtime.parameter_count:
            raise ValueError(f"launch expects {self._runtime.parameter_count} ABI parameters, got {len(parameters)}")
        if direction not in ("forward", "backward"):
            raise ValueError(f"invalid MegaKernel direction {direction!r}")
        return session.prepare_call(context)

    @staticmethod
    def execute_plan(
        plan: MegaKernelDiagnostics | Callable[[], MegaKernelDiagnostics],
        submit: Callable[[Any, Any, Any], Any],
        parameters: Sequence[torch.Tensor | None] | Callable[[], Sequence[torch.Tensor | None]],
        *, direction: str, event_counters: torch.Tensor | None = None,
        ordinary: Callable[[], Any] | None = None,
        tags: Callable[[], dict[str, str] | None] | None = None,
        annotation_factory: Callable[[], TraceAnnotationCapture | None] | None = None,
        profile_only: bool = False,
    ) -> Any:
        """Run a standard graph, automatically honoring the active collection schedule.

        submit receives the runtime, event counters and trace buffer in native ABI order.
        An alternate ordinary entry can omit the buffer or use a different output ABI.
        Factories for bindings, tags and annotations run only inside a collection window.
        """
        session = _get_active_session()
        if session is None or not session.should_prepare_call():
            if ordinary is not None:
                return ordinary()
            runtime = (plan() if callable(plan) else plan).runtime_config_tensor
            return submit(runtime, event_counters, runtime if event_counters is None else event_counters)
        if profile_only and _get_active_session("profiler") is not session:
            raise RuntimeError("Tensor dumps are unsupported for this execution plan")
        selected = plan() if callable(plan) else plan
        return MegaKernelDiagnostics._submit_selected(
            selected, session, submit, parameters() if callable(parameters) else parameters,
            direction, event_counters, tags() if tags is not None else None,
            annotation_factory() if annotation_factory is not None else None,
        )

    def _submit_selected(self, session, submit, parameters, direction, event_counters, tags, annotation):
        """Submit the materialized bindings using the session that selected this call."""
        context = LaunchContext(self._runtime, parameters, direction, event_counters, tags, annotation)
        with self._prepare_call(session, context) as call:
            return submit(call.runtime_config_tensor, call.event_counters, call.diagnostic_buffer)


execute_plan = MegaKernelDiagnostics.execute_plan


def prepare_mega_kernel_diagnostics(
    graph: ComputeGraph | None, runtime_config: RuntimeConfigC, *, kernel_name: str,
    parameter_count: int, device: torch.device | str, rank: int = 0, owner_label: str = "Owner",
    owner_resolver: Callable[[OperatorNode, TaskDescC, Any], int | None] | None = None,
    owner_context: Any = None,
    execution_mode: str = "event_driven", vector_worker_stride: int = 2,
    graph_adapter: Callable[[Any, RuntimeConfigC], ComputeGraph] | None = None,
    profile_extra_stages: Mapping[int, str] | None = None,
    profile_extra_aic_records_per_task: int = 0,
    profile_extra_aiv_records_per_worker: int = 0,
    profile_record_floors: Mapping[str, tuple[int, int]] | None = None,
    profile_stage_names: Mapping[int, str] | None = None,
    profile_separate_spans: frozenset[int] = frozenset(),
    format_profile_record: ProfileRecordFormatter | None = None,
) -> MegaKernelDiagnostics:
    """Prepare only normal execution storage and defer all diagnostic graph work.

    Args:
        graph: Completed scheduling graph; may be None if graph_adapter builds
            the graph of a native broadcast pipeline on first capture.
        runtime_config: Filled graph-sized Host configuration.
        kernel_name: Stable name shared by both tools.
        parameter_count: Number of launch binding entries. Device task positions
            must match input_list exactly; zero-task Host boundary nodes may
            describe results produced outside the MegaKernel.
        device: Device receiving the ordinary runtime configuration.
        rank: Distributed rank recorded by diagnostics.
        owner_label: Business display label, such as Expert, Head or Block.
        owner_resolver: Optional task-owner callback, never called on the normal path.
        owner_context: Business context passed unchanged to the owner callback.
        execution_mode: Event-driven queues or a broadcast ``aiv_pipeline``.
        vector_worker_stride: Two for paired MoE workers, one for all AIV workers.
        graph_adapter: Optional lazy business-owned binding of graph ports to the
            real native ABI. It receives a private Host config; ordinary storage
            and the caller's graph must remain unchanged.
        profile_extra_stages: Names for native intervals outside the graph stage IDs.
        profile_extra_aic_records_per_task: Upper bound on additional records per AIC task.
        profile_extra_aiv_records_per_worker: Upper bound on additional records per AIV worker.
        profile_record_floors: Minimum AIC and AIV counts by capture granularity.
            The "wave" entry also declares support for sparse capture.
        profile_stage_names: Optional names for component-owned native trace descriptors.
        profile_separate_spans: Nested record descriptors drawn separately from their enclosing tasks.
        format_profile_record: Optional interpretation of component-owned duration records.

    Returns:
        Adapter used by any MegaKernel; dynamic view resolvers remain dump-owned.
    """
    if graph is None and graph_adapter is None:
        raise ValueError("a compute graph or graph_adapter is required")
    if graph_adapter is not None and not callable(graph_adapter):
        raise TypeError("graph_adapter must be callable or None")
    resolved_device = torch.device(device)
    device_id = resolved_device.index
    if device_id is None:
        device_id = 0 if resolved_device.type == "cpu" else torch.get_device_module(resolved_device).current_device()
        resolved_device = torch.device(resolved_device.type, device_id)

    def tensor_factory(data: bytes) -> torch.Tensor:
        """Copy one runtime image onto the execution device.

        Args:
            data: Serialized runtime configuration bytes.
        """
        return torch.frombuffer(bytearray(data), dtype=torch.uint8).clone().to(device=resolved_device)

    if execution_mode not in ("event_driven", "aiv_pipeline"):
        raise ValueError(f"invalid execution mode: {execution_mode!r}")
    if vector_worker_stride not in (1, 2):
        raise ValueError("vector_worker_stride must be 1 or 2")
    runtime = PreparedDiagnosticRuntime(
        graph, runtime_config, DiagnosticSpec(
            kernel_name, owner_label, owner_resolver, owner_context,
            execution_mode, vector_worker_stride, graph_adapter,
            profile_extra_stages, profile_extra_aic_records_per_task, profile_extra_aiv_records_per_worker,
            profile_record_floors,
            profile_stage_names, profile_separate_spans, format_profile_record,
        ),
        parameter_count=parameter_count, tensor_factory=tensor_factory, rank=rank, device_id=device_id,
    )
    return MegaKernelDiagnostics(runtime)
