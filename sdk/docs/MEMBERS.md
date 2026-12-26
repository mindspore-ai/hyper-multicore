# SDK 对象成员与原生操作

[目录职责](RSI.md)给出实现归属，[公开清单](API.md)决定哪个阶段可以获取对象。本页只细化得到对象后可以做什么。
例如在组件里用 `from hyper_multicore.runtime import PlanWriter`，在独立的离线程序里用 `from hmc_sdk.core.writer import PlanWriter`。
同名记录共用语义，不能跨包导入实现，也不依赖两者的 Python 类型身份。

## Python 对象

表内名字是可使用的操作、数据字段或枚举成员。类型按构造参数创建，返回记录只通过所属接口取得。
未列出的继承实现、内部句柄、缓存、`__dict__` 和 ctypes 私有布局都不属于契约。
例如 `writer.finalize().spans[0]` 只提供 `TaskSpan` 的公开成员。`graph.get_op(name).split_spec` 只提供 `SplitSpec` 的公开成员。
`api.json` 的 `member_types` 把这些对象关联起来，索引、切片、迭代或解包都不扩大元素的权限。
框架的公开基类协议仍按框架约定使用。具体调用时序见[常用对象](API.md#常用对象的操作与时序)。

### 开发、构建和返回记录

用 `load_component` 读组件，用 `link_program` 解析目标入口，用 `resolve` 计算依赖和框架变体。`ComponentSpec` 下的端口、源、任务和 `BuildPlan.targets` 等是返回记录，不从定义模块直接导入。`ArtifactLayout` 仅通过 `NativeBuildContext.layout` 或受托的制品校验回调取得，用来解析相对路径。

| 类型 | 允许的名字 |
| --- | --- |
| `ComponentSpec` | `build_inputs`、`exports`、`file_hashes`、`key`、`name`、`namespace`、`programs`、`requires`、`runtime_files`、`sdk_api`、`sources`、`targets`、`version` |
| `Export` | `public_name`、`module`、`symbol`、`scope` |
| `Sources` | `host`、`device`、`python`、`torch`、`include_dirs`、`patches`、`headers` |
| `ProgramSpec` | `device_entry`、`device_sources`、`diagnostics`、`entry`、`executor`、`host_entry`、`host_sources`、`layout`、`ports`、`primitives`、`protocol`、`requires`、`targets`、`tasks` |
| `Port` | `name`、`access`、`dtype`、`shape`、`layout`、`alignment_bytes`、`optional`、`alias_group` |
| `PrimitiveSpec` | `name`、`version`、`device_impl`、`scratch_bytes`、`alignment_bytes` |
| `TaskDef` | `local_id`、`name`、`version`、`ports`、`core`、`lower`、`device_impl`、`completion`、`primitives` |
| `ProgramHandle` | `program_id`、`layout`、`task_table_digest`、`capability_digest`、`check_compatible` |
| `Provider` | `name`、`requires`、`sha256`、`targets`、`version` |
| `FrameworkVariant` | `name`、`pta_release`、`torch_cxx11_abi`、`torch_release` |
| `BuildPlan` | `components`、`features`、`fingerprint`、`host_entries`、`host_sources`、`targets`、`to_json`、`toolchain`、`variants` |
| `TargetPlan` | `target`、`programs`、`device_sources`、`providers`、`excluded` |
| `DispatchTable` | `symbol`、`labels`、`compile`、`device_header` |
| `ProgramPlan` | `handle`、`plan` |
| `ArtifactLayout` | `host`、`device`、`adapter` |

### 图、调度与队列

`SplitSpec.task_num_fn` 持有组件的切分规则，`OperatorNode.fill_config` 持有业务填充。`emit` 返回 `TaskSpan`，`finalize` 完成后不可继续写。`TaskBinding` 按程序解析，不在组件之间复用编号。

| 类型 | 允许的名字 |
| --- | --- |
| `CoreSpec` | `num_cube_cores`、`num_vector_cores` |
| `ComputeGraph` | `add_edge`、`add_op`、`get_op`、`propagate_splits`、`task_validator`、`topological_sort` |
| `OperatorNode` | `diagnostic_host_ports`、`diagnostic_parameter_position`、`diagnostic_stage_name`、`fill_config`、`inputs`、`kernel_spec`、`name`、`op_type`、`outputs`、`param_positions`、`predecessors`、`split_spec`、`split_value`、`successors`、`task_dump_tensor_view_resolver`、`task_num`、`tensor_effects`、`tiling_position` |
| `TensorSpec` | `dtype_size`、`is_dynamic`、`name`、`param_position`、`shape`、`split_dim`、`split_num`、`tensor_type`、`transpose` |
| `TensorEffect` | `completion`、`operand`、`reads`、`remote_reads`、`remote_writes`、`writes` |
| `SplitSpec` | `split_inputs`、`split_output_dims`、`task_num_fn` |
| `TilePartition` | `count`、`extent`、`tile` |
| `PlanWriter` | `count`、`emit`、`finalize`、`reorder`、`spans` |
| `Plan` | `queues`、`spans`、`thresholds`、`workers` |
| `TaskSpan` | `core`、`ids`、`opcode`、`poll_interval_us`、`signals`、`split_value`、`waits` |
| `TaskBinding` | `completion`、`name`、`opcode`、`worker` |
| `DenseLayout` | `check_capacities`、`event_bytes`、`fixed_bytes`、`minimum_events`、`size`、`task_bytes` |
| `Placement` | `candidate_depths`、`cube_indices`、`fifo_begins`、`records`、`splits`、`vector_indices` |
| `QueueView` | `begin`、`end`、`poll_interval_us`、`ready_depth`、`stride`、`wait_mode` |
| `WorkerTasks` | `candidates`、`fifo`、`tasks` |
| `WorkerQueueC` | `begin`、`end`、`poll_interval_us`、`ready_depth`、`stride`、`wait_mode` |

### 描述符与运行时镜像

`RuntimeConfigC` 的定长头、按容量分配的数组与安装队列后才有的表分属不同阶段。用 `allocate_runtime_config` 或 `build_runtime_config` 获取可写镜像。`task_validator` 与可选 `schedule_info` 是 Host 附属信息，SDK 不解释业务字典。`runtime_extension` 存放版本和不透明字节串。`TaskDescC.from_buffer_copy` 是标准 ctypes 按值复制。

| 类型 | 允许的名字 |
| --- | --- |
| `TaskAiCoreType` | `TASK_AICORE_INVALID`、`TASK_AICORE_CUBE`、`TASK_AICORE_VECTOR`、`TASK_AICORE_MIX`、`name`、`value` |
| `EventType` | `EVENT_EMPTY`、`EVENT_LAUNCH_TASKS`、`EVENT_LAUNCH_MASSIVE_TASKS`、`EVENT_LAUNCH_DEPENDENT_TASKS`、`EVENT_END_OF_TASK_GRAPH`、`EVENT_TERMINATION`、`EVENT_INVALID`、`name`、`value` |
| `TaskDescC` | `from_buffer_copy`、`dependency_poll_interval_us`、`dependent_event`、`extra_value_0`、`extra_value_1`、`inputs`、`num_inputs`、`num_outputs`、`outputs`、`profile_desc_id`、`profile_owner_id`、`task_aicore_type`、`task_index`、`task_split_num`、`task_split_value`、`task_type`、`tiling_data_offset`、`tiling_data_position`、`trigger_event` |
| `TensorDescC` | `base_ptr_offset`、`data_type`、`dim`、`dynamic_dim`、`dynamic_shape`、`input_position`、`num_dims`、`stride`、`tensor_type`、`transpose_flag` |
| `EventDescC` | `first_event`、`reserved`、`second_event` |
| `DynamicDataC` | `dynamic_group_size`、`dynamic_input_position`、`dynamic_max_seq_len`、`dynamic_type` |
| `RuntimeConfigC` | `aic_profile_record_capacity`、`aiv_profile_record_capacity`、`completion_event`、`diagnostic_mode`、`event_capacity`、`extension_offset`、`extension_version`、`num_workers`、`protocol_version`、`queue_layout`、`ready_event`、`task_capacity`、`task_num`、`worker_queue_offset`、`all_event_num_triggers`、`all_tasks`、`all_events`、`task_index_num`、`cube_task_indices`、`vector_task_indices`、`mix_task_indices`、`dynamic_data`、`grouped_matmul_group_list`、`atomic_add_values`、`worker_queues`、`worker_queue_splits`、`worker_candidate_depths`、`worker_fifo_begins`、`task_validator`、`runtime_extension`、`schedule_info` |
| `SwiGluTilingDataC` | `activateLeft`、`activateScaleIsEmpty`、`baseColLen`、`baseRowLen`、`biasIsEmpty`、`colLen`、`is32BAligned`、`isDoubleBuffer`、`modRowLen`、`perRowLen`、`quantScaleIsEmpty`、`rowLen`、`swiColLen`、`usedCoreNum` |
| `FillConfig` | `fill` |

### 模块、通信和资源

`module` 提供资源回调，`shmem` 提供租约和通信。`CommunicationRuntime`、`TransferDescriptor` 为离线协议。记录结果并检查完成后释放，异常时保留未确认完成的资源。集合错误作为异常捕获，不访问内部状态。

| 类型 | 允许的名字 |
| --- | --- |
| `MulticoreModule` | `abort_execution_resources`、`bound_resources`、`close`、`create_execution_resources`、`execution_resources`、`reject_execution_binding`、`resource_root`、`resource_signature`、`resource_specification`、`resources_shared`、`runtime_owner`、`set_resource_compatibility_key`、`share_execution_resources` |
| `RuntimeOwner` | `detach_runtime` |
| `AllocationReplacement` | `current`、`target` |
| `AllocationSpec` | `alignment_bytes`、`dtype`、`shape` |
| `RestartResult` | `stages_ms`、`tensors` |
| `TransportCapabilities` | `engine`、`udma_qps` |
| `RuntimeLease` | `acquire`、`attached`、`check_binding`、`device`、`members`、`release`、`root_group` |
| `CommunicationRuntime` | `acquire`、`release`、`root_members` |
| `ComponentResources` | `backend`、`build_info`、`capabilities`、`files`、`libraries`、`metadata` |
| `PeerStreamBatch` | `for_peer`、`record_completion`、`synchronize` |
| `PeerWorkers` | `local_workers`、`worker` |
| `ShmemTaskPartition` | `FIXED_ROWS`、`RUNTIME_ROWS`、`name`、`value` |
| `ShmemTransferEngine` | `MTE`、`UDMA`、`name`、`value` |
| `ShmemTransferOptions` | `SINGLE`、`DUAL_QP`、`PAIR_LEADER`、`PAIR_FOLLOWER`、`name`、`value` |
| `TransferDescriptor` | `extra_value_1` |
| `CollectiveConvergenceError` | 仅按异常类型捕获 |

### 组件标注与应用采集

组件通过标准执行接口提交，按约定提供视图。最后四种类型供应用配置、推进和导出。采集器的内部提交回调由运行时管理。

| 类型 | 允许的名字 |
| --- | --- |
| `DiagnosticSession` | 仅判空，无可访问成员 |
| `DiagnosticAction` | `NONE`、`WARMUP`、`RECORD`、`RECORD_AND_SAVE`、`name`、`value` |
| `MegaKernelDiagnostics` | `execute_plan`、`launch`、`metadata`、`requires_diagnostic_launch`、`runtime_config_tensor` |
| `TaskDumpTensorView` | `note`、`shape`、`source_offset_bytes` |
| `TaskDumpTensorViewContext` | `core_id`、`default_view`、`diagnostic_runtime_config`、`index`、`io`、`make_view`、`operator`、`owner_context`、`owner_id`、`parameter_cache`、`parameter_cpu`、`parameters`、`rank`、`stage`、`task_desc`、`task_id`、`tensor_desc`、`tensor_spec` |
| `ProfilerSession` | `step`、`export_chrome_trace`、`capture_mode`、`step_num`、`current_action` |
| `DumpConfig` | `core_ids`、`core_types`、`device_memory_budget_mb`、`directions`、`io`、`kernel_names`、`level`、`max_bytes_per_tensor`、`output_dir`、`owner_ids`、`ranks`、`roles`、`stage_task_indices`、`stages`、`task_ids`、`tensor_names` |
| `DumpLevel` | `KERNEL`、`TASK`、`name`、`value` |
| `DumperSession` | `step`、`last_manifest_paths`、`step_num`、`current_action`、`config` |

### 按程序扩展的编号

`TaskType`、`OpType`、`DynamicType` 以公共值和当前组件的显式声明为准。允许 `name` 和 `value`，不得枚举合选包取得其他组件的扩展。
部署时用 `program_tasks`、`task_binding` 解析本程序。扩展编号与稳定名称分开验证。头中的 `TASK_AICORE_MIX` 仅是 ABI 可表示值，不能据此推断任意多核任务已可调度。

- `TaskType` 公共值为 `TASK_TERMINATE`、`TASK_BEGIN_TASK_GRAPH`、`TASK_ADD_CUSTOM`、`TASK_SWI_GLU`、`TASK_MATMUL`、`TASK_GROUPED_MATMUL`、`TASK_SHMEM_PUT_MEM_SIGNAL`、`TASK_SWI_GLU_GRAD`、`TASK_RMS_NORM`、`TASK_RMS_NORM_GRAD`、`TASK_SHMEM_GET_MEM`、`TASK_SITU_GLU`、`TASK_SITU_GLU_GRAD`。
- `DynamicType` 公共值为 `DYNAMIC_EMPTY`。
- `OpType` 公共值为 `ALLTOALL`、`BARRIER`、`AIV_PIPELINE`、`GMM`、`BMM`、`REDUCE`、`QUANTIZE`、`SWIGLU_QUANT`、`SWIGLU_GRAD_QUANT`、`SWIGLU`、`SWIGLU_GRAD`、`SITU_GLU`、`SITU_GLU_GRAD`、`RMS_NORM`。

## 原生接口

每行相对 `<hmc_sdk/>`。按提供定义的头直接包含，不能依赖编译顺序或通过短名访问转发头。
公开记录的字段与单位由相应头声明，保留区不可写，枚举只使用当前目标可用的取值。列出的名字不改变模板、架构或编译条件。
`HmcSdk` 提供本地计算，`MulticoreRuntime` 提供执行。通信使用 `hyper_multicore::shmem` 下的 `cann`、`cann::device`、`data_plane` 或 `data_plane::mte_rma`。
编译设置、桥接和可选宏见[原生接口清单](API.md#4-原生接口)。

| 直接包含的头 | 公开类型、操作和常量 |
| --- | --- |
| `comm/cann/buffer_limits.h` | `CALLER_UB_LIMIT_BYTES` |
| `comm/cann/device.h` | `has_peer_mapping`、`my_pe`、`supports_udma`、`udma_qp_count`、`get_udma`、`put_udma`、`remote_ptr`、`fence`、`put`、`get`、`signal`、`signal_set`、`signal_add`、`signal_wait`、`barrier`、`mte_put_nbi`、`mte_quiet`、`query_mte_resources` |
| `comm/cann/signal.h` | `SignalOp`、`CompareOp` |
| `comm/data_plane/dual_qp_put.h` | `put_striped` |
| `comm/data_plane/dual_qp_rma.h` | `UdmaByteRequest`、`transfer_dual_qp_complete`、`put_peer_pair_complete`、`get_peer_pair_complete` |
| `comm/data_plane/dual_qp_split.h` | `dual_qp_first_bytes` |
| `comm/data_plane/generation.h` | `generation_words`、`current_generation`、`advance_generation` |
| `comm/data_plane/mte_rma.h` | `put_nbi`、`quiet` |
| `comm/data_plane/rma.h` | `TransferEngine`、`my_pe`、`udma_qp_count`、`get_udma`、`put_udma`、`remote_ptr`、`put_pipelined`、`put`、`get`、`put_signal`、`get_pipelined`、`get_complete`、`put_complete` |
| `comm/data_plane/sync.h` | `CompareOp`、`SignalOp`、`fence`、`signal`、`signal_set`、`signal_add`、`signal_wait`、`barrier`、`kSignalSlotBytes` |
| `comm/data_plane/transfer_chunking.h` | `ChunkPolicy`、`ChunkPlan`、`TransferChunk`、`WorkPartition`、`make_chunk_plan`、`get_chunk`、`partition_work`、`divide_aligned_capacity` |
| `comm/data_plane/udma_gather.h` | `UdmaSpan`、`put_indexed_rows_complete`、`gather_udma_complete` |
| `local_tiles.h` | `Tile`、`RunLocalTiles` |
| `runtime/aiv_pipeline_worker.h` | `AivPipelineWorkerBase`、`BindQueue`、`Process` |
| `runtime/cycle_trace_recorder.h` | `PROFILE_TASK_INVALID_ID`、`CYCLE_TRACE_RESERVED_WORDS`、`CYCLE_TRACE_READY_QUEUE_WAIT`、`CycleTraceCoreHeader`、`CycleTraceRecord`、`CycleTraceRecorder`、`Init`、`Now`、`Stamp`、`Record`、`RecordSparse`、`Flush` |
| `runtime/graph_runtime_reader.h` | `GraphRuntimeReader`、`Validate` |
| `runtime/mm_tile.h` | `MatmulTile16` |
| `runtime/native_runtime_reader.h` | `NativeStorageReader`、`Validate` |
| `runtime/program_worker.h` | `VECTOR_WORKER_STRIDE`、`VectorWorkerPolicy`、`LocalInvocationProtocol`、`ProgramWorkerBase` |
| `runtime/runtime_config.hpp` | `MAX_TENSOR_DIMS`、`MAX_INPUTS_PER_TASK`、`MAX_OUTPUTS_PER_TASK`、`MIN_EVENT_CAPACITY`、`MIN_CUBE_WORKER_CAPACITY`、`MIN_GROUP_LIST_CAPACITY`、`ATOMIC_ADD_VALUE_LEN`、`RUNTIME_PROTOCOL_VERSION`、`GROUP_LIST_CACHE_LINE_BYTES`、`UB_32B_ALIGN`、`DATA_CACHE_LINE_SIZE`、`EVENT_LANE_COUNT`、`EVENT_SCRATCH_BYTES`、`UINT32_T_SIZE`、`INT32_T_SIZE`、`INT64_T_SIZE`、`EVENT_INVALID_ID`、`EVENT_PAIR_FLAG`、`PROFILE_DESC_INVALID_ID`、`RUNTIME_ADDRESS_SPACE_BYTES`、`RUNTIME_CAPACITY_ALIGNMENT`、`TASK_AICORE_INDEX_TYPE_COUNT`、`TaskId`、`isTaskIdValid`、`DeviceDiagnosticMode`、`TaskAiCoreType`、`EventType`、`TensorDesc`、`EventDesc`、`DynamicData`、`TaskDesc`、`ReadyHandshakeMeta`、`RuntimeHeader`、`WorkerQueue`、`EXPLICIT_WORKER_QUEUES`、`SPLIT_WORKER_QUEUES`、`PRIORITY_WORKER_QUEUES`、`FIFO_CANDIDATE_WORKER_QUEUES`、`getQueueLayout`、`usesExplicitWorkerQueues`、`getWorkerQueue`、`getWorkerQueueField`、`getTaskNum`、`getNumWorkers`、`getCubeWorkerCapacity`、`getRuntimeTaskCapacity`、`getRuntimeEventCapacity`、`getReadyHandshakeMeta`、`getAllEventNumTriggersOffset`、`getAllTasksOffset`、`getAllEventsOffset`、`getTaskDesc`、`getTaskProfileDescId`、`getTaskProfileOwnerId`、`getTaskType`、`getTaskTilingDataOffset`、`getEventPair`、`getTaskIndexNumOffset`、`getTaskIndexNumByTaskType`、`getCubeTaskIndexsOffset`、`getVectorTaskIndexsOffset`、`getMixTaskIndexsOffset`、`getVectorTaskIndexsEnd`、`getDynamicDataOffset`、`getDynamicData`、`getGroupedMatmulGroupListOffset`、`getDynamicGroupSize`、`getGroupedMatmulGroupListStride`、`getGroupedMatmulGroupListBytes`、`getGroupedMatmulGroupListOffsetById`、`getAtomicAddValuesOffset`、`isTaskProfileMode`、`getDiagnosticMode`、`isCycleProfileEnabled`、`getAicProfileRecordCapacity`、`getAivProfileRecordCapacity`、`getExtraValueFromTiling`、`isWorkerQueuePartitionValid`、`FixedQueueExtensionOffset`、`WorkerTableEnd`、`areWorkerQueuesValid`、`isRuntimeTailValid`、`isRuntimeCapacityValid`、`isReadyHandshakeStorageValid`、`areTaskIndexCountsValid`、`isRuntimeHeaderValid`、`isRuntimeStorageValid` |
| `runtime/runtime_storage_bounds.h` | `RUNTIME_HEADER_BYTES`、`RUNTIME_BUFFER_ALIGNMENT`、`DIAGNOSTIC_BUFFER_ALIGNMENT`、`RuntimeStorageBounds`、`RuntimeLaunchTiling`、`RuntimeStorageBoundsOffset` |
| `runtime/runtime_storage_bounds_host.h` | `AppendRuntimeStorageBounds` |
| `runtime/task_ids.h` | `DynamicType`、`SITU_RUNTIME_PROTOCOL_VERSION`、`TaskType` |
| `runtime/task_tensor_dump.h` | `TASK_DUMP_MAGIC`、`TASK_DUMP_VERSION`、`TASK_DUMP_MAX_RECORDS`、`TASK_DUMP_PHASE_BEFORE`、`TASK_DUMP_PHASE_AFTER`、`TASK_DUMP_STATUS_PENDING`、`TASK_DUMP_STATUS_CAPTURED`、`TaskDumpHeader`、`TaskDumpRecord`、`CaptureTaskTensors` |
| `runtime/worker_ready_queue.h` | `RunWorkerQueue` |
| `torch/cached_op_api.h` | `HYPER_EXEC_NPU_CMD_EXT` |

### Worker 扩展点

- `ProgramWorkerBase` 用 `Init` 一次绑定，再用 `Process` 执行。`Inputs`、`EventCapacity`、`TriggerEvent` 是调用协议可使用的输入表、事件槽容量和发布操作。定义 `Publish` 与 `WorkerPublishes` 时遵循完成责任，禁止多记或漏记。`PROFILE_DESC_WAIT_DEPENDENCY`、`PROFILE_DESC_TRIGGER_EVENT` 和 `PROFILE_DESC_TASK_TYPE_BASE` 用于事件标记。
- 仅派生 worker 从 `WorkerId`、`RuntimeImage`、`CubeCount`、`VectorCount`、`GroupListScratch` 取得编号、原始镜像、核数和 scratch。返回的是本轮借用视图，不能保存到下次调用、改写公共计划或重绑基类状态。
- `BindQueueView` 只切换队列数据。`IsActiveVectorWorker`、`ReadyLeader`、`GetTaskIndex`、`LoadTaskDescriptor`、`IsQueuedTaskReady`、`ExecuteTask` 提供角色、读取与执行。`LoadReadyHandshakeMeta`、`WaitForDeviceReady`、`FinishDeviceReads`、`IsEventReady`、`WaitForDependency` 负责握手、等待和完成。
- 派生程序提供 `ExecuteComputeKernel` 或匹配的 `ExecuteTaskKernel`，按需实现 `PrepareTasks`、`ProcessEpilogue`。声明 `TILING_IDX`、`EVENT_IDX`、`DIAGNOSTIC_IDX` 和对应 reader 所需容量位置。自定义队列给 `RunWorkerQueue` 提供 `TaskAt`、`IsReady`、`Execute`、`Wait`。
- `AivPipelineWorkerBase` 在 `BindQueue` 成功后才调用 `Process`。派生类实现 `ExecuteComputeKernel`、`PopulateDiagnosticInputList` 并提供 `DIAGNOSTIC_PARAMETER_COUNT`。内部阶段循环、缓存和队列存储不开放。

### 通信调用条件

`shmem` 是使用通信头的前提。`put`、`get` 的长度是字节，模板化传输按签名区分元素数和每块字节数。
`put_nbi` 由相同所有者配对 `quiet`。`fence` 约束顺序，不代替完成等待。双 QP、索引传输和 UDMA 路径还要满足架构、映射、通道数量及互斥要求。
`SignalOp` 可取 `Set` 或 `Add`。`CompareOp` 提供 `Equal`、`NotEqual`、`Greater`、`GreaterEqual`、`Less`、`LessEqual`。
不能因为某个后端头被间接包含，就使用它的状态查询实现、缓存或未登记的批量提交函数。
