# 算子可用的 SDK 接口清单 · v1

先按[目录职责](RSI.md)选择阶段和能力，取得对象后查[成员与原生操作](MEMBERS.md)。**算子只能通过本清单列出的 SDK 入口使用公共能力。** 一个符号能被导入、在源码中可见或随其他组件装入同一包，都不代表当前组件获准使用它。此约束只管跨 SDK 边界的依赖。组件自己的实现、清单中声明的自有扩展、框架和第三方依赖仍按各自的契约管理。

清单以 Python 模块和导出名、构建回调和上下文、原生目标和头文件为单位。公开类型包括其文档化的操作、数据字段及枚举值。`api.json` 中的 `members` 约束对象可用成员，`returns` 记录可识别的工厂返回类型。`return_only` 标明只可通过返回值得到的记录或仅可判空的对象。`member_types` 记录嵌套对象的取得方式，键尾的 `()` 表示调用方法，值尾的 `[]` 表示读取集合元素。禁止访问下划线私有成员、实现子模块、内部单例和未声明的传递依赖。头文件只承诺自身提供的公开声明，不授予对其内部辅助实现和间接包含文件的依赖权。无须逐项登记组件的业务 Task、模板或本地原语。

| 使用位置 | 入口 | 最小检查 |
| --- | --- | --- |
| 产品构建与发布 | `sdk/product.py` | 仅供组合产品的脚本调用，不能从组件导入 |
| 开发机的外部工具 | `hmc-sdk`、`hmc_sdk` | SDK 独立安装，生成、规划和构建不依赖主仓 |
| 组件构建回调 | `hmc_sdk.build.context` | 指定 `build_api = "1"`，仅访问上下文及已声明输入 |
| 部署包中的 Python | `hyper_multicore` | 按当前组件自己的声明选择，在卸载开发 SDK 的环境验证 |
| Host 与 Device | `HmcSdk::core`、`HmcSdk::device`、公开头 | 核对目标和通信依赖，单选及与其他组件合选均可构建 |

## 按开发步骤查接口

1. **建立工程。** 在开发机用[离线工具](#3-离线开发工具)创建并规划组件。组件清单声明目标、程序、任务、依赖和导出，组件拥有自己的算法和参数。
2. **构建。** [构建回调](#2-构建回调)通过上下文取得当前目标、工作目录及制品布局。[原生接口](#4-原生接口)提供 Host 和 Device 目标、公开头及可选原语。组件不自行拼接 SDK 源码路径。
3. **准备执行。** 使用注册任务表时，在[部署期 Python](#1-部署期-python)中按程序取得任务绑定。按业务规则选择模板，构造图或直接写计划。组件声明需要的能力，和另一个组件合选不扩大授权范围。
4. **运行与释放。** [标准执行与采集](#6-标准执行与采集)衔接计划、执行和诊断。使用通信前声明依赖，完成或恢复在途操作后再释放共享资源。可用操作见[对象成员](MEMBERS.md#python-对象)。
5. **交付。** 仓外工程用开发工具完成构建。组合发行包另有[产品集成入口](#7-产品集成入口)。在干净环境安装结果并验证导入及执行，运行包无需开发工具。

### 如何读返回对象

公开的工厂函数和返回对象分别确认。返回值由工厂取得，无需导入实现模块。集合返回值还要逐层核对元素类型。常见用法如下。

| 获取方式 | 运行时结果 | 使用边界 |
| --- | --- | --- |
| `program_tasks(host_entry, target=...)` | 返回 `TaskBinding` 元组，未注册任务表的旧式程序可为空 | 从本程序的元素读取 `name`、`opcode`、`worker`、`completion`，不同程序间不共享任务号。查询单项用 `task_binding(...)`，仅返回 `(worker, opcode)` |
| `install_worker_queues(...)`、`install_strided_worker_queues(...)` | 已安装队列的 `RuntimeConfigC` | 前者创建新配置，后者在原配置上安装。两种调用都应接收返回值 |
| `worker_tasks(cfg, worker)` | 该 worker 的 `WorkerTasks` | 读取 `tasks`、`candidates` 和 `fifo`，勿依赖实现类型的辅助方法 |
| `runtime_transport(engine)` | 只读 `TransportCapabilities`。可读 `engine`、`udma_qps` 或按此顺序解包 | 先声明 `shmem`。查询本身不初始化通信，重建后重新查询。见下文 |
| `active_session()` | `DiagnosticSession` 或 `None` | 仅使用 `is None` 或 `is not None`。采集使用标准执行入口 |

`requested_transport()` 将显式 `mte_udma` 配置转换为 `"udma"`，`mte` 转换为 `"mte"`，未设置时返回 `None`。
`runtime_transport()` 无活动配置时返回 `(None, 0)`。显式传 `"udma"` 且尚未初始化时返回 `("udma", 0)`，
不能据此认定已具备可用队列。活动配置仅支持 MTE 时请求 UDMA 会报错。显式传 `"mte"` 返回 `("mte", 0)`。

`api.json` 的 `returns` 将工厂关联到返回类型。`TaskBinding[]` 表示元素类型，索引、切片、遍历或解包后仍按 `TaskBinding` 的成员授权检查。`program_tasks` 和 `task_binding` 均只接受当前组件声明的程序。
`return_only` 的 `record` 允许读取[登记成员](MEMBERS.md)，`presence` 仅允许绑定到名字后判空或直接判空，不允许转交会话。这些结果类型不提供直接导入入口。

## 1. 部署期 Python

从表中所列模块直接导入。基础入口随原生包提供。`module`、`typed_tiling`、`parameter_precision` 在原生配方的 `capabilities` 中按需选择。`shmem` 来自组件或程序的通信依赖，还需核对实际目标支持。下表按可用条件拆分，同一模块可以出现多行。

组件之间传递需要的公开符号或业务对象。不要将整个 SDK 模块作为业务回调的参数、缺省值或对象成员，
也不要通过容器或实例方法转交模块。构建时检查本地别名、重导出和函数返回的模块，拒绝无法确认接收方的模块传递。
公开 SDK 接口按其签名接收的模块参数应通过直接导入的接口传入。

安装态的 `hyper_multicore.runtime.__all__` 由所选组件在实际目标上声明的能力合并生成。
只声明 `module` 可使用模块与资源持有者。调用 `device_ub_bytes` 的组件还要声明 `shmem` 依赖，
即使合选包中的其他组件已提供该能力。

| 使用条件 | 导入模块 | 功能 | 公开名 |
| --- | --- | --- | --- |
| 基础 | `hyper_multicore` | 模块入口 | `diagnostics`、`runtime`、`scheduler`、`torch` |
| 基础 | `hyper_multicore.runtime` | 设备、变体和装载 | `CoreSpec`、`DEFAULT_CORE_SPEC`、`get_device_core_spec`、`load_native`、`load_torch_npu`、`query_npu_arch`、`validate_native_compatibility`、`check_native_environment` |
| 基础 | `hyper_multicore.runtime` | 程序、任务与编排 | `PlanWriter`、`TaskBinding`、`TilePartition`、`program_tasks`、`task_binding` |
| 基础 | `hyper_multicore.runtime` | 标准计划、执行和诊断会话 | `prepare_execution_plan`、`execute_plan`、`active_session` |
| 基础 | `hyper_multicore.scheduler` | 依赖图与切分 | `ComputeGraph`、`DynamicType`、`OpType`、`OperatorNode`、`SplitSpec`、`TensorEffect`、`TensorSpec` |
| 基础 | `hyper_multicore.scheduler` | 运行时与任务描述 | `RuntimeConfigC`、`SwiGluTilingDataC`、`TaskAiCoreType`、`TaskDescC`、`TaskType`、`TensorDescC` |
| 基础 | `hyper_multicore.scheduler` | 创建、复制与校验 | `align_event_capacity`、`allocate_runtime_config`、`build_runtime_config`、`copy_runtime_config`、`event_pair`、`serialize_runtime_config`、`validate_runtime_queues`、`validate_task_bounds`、`extend_runtime`、`copy_runtime_extension` |
| 基础 | `hyper_multicore.scheduler` | 队列编排与序列化 | `install_strided_worker_queues`、`install_worker_queues`、`place_vector_candidates`、`serialize_worker_queues`、`worker_tasks` |
| 基础 | `hyper_multicore.scheduler` | 容量、协议与布局常量 | `ACTIVATION_TASKS`、`ATOMIC_ADD_VALUE_LEN`、`EVENT_INVALID_ID`、`EVENT_PAIR_FLAG`、`EXPLICIT_QUEUE_LAYOUT`、`EXPLICIT_QUEUE_LAYOUTS`、`FAST_DEPENDENCY_POLL_INTERVAL_US`、`INVALID_PROFILE_OWNER_ID`、`MAX_READY_LOOKAHEAD`、`MAX_TENSOR_DIMS`、`MIN_EVENT_CAPACITY`、`READY_CACHE_LINE_BYTES`、`RUNTIME_HEADER_BYTES`、`SITU_RUNTIME_PROTOCOL_VERSION`、`SITU_TASKS`、`SPLIT_QUEUE_LAYOUT`、`WAIT_HEAD` |
| 基础 | `hyper_multicore.diagnostics` | 诊断、采集与校验 | `DiagnosticAction`、`MegaKernelDiagnostics`、`TaskDumpTensorView`、`TaskDumpTensorViewContext`、`bind_graph_tensor_ports`、`is_tensor_dump_active`、`operator_stage_name`、`prepare_mega_kernel_diagnostics`、`schedule`、`validate_mega_kernel_diagnostic_contract` |
| 基础 | `hyper_multicore.torch` | 组件原生绑定 | `ops` |
| module | `hyper_multicore.runtime` | 设备与运行资源 | `MulticoreModule`、`RuntimeOwner` |
| parameter_precision | `hyper_multicore.runtime` | 设备与运行资源 | `preserve_fp32_parameters` |
| typed_tiling | `hyper_multicore` | 模块入口 | `tasks` |
| typed_tiling | `hyper_multicore.tasks` | 填充与类型化 tiling | `FillConfig`、`fill_task_block`、`quant_batch_matmul_tiling`、`tiling_cache_context`、`typed_tiling` |
| typed_tiling | `hyper_multicore.tasks.typed_tiling` | 查询本次形状的描述符和报告结果 | `tile`、`announce_result` |
| shmem | `hyper_multicore` | 模块入口 | `shmem` |
| shmem | `hyper_multicore.runtime` | 设备与运行资源 | `device_ub_bytes` |
| shmem | `hyper_multicore.shmem` | 通信根、内存与同步 | `acquire`、`all_gather`、`barrier`、`debug_state`、`empty`、`free`、`get`、`host_barrier`、`put`、`release`、`root_members`、`runtime`、`signal`、`wait_signal` |
| shmem | `hyper_multicore.shmem.runtime` | 根、分配与重启 | `AllocationReplacement`、`AllocationSpec`、`RestartResult`、`RuntimeLease`、`collective`、`is_healthy`、`restart` |
| shmem | `hyper_multicore.shmem.runtime` | 变体、资源与传输选择 | `ComponentResources`、`SHMEM_DEPENDENCIES`、`component_resources`、`requested_transport`、`runtime_transport`、`select_shmem_backend` |
| shmem | `hyper_multicore.shmem.runtime` | 对端、流、队列与传输 | `PeerStreamBatch`、`PeerWorkers`、`ShmemTaskPartition`、`ShmemTransferEngine`、`ShmemTransferOptions`、`put_sdma`、`rank_order`、`set_transfer_engine`、`validate_channel_owners` |
| shmem | `hyper_multicore.shmem.runtime.collective` | 通过 `from hyper_multicore.shmem.runtime import collective` 取得 | `exchange`、`collective_call`、`failure_report`、`format_collective_failures`、`CollectiveConvergenceError` |

`check_native_environment()` 校验进程的 vendor 与动态库搜索路径，不初始化 Torch，不返回目录。
`validate_native_compatibility()` 校验实际框架适配，结果中的 `build_info` 提供构建元数据，只读使用。
`extend_runtime(base, version, payload, *, alignment, upload)` 向未扩展的一维字节张量追加非空记录。
组件给出正 uint32 版本、记录字节与上传函数（CPU 字节张量和目标设备），按协议使用 8 或 64 字节对齐。
`copy_runtime_extension(runtime, ordinary, extended)` 复用原记录，要求诊断和普通计划长度相同。两者都返回新张量。

**动态扩展**　`hyper_multicore.torch.ops` 仅允许本组件在 `symbols` 中声明的公开绑定，名称必须是无前导下划线的 Python 标识符。程序的任务号和名称按入口、目标与任务表版本解析。组件自有 Python 文件必须属于自身部署清单，同名的公共命名空间不会赋予跨组件访问权。

`torch.ops.hyper_multicore` 属于 PyTorch 的原生分发入口。组件只可引用自己在 `sources.torch` 内通过
`TORCH_LIBRARY` 或 `TORCH_LIBRARY_FRAGMENT` 为该命名空间直接注册的字面量 schema。
`schemas` 用于安装后的抽查，不能授予访问权限。可选能力用字面量 `getattr` 或 `hasattr` 延迟探测。
不能动态拼接名称、从其他组件借用注册项或传递整个分发命名空间。

### 常用对象的操作与时序

| 对象 | 操作 | 约束 |
| --- | --- | --- |
| `ComputeGraph` | `add_op`、`add_edge`、`get_op`、`topological_sort`、`propagate_splits` | 组件确定依赖、切分和模板选择，SDK 表达图 |
| `PlanWriter` | `emit`、`spans`、`count`、`reorder`、`finalize` | 只在声明的 worker 和容量内写任务，完成前检查本地队列 |
| `MulticoreModule` | `share_execution_resources`、`resource_specification`、`resources_shared`、`set_resource_compatibility_key`、`execution_resources`、`bound_resources`、`reject_execution_binding`、`close` | 先约定共享关系，再绑定，最后按组关闭 |
| 模块实现的回调 | `resource_root`、`resource_signature`、`create_execution_resources`、`abort_execution_resources`、`runtime_owner` | 工作区提供 `lifecycle_signature`、`can_close`、`close`，`RuntimeOwner` 提供 `detach_runtime` |
| `RuntimeLease` | `root_group`、`members`、`device`、`attached`、`check_binding`、`acquire`、`release` | 固定成员顺序和设备。仅初次创建根时应用队列偏好，显式环境配置优先，省略堆大小不取消偏好 |
| `PeerWorkers`、`PeerStreamBatch` | `local_workers`、`worker`，以及 `for_peer`、`record_completion`、`synchronize` | 组件解析本地协议并列出每个实际使用的对端和物理队列，再交给 `validate_channel_owners` 检查 |
| `PeerStreamBatch` 失败恢复 | `synchronize()` | 记录事件失败时自动等待原流。若等待失败或提交中断，保留整批并在释放、跨流复用前重试等待。成功路径只等待返回的事件 |

例如组件只用图和队列时可直接导入 `from hyper_multicore.scheduler import ComputeGraph`。需要通信时，先声明 `shmem` 再用 `from hyper_multicore.shmem.runtime import RuntimeLease`。不能从实现文件或其他组件取得同一对象。资源回调的参数与失败处理见 [Torch 模块的执行资源](../README.md#torch-模块的执行资源)。

`TaskType`、`DynamicType` 和 `OpType` 包括 SDK 公共值和本组件注册的扩展。组件只能查询自己声明的程序。
`task_binding(host_entry, name)` 的程序名须为清单中的字面量。动态任务名由该程序的任务表在运行时校验。
`ComputeGraph.task_validator` 是可选的单任务检查回调。构建运行配置时传入同一个回调，序列化时对容量范围内的每个任务描述符调用，
包括预留槽位。回调抛出异常时停止序列化。`RuntimeConfigC` 的任务、事件、队列和切分字段供计划构造时读写。图调度器可用 `validate_runtime_queues` 检查具体的队列配置。固定流水和自定义重排由组件保证最终配置合法。
需要附加启动记录时使用 `extend_runtime`，按 8 或 64 字节对齐并传入上传回调。诊断副本用 `copy_runtime_extension` 保留记录，不在组件内计算公共头偏移。

## 2. 构建回调

组件插件只可从 `hmc_sdk.build.context` 导入以下两种类型。回调由 SDK 调用，不能从插件导入 SDK 构建实现或使用下一节的离线工具作为隐式依赖。

| 接口 | 成员 |
| --- | --- |
| `NativeBuildContext` | `api_version`、`socs`、`workspace`、`targets`、`host_output`、`run_python`、`check_library`、`layout`、`export_headers`、`variant`、`cxx_standard` |
| `CommunicationTarget` | `backend`、`npu_arch`、`includes`、`library_dir`、`libraries`、`device_output`、`adapter_output` |

按需实现 `common_artifacts(ctx)`、`shared_host(ctx)`、`torch_definitions(ctx)`、`adapter(ctx)`、`capabilities(backend, socs)`。输出仅写往上下文分配的本组件位置。可选字段需先检查是否可用。资源通过已声明的键和 `export_headers` 取得，具体用法见 [SDK 使用说明](../README.md)。

组件的 Torch CMake 扩展用 `HP_COMPONENT_DIR`、`HP_TORCH_TARGET`、`HP_MULTICORE_NPU_ARCHS` 和构建回调声明的变量。
调用 `hp_enable_ascendc_extension()` 后可使用 `HP_CANN_ROOT` 和 `HP_BISHENG`，由 SDK 负责运行库链接。
用 `hp_add_torch_objects(...)` 登记额外目标文件，其余设置仅对组件目标使用 `PRIVATE`。禁止修改目录属性、共享缓存或其他组件的目标。

## 3. 离线开发工具

`hmc-sdk init` 创建项目，`native` 编译一个或多个原生组件。独立 C ABI 交付使用 `plan`、`build`、`package`、`verify`。以下入口供开发机上的工具和离线规划使用，部署包不要求安装它们。

| 模块 | 公开名 |
| --- | --- |
| `hmc_sdk` | `BuildPlan`、`ComponentSpec`、`FrameworkVariant`、`ProgramSpec`、`Provider`、`SDK_API_VERSION`、`link_program`、`load_component`、`resolve` |
| `hmc_sdk.build` | `include_dir` |
| `hmc_sdk.build.native` | `initialize` |
| `hmc_sdk.build.dispatch` | `DispatchTable`、`ProgramPlan`、`bind_dispatch` |
| `hmc_sdk.build.delivery` | `package`、`verify` |
| `hmc_sdk.core.abi` | `ATOMIC_ADD_VALUE_LEN`、`DEFAULT_DEPENDENCY_POLL_INTERVAL_US`、`DynamicDataC`、`EVENT_INVALID_ID`、`EVENT_PAIR_FLAG`、`EventDescC`、`EventType`、`GROUP_LIST_CACHE_LINE_BYTES`、`INVALID_PROFILE_DESC_ID`、`INVALID_PROFILE_OWNER_ID`、`MAX_INPUTS_PER_TASK`、`MAX_OUTPUTS_PER_TASK`、`MAX_TENSOR_DIMS`、`MIN_CUBE_WORKER_CAPACITY`、`MIN_EVENT_CAPACITY`、`MIN_GROUP_LIST_CAPACITY`、`READY_CACHE_LINE_BYTES`、`RUNTIME_PROTOCOL_VERSION`、`RuntimeConfigC`、`TaskAiCoreType`、`TaskDescC`、`TensorDescC`、`align_event_capacity`、`event_pair` |
| `hmc_sdk.core.graph` | `ComputeGraph`、`OperatorNode`、`SplitSpec`、`TensorEffect`、`TensorSpec`、`TilePartition` |
| `hmc_sdk.core.layout` | `DenseLayout` |
| `hmc_sdk.core.queues` | `EXPLICIT_QUEUE_LAYOUT`、`EXPLICIT_QUEUE_LAYOUTS`、`FIFO_CANDIDATE_QUEUE_LAYOUT`、`MAX_READY_LOOKAHEAD`、`PRIORITY_QUEUE_LAYOUT`、`Placement`、`QueueView`、`RESCAN_WINDOW`、`SPLIT_QUEUE_LAYOUT`、`WAIT_HEAD`、`WorkerTasks`、`encode_queues`、`place_queues`、`place_vector_candidates`、`read_queue`、`strided_views` |
| `hmc_sdk.core.resources` | `CoreSpec` |
| `hmc_sdk.core.runtime` | `RUNTIME_FIXED_BYTES`、`RUNTIME_HEADER_BYTES`、`TASK_DESC_SIZE`、`allocate_runtime_config`、`copy_runtime_config`、`runtime_config_serialized_size`、`runtime_config_task_capacity`、`runtime_cube_worker_capacity`、`serialize_runtime_config`、`validate_runtime_queues`、`validate_task_bounds`、`worker_group_capacity` |
| `hmc_sdk.core.worker_queues` | `EXPLICIT_QUEUE_LAYOUT`、`EXPLICIT_QUEUE_LAYOUTS`、`FIFO_CANDIDATE_QUEUE_LAYOUT`、`MAX_READY_LOOKAHEAD`、`PRIORITY_QUEUE_LAYOUT`、`RESCAN_WINDOW`、`SPLIT_QUEUE_LAYOUT`、`WAIT_HEAD`、`WorkerQueueC`、`install_strided_worker_queues`、`install_worker_queues`、`place_vector_candidates`、`serialize_worker_queues`、`worker_queue_bounds`、`worker_tasks` |
| `hmc_sdk.core.writer` | `Plan`、`PlanWriter`、`TaskSpan`、`compile_plan` |
| `hmc_sdk.providers.comm.lease` | `CommunicationRuntime`、`RuntimeLease` |
| `hmc_sdk.providers.comm.options` | `ShmemTaskPartition`、`ShmemTransferEngine`、`ShmemTransferOptions`、`TransferDescriptor`、`set_transfer_engine` |
| `hmc_sdk.providers.comm.peers` | `PeerWorkers`、`rank_order`、`validate_channel_owners` |
| `hmc_sdk.providers.comm.streams` | `PeerStreamBatch` |

`DispatchTable` 提供 `symbol`、`labels`、`compile` 和 `device_header`。离线 `PlanWriter` 与部署期接受同一类任务，`compile_plan` 接收组件选择的 Builder。设备型号、形状和精度如何影响策略由组件决定。SDK 不注册面向某个算子的全局评分器。

## 4. 原生接口

使用 `find_package(HmcSdk CONFIG REQUIRED)` 或 `hmc_sdk.build.include_dir()`。以下为允许直接引用的完整头名。通用目标提供布局和边界，设备目标提供执行与通信头。设备目标不自动链接通信库。使用通信头的程序必须选择 `shmem`，并在相应后端验证。组件自己的生成头、已声明的第三方资源和工具链头文件有各自的所有权。

| 能力 | 公开头 |
| --- | --- |
| 通信后端 · Host 预检和 Device 共用的 CALLER_UB_LIMIT_BYTES | `<hmc_sdk/comm/cann/buffer_limits.h>` |
| 通信后端 | `<hmc_sdk/comm/cann/device.h>` |
| 通信后端 | `<hmc_sdk/comm/cann/signal.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/dual_qp_put.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/dual_qp_rma.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/dual_qp_split.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/generation.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/mte_rma.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/rma.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/sync.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/transfer_chunking.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/udma_gather.h>` |
| 本地分块与计算 | `<hmc_sdk/local_tiles.h>` |
| 设备 worker 与队列 | `<hmc_sdk/runtime/aiv_pipeline_worker.h>` |
| 诊断 | `<hmc_sdk/runtime/cycle_trace_recorder.h>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/graph_runtime_reader.h>` |
| 本地分块与计算 | `<hmc_sdk/runtime/mm_tile.h>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/native_runtime_reader.h>` |
| 设备 worker 与队列 | `<hmc_sdk/runtime/program_worker.h>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/runtime_config.hpp>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/runtime_storage_bounds.h>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/runtime_storage_bounds_host.h>` |
| 诊断 | `<hmc_sdk/runtime/task_tensor_dump.h>` |
| 设备 worker 与队列 | `<hmc_sdk/runtime/worker_ready_queue.h>` |
| 任务编号、动态类型和协议版本 | `<hmc_sdk/runtime/task_ids.h>` |
| Torch 桥接 | `<hmc_sdk/torch/cached_op_api.h>` |

`task_ids.h` 提供基础编号与本组件声明的扩展，通用描述符仍允许客户端自行定义编号。
Torch 桥接仅用于 Torch 翻译单元，提供 `HYPER_EXEC_NPU_CMD_EXT`，依赖匹配的 op-plugin 头。
设备端通过 `NativeStorageReader` 校验容量，组件自行解释 tiling 槽和分组数。
`get_pipelined` 接收元素数、来源 rank 和每块字节数，使用前声明 `shmem`。

设备程序从 `task_ids.h` 读取公共编号和本组件的注册值。程序 worker 通过 `BindQueueView` 绑定队列，按公开回调读写当前任务。
计算扩展起点和握手地址使用布局辅助函数。派生 worker 通过 `WorkerId()`、`Inputs()`、
`RuntimeImage()`、`EventCapacity()`、`CubeCount()` 和 `VectorCount()` 读取本轮状态。通过 `GroupListScratch` 获取暂存区，
通过 `FinishDeviceReads` 结束设备读取，禁止重写公共指针和队列状态。
派生程序可以用 `IsActiveVectorWorker` 判定角色，使用 `GetTaskIndex`、`LoadTaskDescriptor`、`IsQueuedTaskReady` 和
`ExecuteTask` 处理任务。启动握手使用 `LoadReadyHandshakeMeta`、`WaitForDeviceReady` 和 `ReadyLeader`，
依赖事件使用 `IsEventReady`、`TriggerEvent`、`WaitForDependency`。通信后端负责拓扑、队列数和用户缓冲区限制的查询。
Torch 桥接头只对组件的 Torch 适配源开放，入口为 `HYPER_EXEC_NPU_CMD_EXT`，缓存解析器不属于组件接口。

### MX 原语的编译能力

由使用方在包含对应原语头之前按需定义，用后取消定义。默认均关闭，SDK 不识别组件自己的阶段标识。

| 定义 | 含义 |
| --- | --- |
| `HMC_SDK_MX_EXTERNAL_TILING` | 调用方提供 tiling，跳过上游独立内核的 tiling 定义 |
| `HMC_SDK_MX_ROW_INPUT` | 允许绑定已有行量化输入并生成列方向数据 |
| `HMC_SDK_MX_SWIGLU_TILE_FENCE` | 为激活量化原语提供分块边界的流水同步 |
| `HMC_SDK_MX_SWIGLU_GRAD_TILE_FENCE` | 为激活梯度量化原语独立提供分块边界的流水同步 |

## 5. 修改清单与验收

1. 组件独有的行为放在本地。提出新的公共入口时，先在[开发契约](CONTRACT.md)中确认所有权，说明输入单位、完成与错误条件、目标限制、默认行为及兼容策略。
2. 同一变更更新导出、能力选择、此清单、正反例和交付输入。降级或移除入口需按版本策略处理。禁止为通过校验直接公开内部对象。
3. 执行 `python -m pytest -q sdk/tests`。清单测试核对部署入口的能力组合、离线导入名、构建上下文字段和公开头集合。再验证组件单选、合选及仓外安装，不得从另一个组件借用能力。
4. 清单是评审与兼容依据。构建器的静态检查仅覆盖可解析的访问，无法证明任意动态导入、反射或 C++ 传递包含均符合约束。这些写法同样受清单约束。

## 6. 标准执行与采集

`runtime.prepare_execution_plan` 与 `diagnostics.prepare_mega_kernel_diagnostics` 指向同一实现。
`runtime.execute_plan(plan, submit, parameters, *, direction, event_counters=None, ordinary=None, tags=None, annotation_factory=None, profile_only=False)`
管理一次执行。参数顺序、惰性回调、普通 ABI 占位和采集验证见[开发指南](development.md)。

组件按[结构化接口清单](api.json)的版本、目标、阶段和所选能力使用接口。清单中的 `base` 默认可用，
其他分组按组件声明及目标决定。修改接口时在同一变更中更新清单、实现、文档与正反例。

### 应用侧诊断入口

应用可以从 `hyper_multicore.diagnostics` 使用 `profiler` 和 `dumper`。组件经标准执行流程接入采集，不借用这些工具的实现模块。

- `hyper_multicore.diagnostics.profiler` 提供 `ProfilerSession`、`profile`、`merge_chrome_traces`。
- `hyper_multicore.diagnostics.dumper` 提供 `DumpConfig`、`DumpLevel`、`DumperSession`、`dump`、`TaskDumpTensorView` 和 `TaskDumpTensorViewContext`。

## 7. 产品集成入口

此入口随源码 SDK 提供，供产品维护者使用。算子组件及其构建回调不能调用，部署包也不需要安装。
构建与依赖检查分别通过 `python sdk/product.py build` 和 `python sdk/product.py dependencies` 调用，
后者的 `--verify-only` 只读校验缓存。仓内日常编译使用根目录 `build.sh`。

| 模块 | 使用者 | 公开名 |
| --- | --- | --- |
| `sdk.product` | 开发树装配、源码及补丁检查 | `prepare_python`、`check_sources` |
| `sdk.product` | 发布后端、部署清单和文件校验 | `distribution`、`validate_runtime` |
| `sdk.product` | 可信发布作业读取候选源码和检查 wheel | `release_inputs`、`inspect_release` |

产品通过自己的发布清单声明组件、额外构建输入和预检。候选源码只作为数据读取，发布检查从可信检出加载集成入口。
组件、命令和版本由调用方显式传入，集成入口不提供直接操作编译器内部对象的途径。

### 产品集成输入

主仓启动脚本设置三个仅构建期使用的路径。它们由可信工作区提供，组件不应读写。

- `HP_BUILD_PRODUCT_FILE` 指向产品清单。`components` 是默认选择，`[api]` 指定导出范围。
  `[build]` 的 `source_dirs` 和 `source_files` 是需记录摘要的额外输入，`preflight` 是产品预检脚本，
  `description` 和 `requirements` 指定说明与依赖文件。这些路径都相对源码根目录。
  `[distribution]` 指定仓库、简介和完整 wheel 的修复策略。未提供产品清单时，SDK 不扫描相邻的算子目录，不触发正式发布。
- `HP_BUILD_RELEASE_FILE` 指定版本及 Python 范围。未提供时，独立组件使用 SDK 的默认版本和本地标识。
- `HP_BUILD_FRAMEWORK_LOCK` 指定多框架矩阵。正式发布还会与 SDK 自带快照交叉核对。

`validate_runtime(root, catalog)` 接受装配好的 Python 包根目录和受信产品清单。它检查文件集合、重定向和制品身份，
返回相对路径到文件及预期 SHA-256 的映射。归档器必须在打包时逐文件比对摘要，全部通过后才发布归档。
