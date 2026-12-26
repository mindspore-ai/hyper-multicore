# SDK 目录职责与 RSI 开发指南

从一个可观察的需求出发。先在下表找到**谁决定行为**，再查[模块与公开名](API.md)、[对象成员和原生操作](MEMBERS.md)及[开发契约](CONTRACT.md)。
表内路径相对 `sdk/`。它们给维护者定位实现。组件可以带走 SDK，在自己的目录工作，不需要知道这些路径。

- **开发**使用 `hmc-sdk`、`hmc_sdk` 和安装后的 CMake 目标。**回调**仅使用传入的上下文。**产品**负责组合和发行。
- **组件**通过部署包 `hyper_multicore` 中本组件获准的符号、自己的绑定和已安装的公开头访问能力。**应用**使用模型导出与采集工具。
- **内部**目录没有直接的组件 API。第三列给出去向或替代入口。**示例**和**验证**只用于学习、复制或验收，禁止作为生产依赖。
- 符号的使用条件取角色、目标、版本、当前组件与程序声明的交集。父目录可用不代表子目录可用。未列出的名字、间接包含、下划线实现、相邻文件和别的组件的注册表都不授予权限。

## 先判断新需求应该放在哪里

| 需求 | 组件决定 | SDK 可复用的部分 | 扩展边界 |
| --- | --- | --- | --- |
| 根据形状切换调度 | 输入分布、成本估算、模板及失败策略，选择实际任务与等待事件 | `ComputeGraph`、`PlanWriter`、队列放置与校验 | 若缺少可表达的队列语义，在 `core` 定义通用不变量，Host 编码与 Device 读取成对演进。禁止把形状阈值或模型策略放入 SDK |
| 新数学或搬运 | 组件声明 Task、端口、副作用、完成责任，先在组件实现局部原语 | Task 是调度和完成单位，一个 Task 可依次调用多个计算或通信原语，原语也可以被不同 Task 复用 | 仅把与业务无关的参数、分块、完成语义提升到对应 provider 或公开头。使用局部原语无需修改 SDK |
| 新的通信优化 | 选择何时搬哪个张量，谁等待结果，是否支持目标 | 租约、分配身份、Peer、通道、传输和可见性 | 数据面实现放在 `comm`，主机资源归 `providers/comm` 或通信运行时。明确字节与元素、peer 范围、post 与完成责任，不能读后端私有全局状态 |
| 自定义采集 | 业务阶段、端口和视图解释，必要时描述特殊 ABI | `prepare_execution_plan`、`execute_plan` 统一窗口和完成，应用从 `diagnostics` 采集 | 通过 `diagnostic_stage_name` 等已声明字段提供信息。关闭采集不得增加设备工作。组件不能依赖 profiler 内部 writer |
| 新的构建输入 | 在组件声明本地文件、所需 provider、适用目标与部署导出 | 选择、投影、锁源、组装、校验 | 组件新增私有源码只改自身清单。添加编译器通用能力时先扩展回调版本或 provider 规则。禁止在构建脚本按组件名打补丁 |

**例如新增一个按剩余行数分片的 Task**。算子在自己的填充配置记录分片规则，生成依赖和必要的任务参数，调用已登记的传输原语。
若缺少与行含义无关的通用分块机制，抽出“总字节数、每块上限、尾块约束 → 一组不重叠的字节区间”。
由 `comm/data_plane` 负责零长度、尾块、溢出和完整覆盖。上层继续决定空任务是否仍应发布完成事件。无需给 SDK 增加模型枚举或识别张量名称。

## 目录索引

### 开发、组合与能力选择

| 目录 | 维护者在此解决的问题 | 调用方与接口范围 |
| --- | --- | --- |
| `.` | 独立项目元数据、资产选择、开发安装与产品入口 | 开发用 `pip install ./sdk` 和 `find_package(HmcSdk CONFIG REQUIRED)`。产品用 [产品集成入口](API.md#7-产品集成入口)。`plan.py`、`_assets.py`、内层脚本不直接调用 |
| `src` | 隔离开发包发现范围，避免当前工作目录注入 | 内部。用安装的 `hmc_sdk` |
| `src/hmc_sdk` | 离线契约的统一导出，不初始化框架或设备 | 开发。`hmc_sdk` 根导出见[接口清单](API.md)，版本以 `SDK_API_VERSION` 为准 |
| `src/hmc_sdk/contract` | 解析组件、端口、任务、程序及版本约束 | 开发从根使用 `load_component`、`ComponentSpec`、`ProgramSpec`、`link_program`。返回记录可读字段见成员表，禁止导入解析实现 |
| `src/hmc_sdk/build` | 解析目标与依赖、生成分发表、创建项目、检查打包 | 开发从根使用 `resolve`、`BuildPlan`、`Provider`、`FrameworkVariant` 和清单的 `hmc_sdk.build` 各入口。回调仅允许 `build.context` |
| `src/hmc_sdk/cli` | 参数解析、错误呈现、将参数传入构建层 | 开发用 `hmc-sdk init`、`native` 或 `plan`、`build`、`package`、`verify`。两条交付流程见[使用说明](../README.md) |
| `src/hmc_sdk/core` | 纯图与布局、ABI、计划写入、队列、事件、容量 | 开发用 `hmc_sdk.core.abi/graph/layout/queues/resources/runtime/worker_queues/writer` 对应模块。部署从 `runtime`、`scheduler` 取已选接口 |
| `src/hmc_sdk/packaging` | 按清单投影文件、校验重名、生成导出 | 内部。使用 `hmc-sdk native` 或 `hmc_sdk.build.delivery` |
| `src/hmc_sdk/providers` | 分隔计算与通信实现，按依赖选择 | 内部。通过 `requires` 和原生配方 `capabilities` 声明，不隐式启用其他提供方 |
| `src/hmc_sdk/providers/comm` | 与业务无关的租约、通道归属、对端选择、流及引擎编码 | 开发用 `hmc_sdk.providers.comm.lease/options/peers/streams` 对应模块。部署用 `hyper_multicore.shmem.runtime` |
| `src/hmc_sdk/providers/compute` | 离线和运行时复用的计算 tiling 实现与作用域 | 内部。部署按 `typed_tiling` 使用 `hyper_multicore.tasks`，不跨阶段导入 |

### 运行时与原生接口

| 目录 | 维护者在此解决的问题 | 调用方与接口范围 |
| --- | --- | --- |
| `runtime` | 可随选编包一起部署的执行机制 | 内部。组件消费装配结果，不拼接运行目录 |
| `runtime/python` | 装载、环境检查、设备信息、程序本地编号、执行会话和版本匹配 | 组件用 `hyper_multicore.runtime`。根导出由装配产生，不读内部 manifest 或全局表 |
| `runtime/python/modules` | 模块资源的延迟绑定、共享、释放和参数精度保护 | 组件从 `runtime` 选 `module` 或 `parameter_precision`。只通过资源方法与公开回调协作 |
| `runtime/python/scheduler` | 把组件的图与任务写入可检查、序列化的计划，安装本组件编号 | 组件用 `hyper_multicore.scheduler` 及 `runtime.PlanWriter`。私有 `_core` 属于装配细节 |
| `runtime/python/tasks` | 提供填充协议、块写入、类型化 tiling 与缓存作用域 | 组件声明 `typed_tiling`，使用 `hyper_multicore.tasks`、`typed_tiling`。数值策略与业务填充归组件 |
| `runtime/python/torch` | 选中绑定的注册、延迟装载和适配器检查 | 组件用 `runtime.load_native` 和 `hyper_multicore.torch.ops` 下自己声明的符号，不能导入注册模块 |
| `runtime/python/shmem` | 运行时根、健康状况、分配与重启、集合操作和错误收敛 | 组件声明 `shmem`，使用 `hyper_multicore.shmem` 与 `shmem.runtime`。通过 `from hyper_multicore.shmem.runtime import collective` 取得协作对象 |
| `runtime/python/diagnostics` | 执行会话、提交包装、端口绑定、采集契约校验 | 组件用 `runtime` 标准执行对和 `hyper_multicore.diagnostics`，无需在业务流程手动驱动采集工具 |
| `runtime/python/diagnostics/common` | 窗口、调用上下文、图解析与公共元数据 | 内部。组件只传业务标注和公开视图 |
| `runtime/python/diagnostics/profiler` | 性能窗口、事件解释与 Chrome trace 导出 | 应用用 `hyper_multicore.diagnostics.profiler`，组件不读取采集器状态表 |
| `runtime/python/diagnostics/dumper` | 采样选择、视图范围、预算及转储 | 应用用 `hyper_multicore.diagnostics.dumper`。组件提供视图解析回调 |
| `runtime/host` | 原生运行时的框架侧实现 | 内部。用对应框架的公开桥接 |
| `runtime/host/torch` | 共享 Torch 装载与调用适配 | 内部。组件在自己的 Torch 翻译单元包含 `hmc_sdk/torch/cached_op_api.h` |
| `runtime/device` | 运行包原生设备执行所需的兼容资源 | 内部。设备代码只包含安装头 |
| `runtime/device/runtime` | 构建投影使用的内部头和历史适配 | 内部。禁止用短路径 `runtime/...` 或依赖转发关系 |
| `include` | 安装的 C++ 头文件根 | 开发用 `HmcSdk::core`、`HmcSdk::device` 或 `hmc_sdk.build.include_dir()`。接口目标不自动链接通信库 |
| `include/hmc_sdk` | 本地无外部等待的独立 tile 循环及安装命名空间 | 组件用 `local_tiles.h` 的 `Tile` 与 `RunLocalTiles`，遵守 worker 完成约束 |
| `include/hmc_sdk/runtime` | 设备 ABI、容量读取、worker 扩展点、队列与诊断 | 组件按[原生操作表](MEMBERS.md#原生接口)逐个包含直接提供声明的头。仅派生类使用受保护的扩展方法 |
| `include/hmc_sdk/torch` | Torch 与 op-plugin 的原生调用桥 | 仅组件 `torch/csrc` 使用 `HYPER_EXEC_NPU_CMD_EXT`。解析器、线程缓存和初始化函数不对外 |
| `include/hmc_sdk/comm` | 公开的单边通信命名空间 | 组件先声明 `shmem` 并限定程序目标。下两行列出入口 |
| `include/hmc_sdk/comm/cann` | 后端能力查询、信号类型及 Host 与 Device 共用的界限 | 组件用已列出的 CANN 公共头。除查询和必要的后端操作外优先使用数据面 |
| `include/hmc_sdk/comm/data_plane` | 远端读写、分块、双队列、代次同步和完成 | 组件用[通信原生操作](MEMBERS.md#原生接口)。调用者保证通道所有权、元素单位和对端一致 |

### 原语与依赖

| 目录 | 维护者在此解决的问题 | 调用方与接口范围 |
| --- | --- | --- |
| `primitives` | 对接复用的数学与通信能力 | 内部。局部原语由组件自有设备代码和清单登记 |
| `primitives/compute` | 计算原语所需的通用适配与构建资源 | 内部。组件选计算 provider 与 `typed_tiling` |
| `primitives/compute/csrc` | 计算 tiling 的原生实现 | 内部。通过 `tasks` 的公开查询接口使用 |
| `primitives/communication` | 单边通信 provider 的实现与交付 | 内部。组件用 `shmem`、`shmem.runtime`、公开通信头 |
| `primitives/communication/_build` | 按目标准备通信库及其编译输入 | 内部。使用声明或构建上下文，不从组件调用脚本 |
| `primitives/communication/cmake` | 配置通信工具链与原生目标 | 内部。通过构建器启用 `shmem` |
| `primitives/communication/cmake/shmem_wrapper` | 将锁定后端包装为可用的构建依赖 | 内部。组件不自行寻找或链接私有目标 |
| `primitives/communication/ccsrc` | 通信 Host、Device、绑定的原生组合 | 内部。组件不引用 `ccsrc` 文件 |
| `primitives/communication/ccsrc/bindings` | 注册共享通信操作并转换框架参数 | 内部。用公开 `shmem` 操作 |
| `primitives/communication/ccsrc/cann` | 后端 Host API、日志与错误适配 | 内部。使用运行时的初始化和健康检查 |
| `primitives/communication/ccsrc/device` | 设备身份与后端标识 | 内部。通过公开能力查询目标 |
| `primitives/communication/ccsrc/runtime` | 根、分配、释放、配置与失败状态 | 内部。由租约和分配 API 管理，禁止读取单例 |
| `primitives/communication/ccsrc/ops` | provider 自带通信算子的公共构建 | 内部。使用对应 `shmem` 原语 |
| `primitives/communication/ccsrc/ops/include` | provider 自有 Host 与 Device 声明 | 内部。不能当作安装头 |
| `primitives/communication/ccsrc/ops/all_gather` | 集合通信的配套 Host 与 Device 实现 | 内部。组件用 `shmem.all_gather` |
| `primitives/communication/ccsrc/ops/all_gather/host` | 集合通信的参数准备与发射 | 内部。调用方遵守参与集合、顺序与缓冲区契约 |
| `primitives/communication/ccsrc/ops/all_gather/kernel` | 集合通信的设备分片与完成 | 内部。不得借用此 kernel 的私有任务或布局 |
| `primitives/communication/tests` | 单边通信原生回归 | 验证。覆盖根、分配、异常和同步 |
| `third_party` | 依赖来源、锁文件与最小适配 | 内部。选用清单已声明的 provider |
| `third_party/manifests` | provider 名、源码范围、版本、校验及所需文件 | 内部。[可选项](../third_party/manifests/providers.json)供编写 `requires` 时核对，运行期不读取锁文件 |
| `third_party/patches` | 锁定来源上按用途隔离的最小兼容改动 | 内部。组件私有补丁归项目自身 |
| `third_party/patches/compute` | 计算原语适配 | 内部。调用方只用[编译开关](API.md#mx-原语的编译能力)，包含后取消定义 |
| `third_party/patches/communication` | 通信后端适配 | 内部。保留对外传输和完成契约，按后端独立验证 |

### 编译、文档与验证

| 目录 | 维护者在此解决的问题 | 调用方与接口范围 |
| --- | --- | --- |
| `_build` | 制品选择、工作区、缓存、编译、合并、发布、边界检查 | 内部。产品经 `sdk.product` 使用。开发经 `hmc-sdk` 使用。禁止导入私有编译器 |
| `cmake` | 通用编译选项、框架兼容与安全设置 | 内部。使用安装的 CMake 目标 |
| `cmake/vendor` | 按目标投影选中的 Host 与 Kernel | 内部。用程序源声明，避免全目录搜索 |
| `cmake/vendor/op_host` | 生成 Host 注册、schema 与 tiling 编译目标 | 内部。多目标须验证公共 Host 一致性 |
| `cmake/vendor/op_kernel` | 生成各目标设备编译输入 | 内部。组件按程序指定 Device 文件与目标，不能跨目标借用依赖 |
| `tools` | 内层打包模板、环境检查、工具链版本与框架矩阵 | 内部。安装后用 `hyper_multicore_set_env.bash`，组件禁止拼接 vendor 路径 |
| `docs` | 契约、能力、接口和使用规则 | 验证。改接口先更新[结构化清单](api.json)及受影响文档与测试 |
| `tests` | 独立 SDK 的边界、规划、装配和交付回归 | 验证。`python -m pytest -q sdk/tests`，设备验收见[隔离验收](../README.md#隔离验收) |
| `tests/fixtures` | 测试输入集合 | 验证。不能作为模板依赖 |
| `tests/fixtures/scale` | 最小清单与解析夹具 | 验证。真实 C ABI 项目用 `examples/scale` |

### 可复制的示例工程

下表中的示例均是 SDK 的客户。新项目自行持有代码与符号，不能反向把示例注册进 SDK。组件清单的逻辑路径 `ops/` 对应工程的 `native/`，运行文件相对 `python/`。

| 目录 | 维护者在此解决的问题 | 调用方与接口范围 |
| --- | --- | --- |
| `templates` | 项目生成器的输入 | 示例。`hmc-sdk init` 创建独立副本 |
| `templates/vector_double` | 固定形状推理示例、声明、目标与导出 | 示例。`init` 后使用 `native` 构建，`--shmem` 增加通信依赖 |
| `templates/vector_double/native` | 组件拥有的原生源 | 示例。通过 `sources` 和 `programs` 选择 |
| `templates/vector_double/native/sdk_vector_double` | 一个程序的 Host 与 Kernel | 示例。同步修改注册名和程序入口 |
| `templates/vector_double/native/sdk_vector_double/op_host` | 定义 schema、shape 和 tiling | 示例。声明原生端口与边界 |
| `templates/vector_double/native/sdk_vector_double/op_host/op_api` | 发射接口与 workspace | 示例。与 Torch 参数保持一致 |
| `templates/vector_double/native/sdk_vector_double/op_kernel` | 执行本地数学 | 示例。按目标选择设备源码 |
| `templates/vector_double/python` | 运行包中本组件的 Python 源 | 示例。用声明导出入口 |
| `templates/vector_double/python/torch` | 调用已声明的 Torch 绑定 | 示例。通过 `runtime.load_native` 装载 |
| `templates/vector_double/torch` | 框架原生桥的归属 | 示例。通过 `sources.torch` 选择 |
| `templates/vector_double/torch/csrc` | 本地 schema、注册与后端调用 | 示例。使用公开 Torch 桥 |
| `examples` | 独立客户端参考 | 示例。从所需的最小项目开始 |
| `examples/scale` | 自有构建脚本和 C ABI 运行包 | 示例。使用 `plan → build → package → verify`，不会自动生成训练集成 |
| `examples/peer_linear` | 含通信、梯度和资源释放的训练参考 | 示例。声明 `shmem`，验证 Push、Pull 和关闭 |
| `examples/peer_linear/native` | 通信训练组件的原生输入 | 示例。只提交工程自有源码 |
| `examples/peer_linear/native/sdk_peer_linear` | 程序入口与目标合同 | 示例。Host、Device 名与清单一致 |
| `examples/peer_linear/native/sdk_peer_linear/op_host` | 参数检查、shape 和 tiling | 示例。检查张量、地址和容量 |
| `examples/peer_linear/native/sdk_peer_linear/op_host/op_api` | Host 启动与 workspace 合同 | 示例。调用者保证资源存续 |
| `examples/peer_linear/native/sdk_peer_linear/op_kernel` | 本地计算、通信及完成 | 示例。用公开原语，声明依赖和目标 |
| `examples/peer_linear/python` | 模型接口、反向与通信资源所有者 | 示例。自有业务语义通过声明进入交付 |
| `examples/peer_linear/python/torch` | Python 对原生操作的包装 | 示例。仅引用本组件注册项 |
| `examples/peer_linear/torch` | 框架桥的归属 | 示例。绑定与业务图分离 |
| `examples/peer_linear/torch/csrc` | Torch 注册、设备选择与参数桥接 | 示例。只用直接包含的公开头 |

## 变更验收

1. 用输入、输出、错误、单位、完成和资源归属写清所需能力，注明调用角色、目标与版本。现有能力足够时只改组件。
2. 如确实缺能力，先用不含模型名的最小客户端说明需求。把实现放在上表中负责该不变量的目录，确定唯一入口、默认行为、未选择时的拒绝条件及老客户端兼容策略。无需假定多个现成用户。
3. 更新模块、记录成员、构建上下文或原生操作的清单，补实现、声明、实际正例和缺能力、错误目标或私有访问等拒绝用例。新目录必须有独立归属行。不得为消除报错把整个实现模块公开。
4. 分别验证 SDK 单独复制、组件单选、与无关组件合选、移走未选组件、在无开发 SDK 的环境安装运行。设备、通信与诊断改动另验真实前反向、完成和释放。记录哪些是静态检查、哪些是实际执行。
5. 评审时核实动态分发、继承、跨函数对象和 C++ 间接包含。清单和编译器覆盖可解析调用，不能证明任意反射或第三方代码符合契约。

## 目录与编译参考

[CANN 算子编译](https://gitcode.com/cann/ops-transformer/blob/9edb14bbc0b21b85ed692b38d2e6d40f02e7f502/docs/zh/install/compile.md)按算子和设备选择构建输入，
[AI Core 算子开发](https://gitcode.com/cann/ops-transformer/blob/9edb14bbc0b21b85ed692b38d2e6d40f02e7f502/docs/zh/develop/aicore_develop_guide.md)在算子目录下区分 Host 与 Kernel。
这里沿用职责分工。SDK 的 `native --component` 接受工程路径，另行装配训练接口、注册与运行时，不能把 CANN 构建脚本参数直接替换进来。
