# HyperMulticore SDK

[目录职责与 RSI 开发指南](docs/RSI.md) · [架构与职责](docs/architecture.md) · [对象和原生操作](docs/MEMBERS.md) · [标准图、执行和基础 profiling](docs/development.md)

开发前先核对[SDK 与算子的开发契约](docs/CONTRACT.md)和[算子可用接口清单](docs/API.md)，明确能力归属和验收条件。
只拿到本目录即可安装开发包，创建独立算子工程并编译一个或多个组件。训练环境安装生成的运行包。
开发 SDK、主仓和算子工程都不需要复制到训练环境。Python 最低版本为 3.10，3.10 需要 tomli。

## 从空目录到调用算子

准备好 Python、匹配的 PyTorch 和 torch_npu、CANN 开发环境、CMake、Make、Git 及支持 C++20 的主机编译器。
建议构建与运行使用相同的 Python ABI 和框架版本。使用单边通信或第三方计算原语时，构建机还要能访问锁定的依赖仓库，
也可用 `--deps /path/to/build/native/deps` 复制已有的 Git 源缓存。SDK 不安装驱动或 CANN。

以下命令在主仓之外执行。用真实路径替换示例中的 SDK 和 CANN 目录。
`init` 创建一个固定 32 个 FP32 元素的推理示例，包含 Host、Device、Torch 注册和 Python 入口。
示例算子只计算两倍值。`init --shmem` 额外带上单边通信运行时，数学内核保持相同。

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
python -m pip install /path/to/sdk
hmc-sdk init ./my_op
hmc-sdk native --component ./my_op --soc-list ascend950 --jobs 24 --workdir ./output
```

`--workdir` 使用尚不存在的目录，放在 SDK 和组件目录之外。Atlas A3 系列使用 `--soc-list ascend910_93`。
多组件重复传入 `--component /path/to/other_op`。每个组件声明唯一名字、公共导出和内核入口。
同一环境中只安装一个使用 `hyper_multicore` 命名空间的运行包，需要共同使用的组件应一次编译。
`--all` 按 SDK 框架锁构建多个适配器。默认只为当前框架编译。构建前请确认所用组件和依赖可信。

将 `output/dist/` 下的 wheel 复制到有相应框架和 CANN 的运行环境，在源码目录之外执行。
示例需要一张已分配的 NPU。

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
python -m pip install /path/to/dist/hyper_multicore-*.whl
source "$(command -v hyper_multicore_set_env.bash)"
python - <<'PY'
import torch
import torch_npu
from hyper_multicore import vector_double

x = torch.arange(32, dtype=torch.float32, device="npu")
torch.testing.assert_close(vector_double(x).cpu(), x.cpu() * 2, rtol=0, atol=0)
PY
```

## 迁移到自己的训练算子

| 文件或目录 | 由算子作者维护的内容 |
| --- | --- |
| `component.toml` | 组件、目标架构、公开符号、依赖、程序入口、端口、Host 与 Device 源文件。单独列出的头文件用 `sources.headers`，运行时资源用顶层 `runtime_files`（相对 `python/`） |
| `component.toml` 的 `[native]` | `wrapper` 指向 `python/torch` 下的模块，`symbols` 提供绑定，`schemas` 用于装载检查。可用 `required_files` 声明运行时必需文件 |
| `native/<kernel>/op_host` | Schema、shape 推导、tiling、ACLNN API 和参数校验。清单中使用 `ops/<kernel>/op_host` |
| `native/<kernel>/op_kernel` | Device 入口、worker 与自定义原语。清单中使用 `ops/<kernel>/op_kernel` |
| `torch/csrc`、`python/torch` | 组件自己的 Torch Schema、实现和调用包装。SDK 提供装载器及公共 C++ 适配头 |
| `python/modules`、`python/tasks` | 训练接口、前反向保存、业务 DAG、模板选择、任务参数与事件。清单去掉 `python/` 前缀 |

1. 先改组件名、公开导出、Torch Schema 和 CANN 入口，保持清单与文件对应。每个原生程序声明一个 Device 翻译单元。
   额外原语可作为本地头文件随组件声明。规划器按选中目标解析程序，不能同时使用同名但内容不同的公共文件。
2. 需要队列时在组件内声明任务与原语，使用下文的 `bind_dispatch`、`PlanWriter` 和设备头。存量训练组件也可使用
   `scheduler` 与 `tasks` 的运行时适配。选择策略、动态路由、重计算、梯度和资源退出顺序由组件负责。
   `hmc_sdk` 仅供开发和构建，部署代码从 `hyper_multicore` 包内的相对路径使用已选能力。
3. 需要单边通信时在组件或程序的 `requires` 加入 `"shmem"`。构建器提供对应架构的 SHMEM、通信头及 Python 绑定。
   设备端可包含 `<hmc_sdk/comm/data_plane/rma.h>`。主机端从 `hyper_multicore` 导入 `shmem`，
   由模型在初始化进程组并选定设备后申请资源，按参与 rank 一致的顺序释放。
   使用 `protocol = "shmem"` 的程序必须由本程序或本组件声明 `shmem`，同包其他程序声明的依赖不能替代。
  该依赖不启用专家专用的路由工具或副本功能。
4. 修改源代码后在新的工作目录构建。检查 `build/native/logs/build-plan.json` 和生成 wheel 的 `build_info.json`。
   多架构应使用相同的 Host 契约。仅支持某个目标的 Device 入口在程序级声明 `targets`。
   组件级依赖覆盖全部目标，程序级依赖只进入该程序支持的目标。

已有组件目录也能直接作为 `--component` 输入，无需修改目录名。例如将完整的 `mega_moe/` 拷到训练项目，
只用 SDK 与这个组件便能构建其运行包。创建新算子无需复制该目录。若只需一个本地 C ABI 动态库及其 Python 包装，
可使用下文的 `plan/build/package/verify` 流程。该流程与 CANN/Torch 训练 wheel 的清单要求不同。

### 声明构建依赖与扩展

例如仅有一个程序需要共享分组矩阵乘原语与单边通信时，在这个 `[[programs]]` 表内填写以下字段。

```toml
targets = ["arch35"]
requires = ["gmm", "shmem"]
protocol = "shmem"
```

SDK 按目标解析公共原语的锁定版本和补丁。组件只声明资源名以及在自己工程里的目标位置。
例如，下面的 `[native]` 片段将分组矩阵乘头文件放在设备代码旁，要求该目标已声明 `gmm`。
在内核中按本地路径包含文件，例如 `#include "projection/grouped_matmul.h"`。
组件仍负责 tiling、参数、分片和反向逻辑。

```toml
[native]
# 保留模板原有的 wrapper、symbols 和 schemas
mounts = [
    { asset = "gmm.kernel", into = ["my_kernel/op_kernel/projection"] },
]
```

- `into` 相对于本次组装的原生代码根目录。一个资源可挂载到多个局部路径。
  加上 `targets = ["arch22"]` 可限定架构。资源必须由当前组件声明，不能借用同包其他组件的依赖。
- `runtime` 提供公开的设备头文件。其他可选资源包括 `rms_norm.forward`、`rms_norm.backward`、
  `swiglu.forward`、`swiglu.backward`。自有原语放在工程的 `native/`，通过
  `sources.headers` 或 `sources.include_dirs` 声明。需要多处复用可挂载 `local:子目录`。
- 组件特有的改动使用 `patch`、`sha256` 和可选的 `patch_targets`。补丁路径相对组件根目录，
  仅作用于每个目标的独立副本。公共原语的构建和使用无需这些文件。

新建项目把绑定放进 `component.toml` 的 `[native]` 表。也可将整张表移到同目录的 `product.toml`，
文件内不写表头。两者只能选一种，解析规则相同。`sources.python` 只列组件自有文件。
在 `[[exports]]` 中用 `scope = "public"`（默认）声明根入口，或用 `scope = "experimental"`
声明实验入口。不要重复声明同名导出。组件实现与类型桩按同一张表装配。
如果希望将 `python/module.py` 安装为 `modules/example/module.py`，可在绑定表设置
`python_root = "modules/example"`，并在 `sources.python` 列出逻辑安装路径。
声明整个 `modules/example` 包时须提供 `python/__init__.py`。包外另列的路径（如 `torch/wrapper.py`）
仍相对 `python/`，它们的顶层目录不会重复装入该包。未设置时所有文件按原相对路径部署。

逐个声明包装模块、公开导出的实现、校验脚本及其本地依赖，也可以声明包含它们的包目录。
例如 `python/torch/measure.py` 中的 `from .helper import scale` 要同时声明
`torch/measure.py` 和 `torch/helper.py`。只把文件放进工程目录不会让它进入运行包。
合选组件可共享 `torch/` 等公共目录，但同一 Python 模块以及带 `__init__.py` 的组件包只能由一个组件提供。
规划器只解析已选 Python 文件（包括显式列出的 Python 运行资源）及声明的构建脚本。
未选文件不能提供导入、包装函数或导出。
`runtime_files` 与 `sources.python` 始终从组件的 `python/` 取文件，包括以 `ops/` 或
`torch/csrc/` 开头的路径。部署文件和编译输入不能占用同一路径。运行资源不能夹带字节码、原生扩展或动态库。
将 Python 源文件显式列入清单，原生库通过构建回调交付。模块和同名包占用同一个导入名，例如
`torch/ops/__init__.py` 会遮蔽 SDK 的 `torch/ops.py`，因此不能用于组件。
用模块顶层的函数、类、显式导入或赋值声明导出、包装符号和 `check_adapter`。
每个包装模块至少声明一个 `symbols` 符号。公开名不得使用 Python 关键字或以双下划线开头。
仅有类型注解、嵌套定义或运行时生成的名字不能作为这些入口。安装后仍须逐一加载公开导出。

优先使用普通导入。静态可解析的 `import_module`、`__import__`、直接别名和字面量 `getattr`
也按当前组件的能力校验。例如 `import_module("hyper_multicore.runtime").MulticoreModule`
要求当前组件声明 `module`。把导入函数赋给变量、通过组件内其他模块重导出 SDK 模块时也遵循这一约定。
单独构建每个组件并加载所有入口，再核对组合构建的行为。静态检查不能证明任意 Python 代码的运行行为。
避免依赖反射、条件创建入口或运行时修改搜索路径。
公开导出名不得占用 SDK 顶层模块名，例如 `runtime`、`scheduler`、`shmem`，也不得与部署的顶层包重名。

SDK 根据能力声明提供对应的部署接口、编译输入和校验，未声明的可选能力不能通过私有导入补齐。

| 声明位置 | 选项 | 用途 |
| --- | --- | --- |
| 默认 | 无需额外声明 | `hyper_multicore.runtime`、`hyper_multicore.scheduler`、`hyper_multicore.diagnostics` 以及本组件的 Torch 绑定 |
| native.capabilities | `parameter_precision` | 通过 runtime 的 `preserve_fp32_parameters` 保持参数精度 |
| native.capabilities | `module` | 通过 runtime 的 `MulticoreModule` 和 `RuntimeOwner` 管理执行资源与通信租约 |
| native.python_dependencies | 例如 `["PyYAML>=6.0"]` | 组件额外的 Python 运行依赖。按所选组件去重并写入 wheel，与是否启用通信无关 |
| native.capabilities | `typed_tiling` | 通过 `hyper_multicore.tasks` 访问任务填充和类型化 tiling，在 arch35 构建配套 Host 库 |
| 组件或程序的 requires | `shmem` | 提供单边通信运行时和设备原语。对应程序使用 `protocol = "shmem"` |

如需自有构建步骤，可在同一张表里声明以下字段。

```toml
build_api = "1"
build_hook = "native_build.py"
build_inputs = ["build_extension.py"]
torch_extension = "ops/my_kernel/extension.cmake"
required_sources = ["my_kernel/op_kernel/private.h"]
```

- Host 和 Device 只使用本组件的原生源、挂载资源及已选公共头。CANN 统一生成注册信息时，Schema 文件以
  相对自身的路径引用私有头。Torch 编译可使用本组件的 `torch/`、`ops/` 和它声明的 ACLNN 接口头。
- 将 CMake 扩展放入本组件已声明的源目录。`HP_COMPONENT_DIR` 指向当前组件的编译输入。
  用 `target_sources(${HP_TORCH_TARGET} PRIVATE ...)` 增加 C++ 源，用
  `target_compile_definitions(${HP_TORCH_TARGET} PRIVATE ...)` 设置局部宏。
  需要额外编译 Ascend C 对象时调用 `hp_enable_ascendc_extension()`，使用返回的 `HP_BISHENG` 和
  `HP_CANN_ROOT`。SDK 负责为最终目标链接运行库。
  配置时会拒绝影响其他组件的目录级编译和链接设置，例如 `add_compile_definitions`。
  相对路径中的 `..` 只能指向组件自身文件或声明的挂载资源。
  预编译的外部对象可通过 `hp_add_torch_objects(...)` 加入最终链接。
- 构建脚本和 CMake 会在构建机上执行，只选可信组件。额外构建脚本进入指纹，部署 wheel 不携带这些脚本。
  组件短名、公开导出、Torch 包装符号、Schema、制品键和运行时资源路径必须唯一。
  新程序用下文的局部编号和 `bind_dispatch`，无需向 SDK 增加全局枚举。

### 构建扩展契约

`build_api = "1"` 的回调接收 [NativeBuildContext](docs/API.md)。构建器读取声明后校验版本。
各程序的翻译单元按 `targets` 检查依赖。多个程序共用的文件须适用于所有使用它的目标。
只在部分目标上使用的通信代码，应放进对应程序的专属源文件。公共头和共享源文件应能在所有选中目标编译。
CANN 将 ACLNN 头安装在同一个目录。跨程序或跨组件的不同 API 头须使用不同的文件名，建议带上组件名。

以下回调按需实现。每个组件有独立的 `ctx.workspace`。用 `ctx.socs` 读取所选目标，用 `ctx.targets` 遍历已声明的通信目标。

| 回调 | 执行条件与职责 |
| --- | --- |
| `common_artifacts(ctx)` | 公共阶段执行一次，缓存命中也执行。用 `ctx.export_headers` 导出已声明资源 |
| `shared_host(ctx)` | 编译各框架版本共享的主机库，写入 `ctx.host_output` |
| `torch_definitions(ctx)` | 为当前框架返回 CMake 定义列表，可引用本组件工作区 |
| `adapter(ctx)` | 每个框架和通信目标调用一次，使用 `ctx.variant` 和 `ctx.cxx_standard`，返回以 `variant_keys` 声明的键组成的字典 |
| `capabilities(backend, socs)` | 仅在本组件声明通信依赖的目标上返回能力字典，与 `ctx.targets` 一致。重复的能力名会导致构建失败 |

`torch_definitions` 返回形如 `["-DBLOCK_SIZE=16", "-DTILES:STRING=22;35"]` 的列表。
变量名使用字母、数字和下划线，首字符不能是数字。可选类型为 `BOOL`、`STRING`、`PATH`、`FILEPATH`。
同一回调不能重复定义同名变量，不能覆盖 SDK 上下文变量或传入额外的命令行选项。
这些值只在本组件的 CMake 扩展中生效。例如在 `extension.cmake` 中使用
`target_compile_definitions(${HP_TORCH_TARGET} PRIVATE BLOCK_SIZE=${BLOCK_SIZE})`。
另一个组件可以独立使用 `BLOCK_SIZE=64`，两者都无需了解对方的设置。

`ctx.host_output`、`target.device_output` 和 `target.adapter_output` 是各回调的私有输出目录。
只写入需要发布的普通文件。中间文件放到 `ctx.workspace` 下的其他位置。各阶段完成后构建器合并输出，
允许共享父目录，拒绝符号链接和同一发布路径上的文件冲突。建议用组件名作为输出子目录。

插件可从 `hmc_sdk.build.context` 导入 `NativeBuildContext` 和 `CommunicationTarget` 做类型检查。
`build_api` 描述回调契约，独立于组件版本和清单的 `sdk_api`。不支持的主版本在执行回调前被拒绝。

在 `common_artifacts` 中调用 `ctx.export_headers("provider.symbol", ctx.workspace / "headers")`。
目的路径须在本组件工作区内且尚不存在。文件资源写到指定文件名，目录资源写到指定目录。
导出内容与设备组装使用相同的提供方锁、覆盖层和目标补丁，命中 vendor 缓存也遵守此规则。
组件私有挂载补丁只作用于挂载副本。若多个目标的导出内容不同，按目标分开导出，
例如 `ctx.export_headers("gmm.kernel", ctx.workspace / "gmm35", backend="arch35")`。
单目标或多目标内容相同时可以省略 `backend`。

通信目标提供 `backend`、`npu_arch`、`includes`、`library_dir`、`libraries`、`device_output`，适配阶段另提供
`adapter_output`。链接时按 `libraries` 的顺序传入 `-l<name>`，不在组件中写死通信库名。
用 `ctx.run_python([script, ...], label=..., target=target)` 启动编译脚本，
用 `ctx.check_library(path, target=target, dependencies=(... ,))` 校验产物。主机阶段省略 target。
通过 `ctx.layout.host(name)`、`device(backend, name)` 和 `adapter(variant, backend, name)` 取得发布相对路径。
运行时调用 `hyper_multicore.shmem.runtime.component_resources(selection, npu_arch, keys, file_keys=...)`，
传入 `validate_native_compatibility()` 的结果、当前设备架构、各后端对应的制品键和文件字段名，获取绝对路径和通信依赖。

旧协议的全局常量与诊断标签分别由 `extensions.wire`、`extensions.labels` 显式指定，文件须列在
`runtime_files` 中。扩展制品的校验模块由 `extensions.validator` 指定，须属于 `sources.python`，
提供 `VARIANT_KEYS` 和 `validate(root, variant, backends, resource_path, layout)`。
内联声明放在 `[native.extensions]`，独立配方放在 `[extensions]`。新程序优先使用局部任务编号。

## 双卡训练算子

[peer_linear](examples/peer_linear) 是可复制到自有仓库的完整工程。两张卡各自持有权重，
每张卡计算 `(peer_x @ weight + 1)²`。每个 rank 输入为 0 至 64 行、每行 16 个 FP16 元素，
本地权重为 16×16 FP16 矩阵。两端行数可以不同，输出为对端行数的 FP32 矩阵。
传入 `group_sizes=(n0, n1)` 和形状为 `[2,16,16]` 的权重时，输入按连续两组发送。
每轮重新交换组长，允许空组。每组独立补齐到 16 行，打包为一次混合核调用，结束后删除填充行。
只缓存按块数和方向编排的任务，不把组长或数据指针放入计划。可传入由 `shmem.empty(1, dtype=torch.int32)`
分配的专用对称信号。每次传输即使行数为零也要发布并等待信号，最后同步后再释放。

1. 在 [component.toml](examples/peer_linear/component.toml) 中声明一个混合核和三个局部任务。
   Host 用 `hyper_multicore.runtime.task_binding(host_entry, name)` 取出核类型与任务编号，
   按块用 `PlanWriter` 编排生产者和消费者。计算顺序、拆分规则和重算条件由算子决定。
2. 每个混合块中，一个 Cube 调用公共 `HmcSdk::MatmulTile16`，两个 Vector 等待块内完成信号，
   各处理八行。乘法输入是两个连续的 16×16 FP16 块，第二块为转置权重。设备把 FP32 投影写入独立区域，
   再调用算子自己的激活原语。编译器按程序生成 `<host_entry>_dispatch.h`，任务名和编号无需写入 SDK 枚举。
3. [Python 绑定](examples/peer_linear/python/torch/peer_linear.py) 按两端协商的方向使用 SHMEM Put 或 Get。
   调用方在初始化两卡进程组后执行 `shmem.acquire()`，分配一块 `shmem.empty(64, 16, dtype=torch.float16)`，
   以 `mailbox=` 传入。使用同一条流，所有 rank 以相同顺序执行前反向。最后同步、释放缓冲并调用 `shmem.release()`。
4. 总行数不超过 16 时保存投影，超过 16 行时反向重新执行 Cube 投影和 Vector 导数任务。
   输入与权重梯度的矩阵乘由 PyTorch 执行，输入梯度通过 SHMEM 返回原 rank。通信在混合核之外。
   `observe` 供示例验证读取投影、激活和两个梯度。计时用 NPU Event，包含该阶段的提交与同步开销。

在已配置 CANN 的开发环境中，复制工程并构建。以下命令以 Atlas A3 系列为例，Ascend 950 使用 `ascend950`。
工作路径须尚不存在。开发环境安装本目录的 SDK，运行环境仅安装生成的 wheel 及平台依赖。

```bash
cp -a /path/to/sdk/examples/peer_linear ./peer_linear
hmc-sdk native --component ./peer_linear --workdir ./build-peer --soc-list ascend910_93
```

把 `build-peer/dist/*.whl` 和 `peer_linear/verify.py` 复制到干净的运行目录。分配两张卡并执行：

```bash
python -m pip install ./hyper_multicore-*.whl
source "$(command -v hyper_multicore_set_env.bash)"
python -m torch.distributed.run --standalone --nproc-per-node=2 verify.py ./dumps
```

验证脚本用 CPU 自动微分独立生成参考，比较输出和两个梯度，并在第二次前向复用通信区后检查旧上下文。
它还检查空输入、非整块、互不相同的行数、通信方向与反向参与者不一致、非法形状及最后的引用计数。
省略最后一个参数可跳过落盘。两卡样例不涵盖跨机时延或大型模型吞吐。

## 公开接口与版本

`sdk_api = "1"` 对应 `hmc_sdk.SDK_API_VERSION`。构建前拒绝未知主版本。
同一主版本下，保留文档所列调用形式、参数含义、默认值和完成事件的责任归属。新增能力使用显式选择，
缺省路径保持原行为。破坏性变更需要新的主版本和迁移说明。组件自己的 `version` 和任务版本单独维护。

- 开发期使用 `hmc_sdk` 的公开导出和本文列出的命令。部署期通过 `hyper_multicore.runtime`
  访问装载器、`CoreSpec`、任务绑定及 `PlanWriter`。通过 `hyper_multicore.scheduler` 导入 `RuntimeConfigC`。通信从 `hyper_multicore.shmem` 引入，
  需要管理进程级租约或传输选项时使用 `hyper_multicore.shmem.runtime`。
- `program_tasks(host_entry, target="arch35")` 返回该入口的名字、执行核类型、局部编号和完成责任。
  `task_binding(host_entry, name, target="arch35")` 返回核类型和局部编号。二者通过 `hyper_multicore.runtime`
  导入，可省略目标。传入未编译的目标会被已有入口拒绝。未注册的入口返回空任务表，单项查询失败。
  诊断使用同一入口名匹配任务，允许不同程序复用编号。
- 只在同一程序、目标和任务表版本内复用计划。私有模块路径、生成头文件内容、内部对象布局和跨包二进制混用
  不在兼容承诺内。完整包和选编包均从相同声明生成 Host 索引，训练时无需读取 TOML。
- [客户端调用用例](tests/test_public_api.py) 约束已有调用和可选参数默认值。
  发布前还需在安装态执行算子入口、Torch 注册与设备回放。程序升级时重新生成计划和设备分发表。

## 设备头文件

通过 CMake 安装后使用 `find_package(HmcSdk CONFIG REQUIRED)`。通用运行时依赖 `HmcSdk::core`，
使用单边通信原语的设备目标链接 `HmcSdk::device`，例如包含 `<hmc_sdk/comm/data_plane/rma.h>`。
通信设备编译还需由调用方提供 CANN 和 SHMEM 的头文件与对应库。仅解析清单或使用不含通信的组件无需 SHMEM。
Python wheel 的头文件目录是 `hmc_sdk/include`，不随包提供设备驱动或 CANN。

在 CMake 和 `hmc-sdk native` 中使用相同的公开头名，如 `<hmc_sdk/runtime/runtime_storage_bounds_host.h>`。
每个组件的设备源文件只能使用该组件在当前目标上声明的依赖。其他组件声明了 `shmem` 也不会提供通信头文件。
`put_pipelined<T>(target, source, elements, peer)` 适用于可经 MTE 访问的对称内存，
调用者独占配置的 UB 和事件 0、1。零元素不传输，非空输入在双缓冲写入完成后返回。
调用者按协议执行 fence、发送完成通知，另行处理附加数据和零行任务的事件计数。

## 读取组件

可将本目录独立复制到开发机，在本目录执行 `python -m pip install .`。
每个组件有一份 `component.toml`。参考 [Scale 任务声明](tests/fixtures/scale/component.toml)。
测试中的源文件由 [夹具](tests/conftest.py) 在临时目录生成，只用于检查声明与文件边界。

下面的例子从开发者提供的目录读取清单。假设该组件只依赖 core，调用方应从自己的依赖锁取得对应版本的源码及适配摘要。

```python
from pathlib import Path

from hmc_sdk import Provider, load_component, resolve


def plan_component(root: Path, core_sha256: str, output: Path):
    component = load_component(root)
    core = Provider("core", "1", core_sha256, ("arch22", "arch35"))
    plan = resolve([component], ["arch35"], lock=[core])
    output.write_text(plan.to_json(), encoding="utf-8")
    return plan.fingerprint
```

### 清单约束

- `sdk_api = "1"`。组件以 namespace 和 name 唯一标识。version 参与计划身份，同一产品不能装配这个组件的两个版本。
- `sources` 列出公共 host、device、torch 文件，python 文件或目录、include_dirs 目录和有序 patches。runtime_files 列出部署资源文件。
  使用组件内相对路径。目录参与递归摘要，避免把缓存、其他组件或仅限部分架构的源放入公共目录。
- 每个 Program 声明 entry、executor、layout、端口、Host 和 Device 入口及协议。可通过 host_sources 和 device_sources 补充私有源。
  缺省 targets 继承组件目标，显式指定时只允许子集。每个选中目标都需要至少一个可用入口。
- native 不使用任务表，pipeline 可使用固定流水，queued 必须有任务。Task 的 local_id 为 uint32，保留 0 和 10。
  ID 在单个 Program 内唯一。单任务声明一个 cube 或 vector。完成者为 worker 或 provider，ordered 仅供 pipeline 使用。
- 端口按顺序绑定。shape 的空数组表示标量，符号维度用标识符表示。alignment_bytes 为正的二次幂。
  私有原语在 programs.primitives 声明，Task 按名称引用。原语没有任务编号和独立完成事件。
- 解析不执行业务代码。lower、device_impl 和导出符号只校验声明与引用关系，符号是否实际存在须由后续编译、链接与加载验证。

## 依赖选择与计划复用

`resolve(components, targets, *, lock, features, variants, toolchain)` 接收已解析的快照。
组件和入口的 requires、额外指定的 features 都引用显式提供的 Provider，形式为名称或 `名称@精确版本`。
lock 中每个名称只有一份锁定记录，sha256 为 64 位小写十六进制摘要。解析器不下载或验证远端源码。
传入的 FrameworkVariant 使用规范化的 Torch、PTA release 和 C++ ABI，选择键不能重复。

- 各目标分别解析依赖，依赖先于使用者。缺失、版本冲突、环和架构不匹配都会终止选择。
- host_entries 和 host_sources 为所有选中入口的并集。各目标的 device_sources、providers 和 excluded 单独记录。
  组件和目标的输入顺序不影响结果，端口顺序、补丁顺序和源码内容影响结果。
- `link_program(component, entry, target)` 返回映射身份。用新句柄的 `check_compatible(old_handle)` 检查旧任务表。
  任务映射相同不代表源码相同。源码变化后重新加载组件，再比较完整计划的 fingerprint。
  调用方必须提供真实的 toolchain 标识和适配器选择，才能将计划用于对应环境的比较。

## 运行时边界和 C++ 接入

`hmc_sdk.core.abi` 声明字节布局、事件和设备核类型。`hmc_sdk.core.runtime` 分配、校验与序列化运行时，
`hmc_sdk.core.worker_queues` 将调度结果安装为稠密或显式队列。业务任务号、动态操作号和私有 tiling 由程序定义。
下面的空表可在无设备环境中检查部署双方约定的版本和容量。

```python
from hmc_sdk.core.abi import RUNTIME_PROTOCOL_VERSION
from hmc_sdk.core.runtime import allocate_runtime_config, serialize_runtime_config

cfg = allocate_runtime_config(16, group_count=0, num_workers=2)
cfg.protocol_version = RUNTIME_PROTOCOL_VERSION
image = serialize_runtime_config(cfg)
```

队列中的任务由组件填写。提交前调用 `validate_runtime_queues(cfg)` 校验索引和事件范围。
使用固定流水时包含 `hmc_sdk/runtime/aiv_pipeline_worker.h`；图调度使用 `hmc_sdk/runtime/program_worker.h`。
程序提供 tiling、事件、诊断缓冲区位置和 `ExecuteComputeKernel`。默认协议只处理本地事件。
若传输提供方已负责发布完成，组件需要提供自己的完成策略，防止重复发布。
设备头文件需要配套的编译器和 CANN 头文件。两个 CMake 目标都只导出头文件，没有常驻动态库。

从独立 SDK 源目录构建并安装 C++ 头文件。

```bash
cmake -S . -B /tmp/hmc-build -DCMAKE_INSTALL_PREFIX=/tmp/hmc-install
cmake --build /tmp/hmc-build
ctest --test-dir /tmp/hmc-build --output-on-failure
cmake --install /tmp/hmc-build
```

消费项目在配置时传入 `-DCMAKE_PREFIX_PATH=/tmp/hmc-install`。
使用 `find_package(HmcSdk 0.1 CONFIG REQUIRED)` 后，可通过 `target_link_libraries(my_host PRIVATE HmcSdk::core)`
获得 Host 边界检查头文件。设备目标可使用 `HmcSdk::device`。目标不引入框架或通信库。
Python 的运行时随 SDK wheel 安装，CMake 安装只提供 C++ 部分。

### 运行时队列与扩展数据

部署侧通过 `hyper_multicore.scheduler` 获取 `RUNTIME_HEADER_BYTES`、`WAIT_HEAD`、`serialize_worker_queues` 和 `serialize_runtime_config`。
组件可在配置的 `runtime_extension` 中提供一对值 `(version, payload)`。版本为非零的 32 位无符号整数，数据非空。
序列化器将载荷起点按 64 字节对齐，并检查总长度可用 32 位偏移表示。设备程序按约定的版本和长度解析组件数据。
未提供扩展时保持基础布局。

## 通信队列与运行时租约

`hmc_sdk.providers.comm` 提供主机端机制。导入模块和编排队列无需加载通信后端。
算子决定参与者、可用工作核及允许并行读的任务。下面的工作核编号仅作示例。

```python
from hmc_sdk.providers.comm.peers import PeerWorkers, validate_channel_owners

workers = PeerWorkers(rank=1, size=4, workers=(2, 6))
owner = workers.worker(peer=2, fragment=0)
validate_channel_owners([(2, 0, owner), (2, 1, owner)])
```

`workers.local_workers` 返回未分配远端对端的工作核元组。若没有空闲工作核，则按原顺序返回全部工作核。组件据此编排本地搬运。
将完整计划中所有独占队列的 `(peer, channel, worker)` 交给同一次校验。
仅独立读取可指定 `independent_read=True`。提交和等待同一物理队列的操作须归属于同一工作核。

`hmc_sdk.providers.comm.lease.RuntimeLease(runtime, group, device)` 接收实现
`root_members`、`acquire` 和 `release` 的后端。资源所有者串行管理租约，重用前调用
`check_binding(group, device)` 校验成员顺序和设备。`acquire(heap_bytes)` 仅在新增引用时返回 True。
有初始队列需求的组件可向支持该参数的后端传 `acquire(heap_bytes, default_udma_qp_count=n)`。
该建议仅在首次初始化且未显式配置时生效，后续引用不重配队列。未提供时按原有签名调用后端。
确认读者完成并回收分配后调用 `release()`。释放失败时保留引用。
设备传输、远端可见性和对称分配仍由实际通信后端负责，SDK 离线包不包含 SHMEM 二进制。

`PeerStreamBatch` 使用调用方提供的流池和启动事件。同一对端在一轮中复用同一条流，每条活动流只等待一次启动事件。
发布完成或部分提交失败时调用 `record_completion()` 并传入事件工厂。组件在回收或复用存储前等待返回的所有事件。
这些本地事件不能替代远端读者的确认。

### Torch 模块的执行资源

在组件的 `native.capabilities` 中声明 `module`，从 `hyper_multicore.runtime` 导入
`MulticoreModule` 和 `RuntimeOwner`。仅使用以下接口，无需访问资源组或全局管理器的内部字段。

| 时机 | 组件职责 |
| --- | --- |
| 构造 | 向基类传入 `resource_specification`、`resource_compatibility_key`、`resource_scope_key`。规格中的字典提供顶层只读视图，嵌套值应保持稳定 |
| 绑定前 | 串行复用可调用 `share_execution_resources(modules)`。从 `resource_specification`、`resources_shared` 读取配置，通过 `set_resource_compatibility_key(key)` 补齐首个输入才能确定的布局 |
| 首次使用 | 定义 `resource_root()` 指定通信组，`resource_signature(tensor)` 返回各 rank 一致的静态签名。一个 rank 输入非法时调用 `reject_execution_binding(error)` 参与同一轮校验 |
| 创建与访问 | `execution_resources(tensor)` 按设备和类型绑定并复用资源。`bound_resources` 仅查询。实现 `create_execution_resources(tensor, *, shared, active_specifications)` 返回支持 `lifecycle_signature()`、`can_close()`、`close()` 的对象 |
| 租约 | 实现 `runtime_owner(resources)`，无额外租约时返回 `None`。一份租约始终返回同一对象，独立租约使用不同对象。持有者实现 `detach_runtime()`，失败时保留可重试状态 |
| 绑定回滚 | 工厂返回后，若任一 rank 获取 owner 失败或共享关系不一致，SDK 调用 `abort_execution_resources(resources)`。默认调用 `resources.close()`。工厂还申请了专属租约时，重写此方法归还未转交的引用，保留仍在共享的引用 |

各 rank 必须使用一致的通信根、绑定顺序和租约共享关系。进程内有活动工作区、待回滚资源或待释放的租约时，
不能切换通信根。全部清理后可在新根上重新绑定。默认根 `None` 与已初始化的 WORLD 等价。

通信根必须预先建立并在各 rank 上保持一致。`resource_signature`、`lifecycle_signature` 和
`can_close` 只做本地检查，签名使用可序列化、可直接比较的静态值。
首次绑定、回收孤儿或关闭时，任一 rank 的这些回调抛出异常，参与者均会收到失败，修复原因后可重试。
已绑定工作区的常规复用无需新增集合通信。

只有全部 rank 确认后，`bound_resources` 才返回新工作区，租约才转交 SDK。
工厂在返回前失败时自行撤销本地申请。若工厂内部需要集合通信，应在进入集合调用前先协调本地失败。
回滚失败时，保留模块并在参与 rank 上重试 `close()`，再创建新绑定。回滚实现必须支持重试。
最后一次反向及异步读写完成后，各 rank 按相同顺序
调用模块的 `close()`。资源清理需支持重试。先关闭工作区，再释放已无工作区使用的租约。
同一持有者只释放一次。对端失败时已成功的 rank 仍需参加重试协商，不能自行重新绑定。
已绑定共享工作区的成员都要按相同顺序显式关闭。各 rank 确认均为最后一个成员时才释放工作区。
成员存活情况不一致时，各端先移除当前成员，保留工作区到后续集体回收或关闭。
工作区的本地关闭成功后，SDK 在其他 rank 重试时只参加结果协商，不再访问该工作区。
工作区内部若包含集合操作，需要先在组件内协调失败，保证尚未完成的集合步骤仍有全部参与者。
垃圾回收只撤销本地成员资格。下次集体绑定时先协商复用或回收孤儿工作区，再按交接结果释放空闲租约。
复用同一持有者时保留一份租约。如果旧工作区被淘汰、新绑定被拒绝且旧租约释放也失败，
即使新模块的 `bound_resources` 为 `None`，也要在各 rank 上保留并调用该新模块的 `close()`，直到成功。
此后才能继续创建绑定。通信组失效或设备 trap 后需重启进程。

## 编排本地静态任务

组件选择执行顺序和分片规则。使用 DAG 时，先调用 `graph.propagate_splits(partition)`，
再把选好的 `builder(node, writer)` 传给 `hmc_sdk.core.writer.compile_plan`。
每个节点可以写入多个批次，合计任务数必须与节点声明一致。不同组件的策略名称相互独立。
[自定义编排示例](tests/test_writer.py) 在相同的输入上分别使用正序和逆序。

固定布局也可以直接填写批次。下面的生产阶段分成三片，最后一片只有一行。
两个消费者均须等到事件 0 的三次完成通知才能执行。核类型和任务编号由调用方约定。

```python
from hmc_sdk.core.graph import TilePartition
from hmc_sdk.core.writer import PlanWriter

tiles = TilePartition(extent=65, tile=32)
writer = PlanWriter(workers={1: 1, 2: 2}, task_capacity=tiles.count + 2, event_capacity=1)
writer.emit(1, 101, tiles.count, tiles.tile, signals=0)
writer.emit(2, 102, 2, 1, waits=0)
plan = writer.finalize()
assert plan.thresholds == ((0, 3),)
```

此处 `task_capacity` 为应写满的任务总数。事件编号从零开始，小于 `event_capacity`。
`None` 表示该任务没有等待或发布事件。`reorder` 仅接受同一核类型下的完整排列。
`finalize` 按同类核数和固定步长检查各队列能否推进，返回只读计划。无论检查成功或失败，该写入器都不能再次提交或修改。
该检查适用于本地 FIFO 队列，不覆盖动态抢占、跨设备事件或通信可见性。

## 仓外独立交付

下列命令适用于本地计算、一个 Python 模块加载一个 C 接口共享库的组件。
编译机需要组件的编译工具链，交付命令还需要 wheel。示例从 SDK 源目录开始，先激活 CANN。
只执行自己信任的 `build.py`。多个组件在 plan 和 build 两步各自重复传入 `--component`。

```bash
python -m pip install '.[delivery]'
work=$(mktemp -d)
cp -R examples/scale "$work/my_op"
cd "$work"
hmc-sdk plan --component my_op --target arch35 --toolchain cann-9.2.0 --out plan.json
hmc-sdk build --component my_op --plan plan.json --toolchain cann-9.2.0 --workdir build
hmc-sdk package --workdir build --name acme_scale --version 1.0.0 --out dist
hmc-sdk verify --product dist/acme_scale-*.whl --target arch35
```

- `plan` 只读清单和文件。工具链标识由调用者按实际环境填写。计划与 SDK、目标和源码摘要绑定。
- `build` 要求新的仓外目录，重新解析清单后执行每个组件的 `build.py --target ARCH --output DIR`。
  每个脚本作为唯一 Host 源声明，产出 `lib<组件名>.so`。每个组件声明一个顶层 Python 文件，
  例如 `acme_scale.py` 将作为 `acme_scale/__init__.py` 部署，通过相对文件位置查找同目录库。
- `package` 校验中间文件清单和 ELF 类型。只交付 Python 外观和共享库，构建对象、SDK 和头文件不进入包。
  不同设备目标使用不同的发行版本或输出目录。生成的 Linux 平台标签不区分设备架构。
- `verify` 校验设备目标、文件集合、RECORD 和摘要。它不执行组件，也不验证发布人身份。
  模型环境需预装组件所用的框架、CANN 和驱动。在没有安装开发 SDK 的新环境中验证实际部署。

```bash
python -m pip install --no-deps dist/acme_scale-*.whl
python -c 'from acme_scale import capacity; print(capacity())'
```

该交付路径仅适用于与 Python ABI 无关的 C 接口和本机 Linux 平台。
带通信、独立框架扩展、额外运行资源或外部补丁的组件需要自己的提供方和适配器构建流程。
设备数值验证仍需在目标机执行。下节也给出了直接使用组件脚本的方式。

## 仓外开发和部署 Scale

[完整示例](examples/scale) 用同一份私有乘法原语实现 FP32 正向 `y = alpha * x` 和输入梯度
`dx = alpha * dy`。系数是常量，不求系数梯度。两个 Program 都使用局部任务号 101。
各自的清单定义端口、实现和完成方。`bind_dispatch` 显式绑定 Host 函数，
`compile` 按入口创建独立计划，`device_header` 校验计划身份并生成静态分发。
`labels.json` 保留每个入口的版本摘要和任务名称，供离线解码。

使用带 CANN 编译器的开发环境，在 SDK 目录执行以下命令。
`CANN_ROOT` 指包含 `set_env.sh` 的安装目录。按设备选择 `arch35` 或 `arch22`，分别构建。

```bash
source "$CANN_ROOT/set_env.sh"
python -m pip install .
work=$(mktemp -d)
cp -R examples/scale "$work/scale"
cd "$work/scale"
python build.py --target arch35 --output "$work/out"
mkdir "$work/deploy"
cp "$work/out/libscale.so" acme_scale.py verify.py "$work/deploy/"
```

将 deploy 目录复制到目标机。使用已配置 CANN、驱动、torch 和 torch_npu 的运行环境，
在该目录执行 `python verify.py`，验证空输入、整块、尾块、跨流、反向梯度和非法输入。
运行时无需安装 SDK 或 HyperMulticore。默认最多处理 2051 个元素，每块 256 个。
在构建命令中传入 `--elements N` 可以改变容量。输入超过容量时会在启动前报错。

```python
import torch
from acme_scale import scale

x = torch.randn(4, 128, device="npu", requires_grad=True)
y = scale(x, 2.0)
y.sum().backward()
torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))
```

`hmc_sdk.build.include_dir()` 提供已安装的设备头文件路径。
`HmcSdk::RunLocalTiles` 按调用方给出的 worker 编号和数量遍历独立块，只接受由本地 worker 完成的任务。
带依赖事件、远端完成通知或有序流水的算子应使用自己的执行协议。
示例动态库提供 C 入口，PyTorch 绑定和一阶自动求导由组件自己的 `acme_scale.py` 提供。

## 验证

从主仓根目录运行 `python -m pytest sdk/tests -q`，或在 SDK 目录运行 `python -m pytest -q`。
该套件独立于主仓 `tests/ut`。测试在临时目录构造组件和锁，覆盖独立导入、错误输入、版本冲突、单组件与多架构组合。
[组合选择用例](tests/test_resolve.py) 使用模拟声明，不代表真实算子已完成独立选编或设备验收。

### 隔离验收

在已准备好构建依赖且未安装开发 SDK 的 Python 环境中运行。脚本创建不同的开发和运行虚拟环境，
将 SDK 复制到独立目录构建，安装运行 wheel 后逐项检查导出。输出目录必须是新目录。
可用 `DEPS` 传入依赖缓存的绝对路径。未传组件时会生成带 SHMEM 的示例并在一张已分配的卡上计算。
传入组件路径时只构建并检查接口，训练精度和通信需要再执行相应的设备用例。

```bash
bash sdk/tests/verify_native.sh ascend910_93 /tmp/sdk-example
bash sdk/tests/verify_native.sh ascend910_93 /tmp/sdk-experts ./operators/mega_moe
```

### 双卡隔离验收

只导出 `sdk/` 即可运行。脚本从已安装的只读开发包构建外部工程，核对编译前后的文件摘要，
再从另一个虚拟环境验证输出包只含样例内核，运行上述双卡测试。需要提前分配两张卡。
从主仓执行时也可设置 `NPU_RUN="$PWD/tests/common/npu_run.py"`，只在运行设备用例时申请两张空闲卡。

```bash
bash sdk/tests/verify_training.sh ascend910_93 /tmp/hmc-peer-check
```
