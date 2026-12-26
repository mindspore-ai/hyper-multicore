# 测试指南

`tests/` 包含 HyperMulticore 的 CPU 单测、真实 NPU 系统测试和共用测试工具。
本文说明测试环境、用例归属、执行命令、代码检查以及失败定位。命令示例默认从仓库根目录执行；
也可在 `tests/` 下使用相对用例路径。NPU 安装态验证在下文所述的源码外测试目录运行。

## 哪些用例放在这里

| 类型 | 放置位置 |
| --- | --- |
| MegaMoE、MegaGate、MegaMHC 的 native 正反向、梯度、动态输入及多 stream 行为 | [torch/](torch/) 中对应组件的 launcher/worker |
| SHMEM 实际设备上的分配、通信、同步和生命周期 | [torch/shmem/](torch/shmem/) |
| 需要真实 kernel 执行的 profiling、tensor dump 和计时 smoke | [torch/](torch/) 中对应诊断或性能用例 |
| 不需要 NPU 的调度、配置、序列化、参数校验和 mock 单测 | [ut/](ut/) |
| 多个测试共用的参考实现、golden 和启动工具 | [common/multicore/](common/multicore/) |

独立小网络示例的 CPU 接线与训练检查位于 `ut/examples/`，对应 [examples](../examples/README.md)。
本目录测试独立运行，不依赖 HyperParallel 或外部模型工程。

### 目录约定

- `ut/test_*.py`、`ut/modules/`、`ut/torch/` 和 `ut/shmem/` 放置 CPU 单测，可直接由 pytest 执行。
- `ut/build/check_build.py` 独立执行轻量构建源码检查，不由 pytest 自动收集，详见[构建检查说明](ut/build/README.md)。
- `ut/test_native_loading.py` 验证安装包的适配选择、完整性和加载状态，不依赖构建源码。
- `common/` 放置共用工具和参考实现，不单独作为测试入口。

NPU 用例位于 `torch/`：

- `test_*.py` 是 pytest 收集入口，负责环境准备、设备需求和启动 worker。
- `_test_*.py` 是实际设备 worker，负责创建输入、执行算子和断言；由 launcher 指定运行。
- `shmem/` 按相同方式组织通信测试。
- `benchmark_mega_mhc.py` 和 `benchmark_mega_mhc_grad.py` 是独立精度对照脚本，
  不属于 pytest 自动收集的套件。运行 `pytest tests/torch` 不会执行它们。

launcher 及其顶层导入必须保持轻量，不导入 Torch、torch-npu 或 HyperMulticore。
框架和设备初始化放在 worker 中。复用现有组件的 launcher/helper，避免另建启动流程。
公共 launcher 在 checkout 或安装态测试副本的根目录启动 torchrun，避免 `tests/torch` 遮蔽框架。
rank 日志仍保存到调用者启动目录下的 `logs/`。

## 环境准备

### CPU 单测

激活 Python ≥3.10 及配套的 Torch/torch-npu 环境，确保 `python` 与 `python3` 指向该环境。
从源码根目录安装开发依赖：

```bash
python -m pip install -r requirements.txt setuptools wheel "packaging>=22"
python -m pip install pytest
python -m pip install "tomli>=2; python_version < '3.11'"
```

CPU 单测不需要分配 NPU 卡；若环境中安装了 torch-npu，需先激活配套 CANN 以便加载 `libhccl.so` 等动态库。
C++ runtime ABI reader 检查需要支持 C++17 的 G++。示例模型检查需要配套的 `examples/` 源码。
未指定已安装包时，pytest 从当前清单在临时目录组装 Host 包，退出时清理。也可手动运行
`python scripts/prepare_python.py /path/to/empty` 并将该目录加入 `PYTHONPATH`。它不包含设备二进制。
运行包不带开发头。C++ ABI reader 从同版本测试源码及 SDK、组件头编译，常量取自实际导入包。
独立安装态测试需同时带上这些测试输入，模型运行无需携带它们。

支持从仓库根目录或 `tests/` 启动，例如：

```bash
# 仓库根目录
python -m pytest tests/ut/examples/mhc/test_mhc_model.py -q

# tests/ 目录
cd tests
python -m pytest ut/examples/mhc/test_mhc_model.py -q
```

### NPU 系统测试

需要 Linux、匹配制品标签的 Python/CPU 架构与 Torch/PTA 分支、彼此兼容的 CANN/驱动、pytest，以及已构建的 native payload。
使用 `hyper_multicore_build_info` 查看安装包构建矩阵；构建 PTA post 和 CANN 版本不作为运行时版本门禁。
安装和构建步骤见[构建与安装指南](../docs/build.md)。

先激活 CANN，然后选择一种运行方式：

**源码模式**：从仓库根目录使用本次构建的 payload。

```bash
source /path/to/cann/set_env.sh
export PYTHONPATH="$PWD/build/stage${PYTHONPATH:+:$PYTHONPATH}"
source build/stage/hyper_multicore/lib/set_env.bash
```

**安装模式**：安装目标 wheel 后，在源码树之外准备测试目录。
完整 UT 还需要同一版本的源码夹具。将它们放入归档，运行时只提取测试指定的文件。
清除指向源码的 `PYTHONPATH`，在新的测试目录激活已安装包，避免从 checkout 导入生产代码。

```bash
# 从与目标 wheel 对应的源码根目录执行
test_run_dir=$(mktemp -d)
cp -R tests examples "$test_run_dir/"
git archive --format=tar -o "$test_run_dir/hyper-multicore.tar" HEAD sdk operators
unset PYTHONPATH
cd "$test_run_dir"
source /path/to/cann/set_env.sh
source "$(command -v hyper_multicore_set_env.bash)"
```

在启动 pytest 前完成上述激活。用 `ASCEND_RT_VISIBLE_DEVICES` 选择物理设备，按升序填写，
并确认参与设备有足够显存。launcher 从列表中取本用例所需的设备数；省略该变量时从卡 0 开始选择。
卡数不足会报错，不会自动缩小测试规模。

## 选择和执行用例

无参数 pytest 可能同时收集 CPU 和 NPU。应显式指定 `tests/ut` 或 `tests/torch`，
下面的命令均指定测试路径。

### CPU 单测执行

从源码根目录运行：

```bash
# 查看 CPU 用例，执行全部单测，或只运行一个文件。
python -m pytest tests/ut --collect-only -q
python -m pytest tests/ut -q
python -m pytest tests/ut/test_native_loading.py -q
```

可以用 `::test_name` 选择函数；对于 unittest 类，使用 `::ClassName::test_name`。
具体节点以 collect 输出为准。CPU 单测的 traceback 直接出现在当前 pytest 输出中。

### 构建系统定向回归

在源码根目录单独执行 SDK 接口、依赖和原生组装测试。测试覆盖单选、合选与反序合选，
检查 Host、Torch、Device 私有头以及 Python 导入、构建扩展、通信协议和公开导出名的归属。通过 [SDK 隔离验收](../sdk/README.md#隔离验收)
检查只读开发包的实际编译和独立安装。使用未安装开发 SDK 的环境，每次指定一个新工作目录。

```bash
python -m pytest -q sdk/tests
bash sdk/tests/verify_native.sh ascend950 /tmp/hmc-gate-test operators/mega_gate
```

在源码根目录分别运行以下命令，检查组件单选、正反顺序合选、动态导入、同名包遮蔽、导出和构建回调。
最后一项使用 CPU Gloo 双进程，注入单侧签名、就绪和租约释放异常，并在同一进程组内重试。

```bash
python -m pytest -q sdk/tests
python tests/ut/build/check_build.py
python -m pytest -q tests/ut/test_resource_agreement.py
```

安装带通信和模块能力的运行包后，用两张已分配的设备检查单侧回调异常、孤儿淘汰与候选绑定同时失败后的恢复，
以及独立和共享租约的关闭顺序。各轮须能继续绑定，最终 SHMEM 回到 `Uninitialized`。

```bash
python -m pytest -sv tests/torch/shmem/test_binding.py::test_binding_independent_module_owners
```

依赖源码的轻量构建检查使用独立入口；安装态适配加载检查由普通 pytest UT 执行。
用例归属、编写要求和耗时约束见[构建检查规范](ut/build/README.md)。

```bash
python tests/ut/build/check_build.py
python -m pytest tests/ut/test_native_loading.py tests/ut/test_loader.py -q
```

`check_build.py` 不由 pytest 自动收集，需通过上述独立命令执行。

SHMEM Runtime 配置解析和设备身份检查由 native 构建中的 CTest 执行，不需要运行设备通信。
可在已配置并编译测试目标的 SHMEM 构建目录中定向执行：

```bash
ctest --test-dir /path/to/shmem-build -R '^shmem_(config|device_identity)$' --output-on-failure
```

安装态加载用例使用自包含的 payload 夹具，不要求具备 C++ 源码、CMake 文件或仓库检查脚本。

### NPU 用例执行

launcher 已经负责启动分布式 worker，以下 pytest 命令直接运行即可。手工单卡回放见对应小节。

### NPU 入口与设备数

| 入口 | 需要的 NPU | 主要覆盖 |
| --- | --- | --- |
| [test_mega_gate.py](torch/test_mega_gate.py) | 1 | text/vision 路由、正反向、数学顺序、动态形状、训练图、符号解析并发和 Tensor dump |
| [test_mega_mhc.py](torch/test_mega_mhc.py) | 1 | 同形状多 stream 前向/反向，以及 profiler、Kernel/Task 快照与 native 结果一致 |
| [test_mega_moe.py](torch/test_mega_moe.py) | 按用例为 2、4 或 8 | 输出及完整梯度、概率/clamp 位置、checkpoint 重算、SGD、push/pull、Router、容量、生命周期、subgroup 和动态 token |
| [test_hot_replica.py](torch/test_hot_replica.py) | 按用例为 2、4 或 8 | Atlas A3系列产品的 BF16 HotReplica Push/Pull、EP8 compact 反向与精度、EIO/EOI、宽槽与硬限、重入/非重入重算、共享 bank 与诊断 |
| [MXFP8 Token Wave](torch/test_mega_moe.py) | 8 张卡，Ascend 950PR&950DT系列产品 | UDMA Pull 和 MXFP8 索引 Push。覆盖 256/512 行、Wave 和 task 采集、变长和零 token。已验证规格包括 32 AIC/卡。 |
| [MXFP8 框架回调](torch/test_mega_moe.py) | 2 张卡，Ascend 950PR&950DT系列产品 | FC1 激活换出、外部梯度缓冲、交错调用、跨流与 EP 失败传播 |
| [test_mega_moe_device_route.py](torch/test_mega_moe_device_route.py) | 按用例为 1 或 2 | 精确与有界路由、合成 EP64、连续下发、非法计数拒绝及 BF16/MXFP8 有界路由训练。MXFP8 需要 Ascend 950PR&950DT系列产品。 |
| [test_swiglu_clamp_st.py](torch/test_swiglu_clamp_st.py) | 1 | SiLU 前后 clamp 的前向与反向数值、边界梯度 |
| [test_mega_moe_profiling.py](torch/test_mega_moe_profiling.py)、[test_mega_moe_tensor_dump.py](torch/test_mega_moe_tensor_dump.py) | 2 | kernel trace 和 tensor dump |
| [shmem/test_binding.py](torch/shmem/test_binding.py) | 按用例为 1 或 2 | 分配、释放、通信、stream 顺序、错误及原生日志 |
| [shmem/test_all_gather.py](torch/shmem/test_all_gather.py) | 按用例为 1、2、4 或 8 | all-gather 边界、数据正确性、stream 可见性和设备 guard |

MoE 基础精度、`test_mega_moe_fx_training` 和 `test_mega_moe_numerical_modes` 用例需要 2 卡，
Router、subgroup、group-list 和计时 smoke 需要 4 卡，
自动 token 用例需要 8 卡，包含变长/空 rank、容量增长及保留图回归。SHMEM 的设备 guard 用例虽然只有一个 worker，也需要两张可见卡。
`allcards` 标记的实际卡数以各 launcher 的 `num_proc`/`num_devices` 为准。

`test_mega_moe_native_bitwise` 是需要源码中 `examples/` 的 8 卡 level1 用例，
直接对照 `examples.moe.experts.NativeExperts`。测试图只包含 routed experts，
不含 attention、norm 或 shared expert；Torch/NPU 确定性关闭，HCCL 确定性环境变量清除。
push/pull 分别运行 4 步，使用 E64、top-k 8、4096 tokens/rank、H=5120、I=1792、B0、无 clamp。
每步先检查 Native A/A，再对输出、dX、路由概率梯度和两组专家权重梯度进行完整逐字节比较，
随后检查相同 FP32 master AdamW 的权重、状态以及回写的 BF16 参数；任一 rank 出现逐字节差异即失败（仅覆盖该固定配置）。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m pytest tests/torch/test_mega_moe.py::test_mega_moe_native_bitwise -v -s
```

### 查看将要运行的用例

```bash
python -m pytest tests/torch --collect-only -q
python -m pytest tests/torch/test_mega_moe.py --collect-only -q
```

### 单用例

```bash
# 单卡 Gate 正反向。
export ASCEND_RT_VISIBLE_DEVICES=0
python -m pytest tests/torch/test_mega_gate.py::test_mega_gate_basic_parity -v -s

# 双卡 MoE 精度。
export ASCEND_RT_VISIBLE_DEVICES=0,1
python -m pytest tests/torch/test_mega_moe.py::test_mega_moe_level0_precision -v -s

# 双卡 MoE 数值模式：概率前后位置 × 三种 clamp 配置。
python -m pytest tests/torch/test_mega_moe.py::test_mega_moe_numerical_modes -v -s
```

参数化用例的具体 ID 以 collect 输出为准。复制该 ID 并加引号，可以只运行其中一项。

`test_mega_moe_numerical_modes` 在一个双卡 worker 中覆盖六种配置：
通过公开的 `MegaMoeNumericsOptions` 配置 `apply_probs_before_fc2=False/True`，
分别搭配不 clamp、SiLU 前 clamp、SiLU 后 clamp，使用 `numerics_options=` 传给执行器。
每种配置分别执行普通 forward/backward 和 non-reentrant checkpoint，检查输出、输入梯度、
路由概率梯度及两组专家权重梯度，并确认 checkpoint 实际触发重算。
六种配置中穿插覆盖 push/pull 和 EIO/EOI；输入包含 `gate=0.625, limit=0.5` 的位置判别值、up clamp 边界、选中概率为零及冷专家。

### MXFP8 概率及选择性重算验收

在 Ascend 950PR&950DT系列产品上，使用与当前环境配套的 native 制品。第一项是单卡独立 CANN 参考，需安装与 CANN
版本匹配的 `cann_ops_nn` Torch 扩展。它检查 FC2 前后加权、路由及共享重算的输出和全部梯度。
FC2 前加权的概率梯度用 PyTorch 显式重放 FP32 行规约，逐位检查，避免依赖扩展版本的求和顺序。
专家序用例覆盖常规宽度、1792 列的非整幂向量数和 9216 列的宽行。
第二项是双卡 Push/Pull 回归，覆盖零概率、冷专家、尾块、多个待反向前向和乱序反向，并在反向前替换物理权重轴。

```bash
python -m pytest tests/torch/test_mega_moe_device_route.py::test_mxfp8_selective_oracle -v -s
python -m pytest tests/torch/test_mega_moe_device_route.py::test_mxfp8_selective_recompute -v -s
```

需要从源码根目录手工回放单卡结果时，可直接运行以下入口。它们使用同一个 `cann_ops_nn` 参考。

```bash
python -m tests.torch._test_mega_moe_mxfp8_bitwise --output /tmp/mxfp8-routed-shared.json
python -m tests.torch._test_mega_moe_mxfp8_bitwise --case shared-swiglu --output /tmp/mxfp8-swiglu.json
python -m tests.torch._test_mega_moe_mxfp8_bitwise --case shared-streamk --output /tmp/mxfp8-streamk.json
```

### MXFP8 Token Wave 与框架回调验收

前两项使用 8 卡验证 Pull 和索引 Push 的 Wave 执行，第三项使用 2 卡验证框架回调。各入口独立执行。

```bash
python -m pytest tests/torch/test_mega_moe.py::test_mega_moe_mxfp8_token_wave -v -s
python -m pytest tests/torch/test_mega_moe.py::test_mega_moe_mxfp8_token_wave_indexed_push -v -s
python -m pytest tests/torch/test_mega_moe.py::test_mega_moe_mxfp8_framework_callbacks -v -s
```

### 组件或完整套件

```bash
# 单卡组件测试。
export ASCEND_RT_VISIBLE_DEVICES=0
python -m pytest tests/torch/test_mega_gate.py tests/torch/test_mega_mhc.py -v

# 完整 NPU 套件，包含 8 卡用例。
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
mkdir -p logs
python -m pytest tests/torch -v --junitxml=logs/npu.xml
```

也可以用 `-m level0` 选择基础检查，或 `-k` 按名称过滤。当前 MHC 多 stream 用例标记为 level1，
不会包含在 level0 选择中。默认 pytest 串行执行各 launcher；不要用 pytest-xdist 并行扩展整套测试。

## 代码检查

从仓库根目录检查本地导入、测试路径、下游依赖隔离和锁定补丁：

```bash
python scripts/check_repository.py
```

pre-commit 运行 Pylint、Lizard 和 Markdownlint，工具范围、版本及参数以
[hook 配置](../.pre-commit-config.yaml)为准。Pylint 使用仓库的 [`.pylintrc`](../.pylintrc) 逐个检查选中的文件。
这个配置采用 MindSpore 门禁规则及 Python 3.9 检查目标，并加载 HyperMulticore 专项检查。
门禁规则更新时，同步修改 `.pylintrc`。
准备兼容的 Node.js/npm 后，安装 pre-commit 并检查本次修改的文件；以下文件名仅为示例：

```bash
python -m pip install pre-commit
pre-commit run --files scripts/pre-commit/run_pylint.py README.md
```

本地 hook 不覆盖全部 CI 检查。修改原生代码、构建清单或目录时，同步检查 CMake 行宽（120）、
Cppcheck 的 style 规则、Cpplint 的包含路径与命名空间规则，以及 Codespell。
用干净的受版本控制的源码树复查，避免把构建产物和第三方缓存扫入结果。
移动文件时核对 [Cpplint 路径规则](../.jenkins/check/config/filter_cpplint.txt)，仅迁移原有例外。
外部 API 的固定拼写应核对对应平台头文件并在[词表](../.jenkins/rules/codespell/codespell.allow)中注明来源。
门禁失败时以该次流水线打印的工具版本、命令和过滤后明细为准。

首次运行需要下载工具依赖，须有可用网络或已准备的缓存。
若需在提交时自动检查，可执行 `pre-commit install`。

## 添加或扩展用例

### CPU 用例

在 `tests/ut` 对应模块的 `test_*.py` 中新增测试函数或 unittest 方法，沿用相邻用例风格和 fixture。
使用 CPU 输入或显式 mock 检查 host 行为，不创建 NPU tensor 或启动分布式 worker。
需要 C++ 编译、文件或环境变量时，复用现有临时目录、编译 helper 和 mock，避免污染其他用例。
先 collect 新节点，再执行该用例及相关模块。

### NPU 用例

1. **确定测试归属。** 优先扩展 `tests/torch` 已有组件文件，共用参考实现放在 `tests/common/multicore`。
2. **编写 worker 断言。** 在对应 `_test_*.py` 中增加 `test_*` 函数，显式设置当前设备，
   固定随机输入，使用独立参考或既有 golden 检查结果。训练用例应检查相关梯度；按功能需要覆盖参数更新。
   沿用对应数值阈值，多卡用例应检查各 rank 的结果。
3. **注册 launcher。** 在对应 `test_*.py` 中增加入口，通过现有 helper 指定 worker 函数和实际卡数。
   添加平台、level、单卡/多卡及 essential 标记，不在 launcher 中执行算子。
4. **管理资源。** 复用环境准备、设备锁和有界超时 helper。通信用例使用独立 bootstrap endpoint；
   在 worker 中清理算子计划、SHMEM 引用和进程组，避免影响后续用例。
5. **定向验证。** 先 collect 新入口，再运行该用例及受影响的组件测试。新增入口改变覆盖或设备需求时，
   同步更新上表；不要通过放宽阈值或无条件 skip 掩盖失败。

Gate 用例参考现有 [launcher](torch/test_mega_gate.py) 的标记和 `_run_worker` 调用方式，
在对应 [worker](torch/_test_mega_gate.py) 中实现设备计算和断言后注册入口。
其他组件参考现有 [MoE launcher](torch/test_mega_moe.py) 和 [SHMEM launcher](torch/shmem/test_binding.py)。
新组件通过 [run_multicore_case](common/multicore/_case_launcher.py) 启动 worker；
`num_proc` 是进程数，`num_devices` 可声明比进程数更多的设备需求。

## 定位失败

CPU 单测失败时，先按 pytest 报告的文件、类和函数定位断言。确认使用的是预期源码及依赖环境，
检查 fixture/mock 是否隔离了环境和文件状态。ABI reader 的编译错误还需查看 G++ 输出。

NPU 用例失败时，按下面顺序定位。

### 先确认失败在哪一层

- **环境或加载失败**：检查是否激活了 CANN 和目标 payload，是否混用了源码及安装包，
  以及错误中的 Python/Torch/PTA/CANN ABI 信息。
- **一直显示 `waiting for devices`**：当前用例在等待设备锁；显示 `acquired devices` 后才开始 worker。
  默认 1200 秒超时包含锁等待。设备锁仅协调使用同一临时目录的本用户测试，不检测外部任务占用。
- **worker 非零退出或断言失败**：按失败节点找到各 rank 的 stderr/stdout，查看最先出现的 traceback、
  数值断言或设备错误。pytest 的 `CalledProcessError` 通常只是外层转报。

### 日志和输出位置

所有 NPU launcher 的 torchrun 日志位于启动目录下的 `logs/`，其结构为：

```text
logs/<worker-file>/<worker-case>/<run-id>/attempt_0/<rank>/stdout.log
logs/<worker-file>/<worker-case>/<run-id>/attempt_0/<rank>/stderr.log
```

`<worker-file>` 可能展开成源码绝对路径对应的多级子目录。可直接查找日志文件：

```bash
find logs -type f \( -name stdout.log -o -name stderr.log \) -print
```

`--junitxml=logs/npu.xml` 保存外层 pytest 结果。需要查看临时文件时，可在用例中使用 pytest 的
`tmp_path` 并在断言信息中打印路径；部分 SHMEM 用例的原生日志也保存在该目录中。

部分 MoE 用例还会保存结果 JSON、profiling 或 dump 文件。可选设置：

```bash
export HP_MEGA_MOE_EVIDENCE_DIR="$PWD/logs/moe-results"
```

该变量仅控制支持它的 MoE 用例结果目录；未设置时，这些输出通常位于 pytest 的 `tmp_path`。
归档日志存放在对应结果目录的 `worker_logs/` 下；每次运行使用不同结果目录，便于区分输出。

核对通过结果时需同时确认 pytest 与各 rank 均正常完成；计时 smoke 仅验证执行链路，不作为性能基准。

## 多框架制品回归

全量 wheel 在框架矩阵配置的每组环境分别安装同一个文件并核对 SHA256。
每组 CPU 从源码根目录运行完整 `tests/ut`；NPU 按上文复制完整 `tests/` 到源码外，使用安装态制品串行运行完整 `tests/torch`。
测试结果包括实际收集数量、退出码、JUnit 和 worker 日志。
默认单分支 wheel 另在实际构建环境完整回归，确认默认入口和功能保持可用。

### 预约测试设备与回放历史节点

在已分配的单机设备范围内，按空闲卡数启动一条命令。例如在仓外安装态测试目录执行以下命令，`SRC` 指向仓库根目录。

```bash
python "$SRC/tests/common/npu_run.py" -n 2 -- python -m pytest tests/torch/shmem -k test_binding_put_get -v
```

工具每 2 秒查询一次 `npu-smi info`，最多等待 300 秒。只选择健康且明确没有进程的卡，遵守已有的
`ASCEND_RT_VISIBLE_DEVICES` 物理卡号范围。锁定后再次确认，向子进程传入选中的卡号并保留命令退出码。
同一用户的工具实例使用本地文件锁，仍须遵守集群分配。等待超时返回 124，查询始终失败返回 125。
仅当日志明确显示命令未启动时才能按预约失败处理。超时限制只覆盖设备预约。

使用相同测试源码和筛选条件，对每个节点只保留一份最终 JUnit 记录。基线也可使用含 `node` 和 `status`
字段的制表符分隔文件。节点写成 pytest 路径，状态使用 `passed`、`failure`、`error` 或 `skipped`。

```bash
python "$SRC/tests/common/compare_outcomes.py" --baseline before.xml --candidate shard1.xml shard2.xml --out diff.tsv
```

缺失、状态变化和新增未通过项返回非零。重复或空集合拒绝比较。`review` 表示两端同为非通过状态，
需要继续核对日志、错误位置和原因。相同状态不保证数值或性能一致。仅收集节点或未启动的任务不能充当执行结果。
