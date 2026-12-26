# 变更影响与验证映射

按实际改变的行为选择检查，不把全表作为每次修改的必做清单。命令、卡数、标记和节点以[测试指南](../../tests/README.md#选择和执行用例)、当前 launcher 及 collect 输出为准。

| 影响 | 现有入口 | 需要证明 |
| --- | --- | --- |
| 组件数值与自动微分 | [组件 UT](../../tests/ut/modules/)、[设备 launcher](../../tests/torch/)、[参考实现](../../tests/common/multicore/) | 输出和相关梯度；按影响覆盖无梯度、重算、旧 ctx、参数重绑、空/尾输入和 stream |
| plan、descriptor、ABI 与调度 | [scheduler UT](../../tests/ut/scheduler/) 中的序列化、reader 与调度用例，以及相关组件设备入口 | 字段宽度、offset、单位、flags、版本、缓存隔离、队列边界、生产者信用和完成 |
| SHMEM、资源重建与通信 | [SHMEM UT](../../tests/ut/shmem/)、native CTest、[SHMEM 设备用例](../../tests/torch/shmem/) | Root 与设备归属、分配身份、post/quiet 所有权、可见性、stream 和 buffer 复用；失败可重试或终止范围 |
| 构建、依赖锁、patch 与加载 | [仓库检查](../../scripts/check_repository.py)、[独立构建检查](../../tests/ut/build/check_build.py)，按测试指南定位加载用例，并做实际构建/安装态验证 | 锁源、隔离 patch、架构与 ABI、缓存输入、制品身份及源码外加载 |
| 诊断采集与结果 | [诊断指南](../../docs/diagnostics.md)核对行为，[诊断设计的验证重点](../../docs/design/diagnostics_design.md#验证重点)确定范围；按测试指南定位相应 UT 和设备用例 | 按影响检查窗口、输出格式、采集范围和完成边界；支持的诊断模式复用正常执行机制。影响执行开销时按下文性能要求验证 |
| 性能调优与基准 | 按[测试指南](../../tests/README.md)定位相关基准，证据要求见[证据与结论](#证据与结论) | 验证完整工作量与可比计时条件，报告性能变化及波动 |
| 文档与指令 | [Markdownlint 配置](../../.markdownlint.jsonc)、相对链接与内容核对；指令行为变化再选代表性任务试用 | 指针可达、引用目的准确、任务阅读路径完整、正文一致；行为效果以实际试用为限，静态检查不证明开发质量改善 |

## 契约验证入口

对照[契约 C01–C13](../../sdk/docs/CONTRACT.md#契约索引与验收)选取下列入口。每行都需要区分自动检查、实际构建和设备证据。

| 条款 | 仓内入口 | 补充验证 |
| --- | --- | --- |
| C01、C11 | [SDK 边界](../../sdk/tests/test_boundaries.py)、[最小客户端](../../sdk/tests/test_isolation.py) | 改变相邻目录，比较计划和 SDK 摘要 |
| C02、C04 | [接口清单](../../sdk/tests/test_api_inventory.py)、[组件合选](../../sdk/tests/test_native_composition.py) | 能力声明正反例、作用域与闭包、跨模块继承、工厂返回对象和集合元素、交换组合顺序 |
| C03、C05、C06 | [独立工程](../../sdk/README.md#隔离验收)、[原生验证](../../sdk/tests/verify_native.sh) | 提取只读 SDK，比较仓内外同一组件的计划与可执行产物 |
| C07、C08、C12 | [构建检查](../../tests/ut/build/check_build.py)、[运行包导出](../../docs/build.md#导出可搬迁的运行包) | 全包、选编、裁剪未选输入、身份错配及仓外部署 |
| C09、C10 | [SDK 公开入口](../../sdk/tests/test_public_api.py)、[加载](../../tests/ut/test_native_loading.py)、[多框架验证](../../tests/torch/verify_matrix_delivery.py) | 固定旧客户端，在相同设备对照三种运行形态，核对单个 wheel 摘要 |
| C13 | [诊断生命周期](../../tests/ut/test_torch_mega_kernel_profiler.py)、[标准执行](../../tests/ut/test_diagnostics.py)、[设备诊断](../../tests/torch/test_mega_moe_profiling.py) | 无业务回调、关闭与开窗、等待失败重试、实际任务和梯度 |

## 选择与编写用例

选能发现实际回归的最轻路径，已有用例覆盖时复用或扩展。修复先确认失败能重现，纯重构检查原有行为，新增能力需要自己的参考和用例；不为可逆的低影响文字或格式调整编写样板测试。

命名、注释等低风险收尾优先检查 diff 并运行受影响的定向用例。已有证据仍覆盖当前执行路径、计划和制品时直接复用。变更可能影响执行开销，或本轮明确要求重新测量时，才复跑对应性能测试。

断言可观察行为及必要协议顺序，不机械固定内部调用次数、标签和布局；只有它们本身是必须保持的行为时才固定。替身用于隔离外部条件，CPU mock 不证明设备数值或通信完成。数值阈值来自数学与参考，不为通过测试而放宽。

## 新组件和跨层变化

新组件先定义其数学与资源合同，寻找可复用的测试 helper 和参考组织。相邻组件测试只能证明共享机制的一部分，不能代替新组件自己的前向、训练及设备验证。

新增设备测试沿用测试指南规定的 launcher 与 worker 分工。实际入口不存在时标为拟新增；不能把计划中的测试写成已运行。公开行为变化补相关用例和文档。

只改变队列顺序时验证任务覆盖与合法依赖；改变 task 粒度或数量时，还需验证事件计数、完整工作量和完成协议。缓存回归按[同一缓存内的变化范围](../rules/architecture.md#配置和计划缓存)选择用例。

## 执行边界

- 明确指定 `tests/ut` 或 `tests/torch`，避免无参数 pytest 混收 CPU 与 NPU。
- `tests/ut/build/check_build.py` 是独立入口，普通 pytest UT 不执行它；其调用条件见[构建检查规范](../../tests/ut/build/README.md#调用时机)。
- 已注册的 NPU 测试通过现有 launcher 执行，复用设备锁、超时和 Root/资源清理，不绕过 launcher 直接启动 worker。指南明确提供的独立回放按其入口执行，另行核对设备占用、超时及退出清理；回放结果只证明实际覆盖的场景。
- 安装态验证在源码外运行，核对实际导入位置与 payload；环境准备和制品身份见[构建指南](../../docs/build.md#安装与验证)。设备对象按目标架构构建，依赖与 patch 可复现；build 和临时诊断制品不提交到源码仓库。
- 修改检查或新增测试时核对真实收集、CI job 选择及失败传播。已注册 hook、CI 实际执行与合并必需检查分别取证。

## 证据与结论

交付时给出实际检查命令、结果和未验证部分，不要求局部修改填写完整证据表。涉及构建、迁移、设备或性能时，再记录足以复现的源码/依赖 revision、配置、制品身份和日志位置；设备测试核对相关 worker/rank 是否完整执行。

CPU、ABI、native 构建、NPU 数值/生命周期和性能各自报告。collect 只证明收集；skip、缺失结果或超时不证明通过；计时 smoke 不等于发布性能门槛。

性能对照使用相同输入、数值、完整工作量和计时条件，关闭打点并保留波动。输入、源码或制品变化后判断旧证据是否仍覆盖本次路径。仅运行无关测试不能支持修改正确；缺少设备或环境条件时，继续可独立完成的工作，明确剩余验证。

## SDK 和制品变更

- 用 `python -m pytest -q sdk/tests`、`python tests/ut/build/check_build.py` 核对声明、类型快照、全部组件子集和资源边界。
- 在仓外仅安装开发 SDK 构建示例，再在无开发 SDK 的干净环境安装运行包。执行 [SDK 验收](../../sdk/README.md#隔离验收)。
- 校验 stage、wheel 和 TAR 的文件摘要、导出、schema 和实际运行结果。正式发布额外验证默认多架构、框架矩阵及修复后的 wheel。
- 自动采集在无业务标签的标准图上验证关闭、启动失败、重试及退出。单组件设备测试见
  [Gate](../../tests/torch/verify_gate_delivery.py) 和 [MHC](../../tests/torch/_test_mega_mhc.py)。
  区分支持范围、基线同失败、新失败和未执行。单架构的验证不能代替另一架构。
