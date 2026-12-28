# MoonEP 与 HotReplica 代码修改清单

本文把 DeepSeek V4.1 S4 实验目录中的代码补丁，与当前
HyperMultiCore 分支的实现逐项对应。实验报告记录了收益和精度信号，本文记录代码落点、
是否已经在当前分支提供，以及为什么没有把旧实验补丁直接复制进来。

## 审计范围

- 实验汇总入口为 [MoonEP 优化收益汇总](moonep_optimization_report.zh.md)。其中的
  原始实验链接指向实验仓库的 DeepSeek V4.1 S4 报告和实验图谱。
- 旧实验补丁位于实验仓库的 `outputs/s4moon/`，其中 `trace25` 的完整补丁基于
  HyperMultiCore `82db3ca31c3613daf03aaa14d4ea70c038473561`。
- 当前 PR 的基线是本分支提交 `cf657ab`。PR 新增的代码以当前 Python 和 BF16
  HotReplica 生命周期为落点，没有把旧版本目录整体复制进来。
- 128 卡复核包的来源、构建快照和 SHA-256 见 [MoonEP 优化收益汇总](moonep_optimization_report.zh.md) 的“实验来源与复核入口”一节。

## 总体结论

当前分支已经包含设备 Push、紧凑副本规划、BF16 梯度分带、路由重放、跨 peer 流复用和
反向常驻命中。PR 新增 ME-126 的反向权重复用授权，跳过同一检查点重算中已经驻留的副本权重，
并在绑定失配时回到原有发布路径。

实验 runner 中的 W13 选择性前移、432 个循环激活任务和固定 GC 依赖 S4 专用调度入口。
当前公共 API 没有可以表达这些策略的稳定字段，也没有跨设备和跨负载的复测证据，因此本文把
它们标为实验入口策略，保留证据和代码位置，不伪装成已经移植的公共能力。

## 按实验路径的代码对照

| 实验编号或范围 | 代码修改主题 | 当前分支落点 | PR 状态 | 处理说明 |
| --- | --- | --- | --- | --- |
| ME-001 至 ME-019 | 路由重放、设备规划复用和重算描述符一致性 | `modules/mega_moe/hot_replica/checkpoint.py`、`invocation.py`、`backends/*/execution.py` | 已在基线 | 复用路由和张量描述符的状态机已在当前 HotReplica 生命周期中使用。 |
| ME-020 至 ME-025 | MegaMoE Push、设备端副本索引和权重预取 | `modules/mega_moe/hot_replica/mx_adapter.py`、`mx_prefetch.py`、`ops/common/mega_moe/indexed_replica_route.h` | 已在基线 | Push 是当前设备端 HotReplica 的入口，旧版 `adapter.patch` 不再直接适用。 |
| ME-032 至 ME-038 | pack101 紧凑放置、接收容量和 K64 对齐 | `hot_replica/planner/receive.py`、`planner/hot_replica.py`、`planner/plan.py`、`csrc/prefix_search.h`、`csrc/replica_planner.cpp` | 已在基线 | 规划器已经维护容量、迁移代价、访问矩阵和紧凑借入宽度。 |
| ME-044 至 ME-050 | bf32 两级中继、BF16 传输和 FP32 梯度归并 | `hot_replica/bf16/pipeline.py`、`hot_replica/mx_gradient.py`、`hot_replica/bf16/resources.py`、`ops/common/mega_moe/replica_gradient_bands.h` | 已在基线 | 当前协议保留来源顺序、完成事件和 owner ACK 语义。 |
| ME-061 | 仅减少通信分块 | `backends/bf16/plan.py` 的通信分块解析 | 不采用 | 单独减少通信分块吞吐下降 2.17%，保留 512 行通信粒度作为 S4 实验结论。 |
| ME-073 至 ME-075 | 异步梯度归并 | `outputs/s4moon/relay` 和旧版 worker 内核补丁 | 不作为默认 | 首轮 +0.92%，反序复测 -1.54%，收益不稳定。当前分支保留可复用的 BF16 分带协议，不引入该默认调度。 |
| ME-076 至 ME-081 | 高扇入 W13 选择性前移 | S4 runner 的 W13 队列重排和 `wait25` 补丁 | 实验入口保留 | 扇入至少 4 的规则有两轮正收益，扇入至少 3 反而下降。公共 BF16 计划尚无稳定的专家级优先字段。 |
| ME-087 至 ME-092 | 原属卡峰值门槛和固定老年代回收 | S4 runner 的 `load25` 选择器和训练入口 | 实验入口保留 | 固定 GC 对主机准备间隔有帮助，但 GC 入口属于训练 runner，不属于算子协议。 |
| ME-093 至 ME-100 | 每槽 432 个循环激活任务和自适应四分块 | `path25` 的循环激活入口和通信分块实验补丁 | 实验入口保留 | 432 激活任务两轮方向一致。四分块只测一轮，不能作为稳定默认。 |
| trace25 `overlap` | BF16 W13 双缓冲和计算通信重叠 | 旧版 `replica_gradient_bands.h` 中的 `PipelineBf16Band` 补丁 | 未直接移植 | 旧实现绑定旧的内核缓冲布局。当前分带实现的 tile、事件和记录布局不同，强行复制会改变 ABI，需在当前内核上重新验证。 |
| trace25 `tuned` | 借入槽优先的 W13 任务重排 | 旧版 `backends/bf16/plan.py` 的 `_advance_guest_gradients` | 未直接移植 | 首轮 guest 为 +0.92%，复测为 +0.15%。任务序列依赖旧版 `input_position` 和尾部 6 个波次，当前计划没有同样的不变量。 |
| trace25 `sched` | 前向专家激活和 combine 交错 | 旧版 `backends/bf16/plan.py` 的 `_return_ready_experts` | 未直接移植 | 该补丁只对旧版 dense vector queue 的专家排列成立，当前计划的队列和依赖策略已变化。 |
| trace25 `lanes` | 运行时 row partition 校验 | 旧版 `backends/bf16/plan.py` 的 S4 形状特判 | 未直接移植 | 只是旧实验构建的形状检查，不能在公共 API 中硬编码 EP128、768 专家和 5120 hidden。 |
| ME-124 至 ME-126 | 前向、重算和反向的副本权重重复发布消除 | `checkpoint.py`、`invocation.py`、`backends/bf16/autograd.py`、`hot_replica/bf16/bank.py`、`hot_replica/bf16/pipeline.py` | **本 PR 新增** | 通过 route record 授权一次重算复用，检查 resident token 后跳过快照恢复和重复发布。 |
| ME-127 至 ME-129 | 稀疏副本缓存和 1024 行通信分块 | `reuse25/save`、`reuse25/wide1024n` | 不采用 | 稀疏缓存下降 0.58% 且增加约 3 GiB，1024 行分块下降 0.79%。 |

## 本 PR 的实际代码差异

### 检查点记录

`ReplayRecord.weight_reuse` 是一次性的复用证明。它和 route record 一起保存，避免把复用许可
做成跨调用的全局缓存状态。

### 前向保存和重算恢复

在 BF16 无 autograd 前向成功保存 guest 权重快照后，`autograd.py` 给当前 route record 写入
复用证明。重算恢复时，`invocation.py` 只标记该 route 绑定的 `ExpertWeightBinding`。

### 常驻检查和失配回退

`ReplicaPipeline.begin` 同时检查 resident token 和一次性复用标记。命中时不清除 bank、不恢复
快照，也不重新发布权重。标记在检查前消费，后续调用不能继承旧证明。token 不一致时继续执行
原有快照恢复和权重发布，并保留 `fused_backward_resident_hits` 统计。

### 可观测性和单元契约

新增 `fused_replay_weight_hits` 统计项。HotReplica master executor 单测覆盖一次反向常驻命中、
一次检查点重算命中、快照内容保持不变、权重代次递增和发布函数不被调用。

## 为什么没有把旧补丁整体复制进来

旧实验补丁有三个独立问题。

1. 很多补丁以 `82db3ca` 的目录和内核 ABI 为基准，当前分支已经重组为 `mx_*`、`bf16/resources.py`
   和新的 gradient band record。直接套用会产生冲突，或者绕过当前资源生命周期。
2. 形状特判只覆盖 S4 的 EP128、768 专家、hidden 5120 和 EOI 布局。公共实现需要保持其他
   EP、专家数、精度和动态 token 形状的语义，不能把实验常量写入默认路径。
3. 部分首轮收益没有反序复测支持。本文将它们作为可复现的实验候选保留在报告和补丁目录，
   只有 ME-126 的状态证明满足当前生命周期和失配回退要求，才进入默认代码。

## 复核结果

- 当前 PR 的 Python 代码通过 AST 解析和 `git diff --check`。
- 目标仓库检查脚本 `python3 scripts/check_repository.py` 通过。
- 新增和更新的 Markdown 通过 `markdownlint-cli2`。
- 当前工作环境没有 `torch`、`pytest` 和 Ascend NPU，无法在本机执行分布式单测或 128 卡
  训练。ME-126 的吞吐和精度数字来自实验仓库中 CANN 9.1 的 128 卡记录，详见实验报告和
  `outputs/s4moon/reuse25` 原始证据。
