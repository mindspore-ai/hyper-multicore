# MoonEP 与 HotReplica 优化收益汇总

本文整理 DeepSeek V4.1 S4 上 MoonEP/HotReplica 负载均衡实验中已经观察到收益的方案，
并说明哪些结果适合继续使用，哪些结果仍需要复测。实验编号沿用实验仓库中的统一编号，
便于和完整的逐步日志交叉核对。代码逐项审计和补丁迁移结论见[代码修改清单](moonep_code_inventory.zh.md)。

## 实验来源与复核入口

实验数据来自共享工作区 `/home/jianzhnie/llmtuner/llm/hyper-MoonEP-Opt`，对应报告为
`docs/deepseek_v41_s4_moonep_128.zh.md`，统一编号图谱为
`docs/moonep_experiment_atlas.zh.md`。ME-124 至 ME-129 的复核包位于
`outputs/s4moon/reuse25/reuse-results.tar.gz`，SHA-256 为
`6689cfc70a10a09901c391746ef23ec8df42e8227193555ce8e9fe288fe7c1a5`。
复核包中的聚合表 `combined.csv` SHA-256 为
`00583328802252f209038e102e422e5a77ad099dce17262e9012bc49ea9acc85`，逐步表 `steps.csv`
SHA-256 为 `a348db7338f453dfebe7d14c4bea9e3676b1cfb598180b9693201f6748451499`。

`reuse25/README.txt` 固定了 16 机 × 8 卡、CANN 9.1.0、EP128、CP2、GBS256、6 步窗口和
第 4–6 步统计方法。`trace25` 和 `reuse25` 的旧实验构建以 HyperMulticore
`82db3ca31c3613daf03aaa14d4ea70c038473561` 为源快照，ME-126 的增量补丁保存在
`outputs/s4moon/reuse25/hit/delta.patch`。复核包包含补丁、wheel 校验、逐步摘要、放置表和
离线核验脚本，不包含节点身份和授权票据，也不会在离线核验时启动训练。

## 结论先行

- 真实路由的最高单组结果是 **ME-100 的 586.93 tokens/die/s**。
- 最稳妥的实验起点是设备 Push、pack101 紧凑放置、bf32 两级中继、选择性 W13 前移、
  峰值门槛 13、优化器提交后的固定老年代回收，以及每槽 432 个循环激活任务。
- 反向沿用紧邻重算的副本权重可以消除一次重复发布。ME-126 相对同批 ME-124 提升
  **0.26%**，但收益较小，建议和其他优化一起使用并继续观察。
- 650 tokens/die/s 尚未达到。ME-100 还需要把平均步时缩短约 5.417 秒，不能把历史的
  强制负载均衡结果当作 MoonEP 的真实路由结果。

## 实验范围和计时方法

| 项目 | 设置 |
| --- | --- |
| 模型 | DeepSeek V4.1 S4 |
| 集群 | 16 台节点，128 张 Ascend910，资源池自动分配 |
| 软件环境 | CANN 9.1，BF16，设备端 HotReplica 主线及 MoonEP 规划 |
| 数据 | `online_4k_full_x4.jsonl` 合成文本，序列长度 16384 |
| 并行 | GBS 256，EP 128，CP 2，HSDP 32，seed 42 |
| 运行窗口 | 每组 6 步，统计第 4 至第 6 步 |
| 吞吐 | 每卡统计窗口内 98,304 个 token，除以三步总时长，单位为 tokens/die/s |
| 精度信号 | 逐步 loss 和全局梯度范数的最大绝对差 |

这些是短程性能实验。精度列用于发现明显的数值回归，不代表长程收敛等价。不同资源池批次的
路由、主机抖动和运行时状态可能不同，跨批次比较只作方向参考。

## 已观察到收益的优化

下表把首轮收益和反序复测分开列出。百分比是对应实验表中候选相对对照的变化，不能把多行
百分比直接相加。

| 优化方向 | 实验对照 | 观测收益 | 结论 |
| --- | --- | ---: | --- |
| 设备端 HotReplica Push | ME-020 → ME-023 | +2.82% | 相同设备端基线下 Push 优于 Pull。ME-025 独立复测为 559.19，低于 ME-023 的 561.32，保留方向并继续用同批对照验证。 |
| pack101 紧凑热点放置 | ME-032 → ME-033；ME-037 → ME-038 | +3.32%；+0.55% | 两轮均为正，合并收益约 +1.94%。优先保留。 |
| bf32 两级中继 | ME-044 → ME-047；ME-050 → ME-049 | +3.54%；+0.64% | BF16 传输配合 FP32 分级累加，减轻热点来源卡的发送和归并压力。优先保留。 |
| 选择性 W13 前移 | ME-076 → ME-078；ME-080 → ME-079 | +1.07%；+0.75% | 仅在原属卡扇入至少 4 时前移 W13。不要同时前移 GateGrad，ME-077 为 -0.72%。 |
| W13 峰值门槛与固定回收 | ME-087 → ME-088；ME-091 → ME-092 | +2.56%；+0.46% | +0.39% 的合并值只来自固定 GC 下的 ME-089 → ME-088 和 ME-091 → ME-092。ME-087 → ME-088 还包含回收时机变化，单独列为 +2.56%。 |
| 每槽 432 个循环激活任务 | ME-093 → ME-096；ME-099 → ME-098 | +1.68%；+1.68% | 保留 512 行通信分块，只压缩激活任务队列。两轮方向一致，当前最值得保留。 |
| 路由和重算复用 | ME-018 → ME-019 | +3.98% | 设备规划主线中的同批复用有效。早期 ME-006 → ME-008 的 +9.90% 来自更宽的批次变化，不能作为单项增益。 |
| 反向副本权重复用 | ME-124 → ME-126 | +0.26% | 反向命中紧邻重算的同一副本权重，发布次数由每卡 2,880 降至 1,920。收益小但方向正确。 |
| 自适应四分块通信 | ME-096 → ME-100 | +0.08% | 仅有一轮正向测量，不能证明稳定收益。适合继续做有固定分块和同批对照的实验。 |

### 当前推荐的组合

在已有的设备端 HotReplica 基线之上，优先按以下顺序组合。组合后必须使用同一批资源跑对照，
避免把批次差异误认为叠加收益。

1. 设备 Push。
2. pack101 紧凑热点放置。
3. bf32 两级中继，传输保持 BF16，归并保持 FP32 累加。
4. 只对原属卡扇入至少 4 的热点专家前移 W13。
5. 原属卡副本峰值至少 13 时启用该调度，并将老年代回收放在优化器提交之后。
6. 每个副本槽使用 432 个循环激活任务，分发和合并保持 512 行粒度。
7. 反向优先复用紧邻重算的副本权重，只有在缓冲区、布局、代次和权重地址全部匹配时才复用。
8. 自适应四分块只作为可选实验开关，不作为已验证的固定默认值。

其中前 6 项是 S4 实验 runner 中的组合策略。它们不等同于当前 Python 公共 API 中的同名字段。
当前公共 API 的入口和约束以 [MegaMoE 调优配置](mega_moe.md#公开实验性调优配置)及
[HotReplica 指南](hot_replica.md)为准。

## 负收益或不稳定的方向

这些方向曾出现正数或减少通信量，但现有证据不足以推荐为默认优化。

| 方向 | 证据 | 处理 |
| --- | --- | --- |
| 异步梯度归并 | ME-073 首轮 +0.92%，ME-075 反序复测 -1.54% | 暂不合入默认调度，先拆分通信等待和归并尾部再测。 |
| fan107 接收倍率 | 首轮 +3.12%，ME-039 复测 -0.83% | 不使用固定 1.07 倍率替代 pack101。 |
| fit2048 跨机放置 | 跨机副本发送量减少 26.53%，吞吐 -0.48% | 通信量下降没有转化为端到端收益。 |
| 扇入至少 3 的 W13 前移 | ME-081 相对 ME-080 为 -0.96% | 保持扇入至少 4。 |
| 稀疏前向副本缓存 | ME-128 相对 ME-126 为 -0.58%，峰值显存增加约 3 GiB | 不采用。 |
| 1024 行分发与合并分块 | ME-129 相对 ME-126 为 -0.79%，同时关闭持久激活和选择性 W13 | 不能把更大分块当作优化。 |
| 只减少通信分块 | ME-061 相对对应基线下降 2.17% | 保持 512 行通信粒度，先压缩激活队列。 |

## 精度和资源观察

- ME-096 的最大绝对 loss 差为 0.0116，梯度范数差为 1.089。ME-100 相对 ME-096 的对应值为
  0.00734 和 0.718。它们来自 6 步窗口，不能替代长程训练验收。
- ME-126 的峰值分配为 50.019 GiB，与 ME-124 相同。ME-128 的峰值约 53.032 GiB，说明稀疏
  缓存的显存代价没有换来吞吐收益。
- ME-125 的配对打点显示前向和重算的副本矩阵计算峰均比约 1.048，权重发送裸等待很短，
  先消除重复发布比继续扩大缓存更有价值。
- 固定回收的打点中，ME-086 第 5 步前向准备为 3.899 秒，ME-090 降为 1.294 秒。这个结果
  支持主机回收时机是回退的重要因素，但不能证明所有历史回退都由 GC 单独造成。

## 与当前 HyperMultiCore 的关系

当前仓库已经包含 pack101 对应的紧凑副本规划、BF16 梯度分带、跨 peer 传输流复用、路由重放
和反向常驻命中。本 PR 还把 ME-126 中能映射到现有架构的反向权重复用接入当前 BF16
HotReplica 路径。检查点首次前向保存权重复用证明，重算时只有在绑定 token 仍驻留时才跳过
快照恢复。绑定 token 或 bank resident 状态不匹配会回到原有发布和快照恢复路径，确保并发
调用和参数更新不共享失效权重。

对应代码位于 `hot_replica/checkpoint.py`、`invocation.py`、BF16 `autograd.py`、`bank.py` 和
`pipeline.py`，单元契约覆盖在 `tests/ut/hot_replica/test_master_executor.py`。其余 pack101、
bf32、W13 门槛、432 任务和固定 GC 是 S4 实验 runner 中的内部调度策略，当前公共 API 没有
与这些内部名字一一对应的稳定字段。

- [MegaMoE 特性指南](mega_moe.md) 说明 `MegaMoeTuningOptions`、分发方向和分块配置。
- [HotReplica 指南](hot_replica.md) 说明 `HotReplicaPlanner`、`MoonEPPlanner`、重算和资源生命周期。
- [HotReplica 设计](design/hot_replica_design.md) 说明设备规划、权重传输和梯度归并协议。

S4 实验中的 pack101、bf32、W13 门槛、432 任务和固定 GC 是特定运行时构建中的内部调度策略，
本报告不会把它们写成对所有芯片和所有精度都有效的公共参数。使用其他设备、精度或路由负载时，
应重新做同批 6 步对照。

## 代码实现审计

下面按实验记录逐项核对当前 HyperMulticore 的实现。代码已经存在于目标仓库的优化，不重复复制到本 PR；
本 PR 只新增最后一行的副本权重复用，并把历史实现和实验结论关联起来。

| 实验方向 | 当前实现位置 | 状态 | 对应历史提交或说明 |
| --- | --- | --- | --- |
| 设备端 Push 与索引 Push | `hyper_multicore/modules/mega_moe/hot_replica/mx_adapter.py`、`hyper_multicore/modules/mega_moe/hot_replica/mx_prefetch.py`、`hyper_multicore/ops/common/mega_moe/indexed_replica_route.h` | 已在基线 | `d22b7eb`、`d1eb38e`、`76c84a9` |
| 紧凑副本规划、容量限制和迁移代价 | `hyper_multicore/modules/mega_moe/hot_replica/planner/receive.py`、`planner/hot_replica.py`、`planner/plan.py`、`csrc/prefix_search.h`、`csrc/replica_planner.cpp` | 已在基线 | `cf78b9c` 及后续 HotReplica 规划提交 |
| BF16 梯度分带、跨 peer 传输流复用和完成事件 | `hyper_multicore/modules/mega_moe/hot_replica/bf16/pipeline.py`、`hyper_multicore/modules/mega_moe/hot_replica/mx_gradient.py`、`bf16/resources.py`、`bf16/bank.py` | 已在基线 | 现有 BF16 HotReplica fused dW 协议，覆盖 V3–V5 的直达交换、按需视图和流复用语义 |
| 路由重放、重算一致性和反向常驻命中 | `hyper_multicore/modules/mega_moe/hot_replica/checkpoint.py`、`hyper_multicore/modules/mega_moe/invocation.py`、`bf16/pipeline.py` | 已在基线 | `db9cd68`、`2212d4d` 以及当前检查点协议 |
| MoonEP 的 FP32 概率梯度和索引顺序 | `hyper_multicore/modules/mega_moe/backends/mxfp8/replica_execution.py`、`hyper_multicore/modules/mega_moe/backends/mxfp8/vector_schedule.py`、相关 UT | 已在基线 | `20795e3`、`9285e8f` |
| 检查点重算复用已驻留的副本权重 | `hyper_multicore/modules/mega_moe/hot_replica/checkpoint.py`、`hyper_multicore/modules/mega_moe/invocation.py`、`hyper_multicore/modules/mega_moe/backends/bf16/autograd.py`、`hyper_multicore/modules/mega_moe/hot_replica/bf16/bank.py`、`hyper_multicore/modules/mega_moe/hot_replica/bf16/pipeline.py` | **本 PR 新增** | ME-124 → ME-126，实测吞吐提升 0.26%，峰值已分配显存不变 |
| W13 选择性前移、432 个循环任务和固定 GC | S4 实验 runner 的内部开关 | 暂不移植 | 当前公共 API 没有稳定字段，跨设备和跨负载没有足够复测证据 |
| V6 Engram 异步回传与 FSDP 归约重叠 | HyperParallel 的 Engram/FSDP 实现 | 不属于 HMC | HyperMulticore 没有对应的 Engram/FSDP 梯度所有权接口，不在本 PR 引入平行实现 |

因此，本 PR 的代码差异只有一套新的、带失配回退的副本权重复用路径。已在基线的代码仍通过现有
HotReplica/MegaMoE 接口提供，实验 runner 专用策略和 HyperParallel 专用 FSDP 代码保留在报告中作为
证据，不冒充 HyperMulticore 的公共能力。

## 复现实验清单

1. 固定模型、数据、seed、EP/CP/HSDP 拓扑和通信制品。
2. 每个候选保留完整 6 步日志，关闭额外打点后只用第 4 至第 6 步计算吞吐。
3. 候选和对照在同一资源池批次运行，记录每组的第 4 至第 6 步步时、loss、梯度范数和峰值显存。
4. 至少做一次反序复测。小于约 1% 的差异必须结合更多重复组判断，不能凭单组最高值定为默认。
5. 对路由复用和权重复用同时核对物理布局、权重版本、buffer 代次、stream 完成事件和梯度归并顺序。
6. 强制负载均衡只作为独立上限对照，不与真实路由 MoonEP 结果合并排名。
