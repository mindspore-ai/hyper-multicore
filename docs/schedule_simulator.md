# MegaMoE 跨机 EP 离线编排调优指南

当目标训练使用 EP32、EP64 等跨机专家并行时，单机八卡很难重现目标 EP 组的 Dispatch 到达次序和 Combine 等待。可以先在目标集群采集一次 MegaKernel profiling，在 CPU 上用同一批实测时长回放多种队列编排，再把少量候选带回集群复测。

HMC 负责重建队列、校验依赖、输出时间线和统计量。使用者或 LLM 负责提出候选、分析差异、决定复测方案。可对给定候选按配对耗时差分档，模拟器不会替使用者选择或部署策略。计算与通信模型见[离线编排模拟器设计](design/schedule_simulator_design.md)。

## 适用场景

| 需要回答的问题 | 建议做法 |
| --- | --- |
| 目标 EP 组的布局固定，路由均衡且可重复。调整队列顺序或 AIV 分工后，接收端何时能开算？ | 优先采集一个 rank 的一个稳定窗口，使用 [`--symmetric-ep`](#从一个-rank-模拟-ep-组) |
| 想保留各 rank 在采样中实际出现的负载、算力和通信差异 | 采集同一 EP 组同一窗口的全部 rank，使用 [`--joint-ep`](#完整-ep-组联合回放) |
| 只有部分 rank，或专家负载不具备轮转对称性 | 分析已采集的本地流水，不能据此还原缺失 rank 的完成时刻 |
| 单机已能复现目标规模，或候选间差值与训练波动接近 | 优先做实机 A/B 对照 |
| 改变 EP 规模、硬件、通信方向、精度、重算方式或任务图 | 在新配置下重新采样。EP8 的流水不能推算 EP32 的跨机开销 |

支持整专家 MXFP8 计算、索引 Push 或 Pull、显式队列和固定专家放置。[HotReplica 动态副本](#分析-hotreplica-负载)支持融合索引 Push 下的负载分析和完整 EP 组同图回放。Token Wave 和标记为 `recompute` 的独立重算调用均不生成模拟计划。反向内融合的输入重算仍随反向一起模拟。使用 fix-router 或 MoonEP 时仍需检查[对称条件](#从一个-rank-模拟-ep-组)，仅凭各 rank 收到的 token 总量相近无法确认逐专家流量对称。

## 分析 HotReplica 负载

对 MXFP8 整专家索引 Push，开启设备融合路由元数据和任务级 profiler 后，使用以下命令分析单份流水。

```bash
hmc-sim analyze --profile trace.json --output observed-replica
```

在 `observed-replica/observed.json` 的 `[].replica` 查看逐次调用的负载。多阶段时分别查看 `forward/` 和 `backward/`。仅携带分发表的旧采样见 `summary.json` 的 `unbound[].replica`。按 EP 组内 rank 顺序读取数组。前向、反向可使用同一份路由，统计输入负载时应只选一个阶段，例如加上 `--phase forward`。

| 字段 | 含义 |
| --- | --- |
| `home_rows_by_rank`、`received_rows_by_rank` | 按逻辑专家归属还原的各卡行数、按实际执行槽汇总的各卡行数 |
| `active_slots_by_rank`、`reserved_slots_per_rank` | 有副本映射的槽数、每卡预留槽数 |
| `peak_receive_rows`、`mean_receive_rows` | 单卡接收峰值、组内平均接收行数 |
| `max_receive_rows`、`bound_headroom_rows` | 有界配置的接收上限和扣除峰值后的余量，按行计，未做工作区对齐 |
| `placement_table_bytes` | 每份 int32 行数表和副本映射的字节数，仅含这两个张量的有效元素 |
| `min_receive_headroom_rows` | 工作区接收容量减去本次最重 rank 的接收行数 |
| `home_cross_node_rows`、`cross_node_rows`、`max_cross_node_peer_rows` | 按归属分发和实际分发的跨节点行数，以及实际最重的有向跨节点 rank 对的行数 |
| `queue_view` | 按副本映射和设备队列选择规则推导的视图。无扩展时为 `base`，有扩展时为 `empty`、`last` 或 `full` |
| `runtime_sha256` | 主机执行配置的摘要，包含可用的队列扩展。同一配置在不同调用中可能选择不同视图 |

单次调用的采样已含整个 EP 组的分发表。多卡采样时不要把相同调用的各卡统计再次相加。行数不含权重预取、梯度回传或发送等待，无法据此推算缺失 rank 的耗时。

### 固定本次副本分配，比较编排

把一个完整 EP 组的 `trace.json` 或 `trace.json.gz` 分 rank 存入 `ep-group/` 的子目录。每份采样均需携带执行计划及实际分发表。例如检查延后反向输入重算的量化任务能否缩短队列尾部。

```bash
printf 'defer: {early_replay_quant_experts: 0}\n' > schedule.yaml
hmc-sim simulate --joint-ep --profile ep-group --phase backward \
  --candidates schedule.yaml --output replay
```

- 按步、层、microbatch、阶段、chunk 和同一文件内同标签调用的出现次序配对。出现次序由本地调用编号递增确定。仅保留部分调用时，需保证各卡截取相同范围。可在相邻 `manifest.json` 的 `metadata` 填入 `job_id`、`recovery_attempt` 和按 EP 顺序排列的全局 rank 列表 `ep_members`。缺少这些信息时，调用方须保证作业、恢复轮次和成员一致。
- 在 `observed.json` 通过 `source` 和 `invocation_id` 找回原始记录。查看 `metrics.json` 的 `queues_changed`、逐窗 `delta_us` 和基准回放误差。部分窗口失败时，`summary.json` 列出 `valid_windows` 和 `rejected_windows`，`metrics.json` 保留通过窗口的时差。此类候选不计算跨窗中位数，不能导出。此时 `timing_scope=worker_queues`，截止到最后一个队列任务。权重预取、梯度回传和整步时间的变化不在估计范围内。动态布局不能使用对称或均衡外推。
- 工具用同一份副本表在候选配置中重新选择设备队列。原生调度改变任务、依赖或生效视图时，结果含拒绝原因。自动选择的 `balanced_indexed_push` 支持观测和基准回放，显式 preset 会改变自动选路，因此不导出该模式的候选。其他动态候选导出时用 `--base-preset` 指定与实测一致的分发方式、通信精度、分片、融合和接收系数。

### 改变接收系数，比较副本分配

对有 token 上限的 HotReplica，选取一个 rank 的原始采样文件。用 C++17 编译独立 CPU 工具，训练和导入 HMC 时无需编译此工具。以下命令在仓库根目录运行，输入为[接收系数候选](examples/schedule_simulator/placement.yaml)。

```bash
g++ -std=c++17 -O2 -Ihyper_multicore/ops/common scripts/native/replica_replay.cpp -o hmc-replica-replay
hmc-sim analyze --profile rank0.json --phase backward \
  --candidates docs/examples/schedule_simulator/placement.yaml \
  --replica-planner ./hmc-replica-replay --output placement
```

工具先复核原始系数下的每个副本位置及逐源逐槽行数。通过后，按候选系数重新计算默认槽数和容量。读 `summary.json` 的 `samples[].baseline` 和 `samples[].candidates`，差值为候选减实测基准。逐槽表写入 `placements.json.gz`，加 `--metrics-only` 可省略。结构试算仅接受 `device_route_receive_factor`，不支持 MoonEP。不会复用另一种分配的任务时长，也不生成调度 preset。

## EP32 调优示例

下面沿用一次 200B VLM 训练的规格，演示怎样从一份流水筛选反向编排。使用自己的同规格采样即可运行，数值会随硬件状态和路由变化。仓库提供[四组候选参数](examples/schedule_simulator/ep32.yaml)，不包含训练数据或原始 trace。

| 配置项 | 示例值 |
| --- | --- |
| 并行与路由 | EP32，fix-router，每个 rank 8 个路由专家 |
| MoE 输入 | 每卡 8192 行，H 3584，FFN 1792，256 个专家，TopK 8 |
| 通信 | 索引 Push，正向 X 为 MXFP8，反向 dY 和重算 X 为 BF16 |
| 重算与共享专家 | 路由输入及激活重算，融合共享专家 |
| 对照编排 S2 | 通信 AIV 分担 SwiGLU 梯度量化，提前处理 2 个专家的重算输入列量化 |

### 1. 采集目标 EP 组的一个窗口

完成预热后，选一个稳定 step、一个 MoE 层和一个 microbatch。以下片段展示如何在已有分布式层测试中只采集全局 rank 0。所有 rank 继续执行相同的业务通信。变量 `experts`、`x`、`ids`、`probs`、`dy` 和 `layer_kwargs` 均来自原测试，`layer_kwargs` 包含原有的专家权重及其他关键字参数。

```python
from contextlib import nullcontext
from pathlib import Path

import torch.distributed as dist
from hyper_multicore.diagnostics import profiler

record = dist.get_rank() == 0
session = profiler.profile(capture_mode="task_unfenced") if record else nullcontext()
with session as capture:
    y = experts(x, ids, probs, **layer_kwargs)
    y.backward(dy)

if record:
    output = Path("baseline/rank-0")
    output.mkdir(parents=True, exist_ok=True)
    capture.export_chrome_trace(output / "trace.json")
```

整网训练沿用原训练循环中的正反向与梯度累积，不额外调用反向。若已有任务级采集，直接使用包含目标调用的原始 trace。保留 step、layer 和 microbatch 标签。多进程分别写入独立目录。采集窗口和模式见[诊断指南](diagnostics.md#采集任务时间线)。

### 2. 核对采样与基准编排

使用与采集版本匹配的 HMC 环境。以下命令从仓库根目录运行，安装版也可用 `hmc-sim` 代替 `python -m hyper_multicore.schedule_simulator`。每次使用新的输出目录和预设文件名。示例使用 `trace.json`，已有 `trace.json.gz` 时直接替换文件名即可。

```bash
python -m hyper_multicore.schedule_simulator analyze \
    --profile baseline/rank-0/trace.json --output inspection
```

打开 `inspection/summary.json`，确认目标阶段有执行计划，检查 `phases.backward.target` 中的 EP、通信精度和重算配置，以及 `phases.backward.scheduler` 中的原编排。若目标调用出现在 `unbound` 中，先补齐计划。模拟时，选中的每次调用都需要对应的计划。采样文件包含其他调用时，用 `--phase backward` 和 `--invocation` 选择目标阶段及调用编号。

### 3. 在相同采样上模拟候选

```bash
python -m hyper_multicore.schedule_simulator simulate --symmetric-ep \
    --profile baseline/rank-0/trace.json \
    --candidates docs/examples/schedule_simulator/ep32.yaml --output comparison
```

示例中 S 表示通信 AIV 分担梯度量化，D 表示默认分工。数字是 `early_replay_quant_experts`，0 表示全部延后，8 表示提前处理全部 8 个本地专家。先看 `comparison/summary.json` 的 `phases.backward.candidates`，再对照同阶段的 `balanced`。默认 `median_delta_us` 为候选减基准，**负值表示候选更快**。

下表为同一规格各轮训练第 10 步、第 8 层、microbatch 0 的反向结果，单位 μs。只给模拟器 rank 0 的基准采样和候选配置。实测列来自后续核验，按各 rank 的 ReadyHandshake 结束对齐，取组内最晚完成时刻之差。

| 候选 | 保留本地 Combine 尾差 | 对称 EP 模拟 | 集群实测 |
| --- | ---: | ---: | ---: |
| S8 | −693 | −694 | −576 |
| D2 | −223 | +295 | +590 |
| D8 | −1441 | −1437 | −1104 |
| D0 | −1441 | −1437 | −1075 |

先核对基准回放。本例 `comparison/backward/metrics.json` 的 `candidates.baseline.samples[0].end_error_us` 约为 −220 μs，表示基准模拟比采样 rank 的实测跨度短 220 μs。候选差值要用同一模型下的两次模拟相减，不能把这项偏差直接扣在候选上。

D2 的两种模拟给出相反方向。打开 `comparison/backward/comparison.html`，结合各候选 `samples[0]` 的 `combine_ready_us`、`cube_end_us` 和 `end_us` 查看原因。在对称模拟中，D2 的 Combine 接收就绪时刻从 10.907 ms 提前到 9.468 ms，最后一个 Cube 任务却从 10.601 ms 推迟到 11.532 ms，内核总跨度增加了 295 μs。仅看通信提前量会漏掉这项代价。

D0 和 D8 的模拟结果持平。示例选择关闭提前列量化的 D0 做复测。两者在该步的实测差仅 29 μs，同配置三步复测的绝对差中位数为 138 μs，无法据此判定两者的稳定排序。这四个候选只调整反向，正向模拟差值均为零。该例只衡量内核时序，不能换算成整网 MFU 收益。

### 4. 导出预设并在集群复测

假设原训练的自定义预设为 `baseline.yaml`。若使用内置 `aiv_bound`，省略 `--base-preset baseline.yaml`。

```bash
python -m hyper_multicore.schedule_simulator export \
    --input comparison --candidate D0 --base-preset baseline.yaml --output trial.yaml
```

将 `trial.yaml` 放在所有 EP 成员可读的路径，并在创建执行器时替换原预设。

```python
from hyper_multicore import MegaMoeExperts

trial_options = {**options, "preset": "/shared/trial.yaml"}
experts = MegaMoeExperts(**trial_options)
```

1. 核对原预设和导出文件的差异，保持模型、通信、重算和数值配置不变。Python 显式配置优先，避免原先传入的调度字段覆盖候选。预设按路径缓存，更新内容后换用新路径或重启进程。
2. 让所有 EP 成员使用同一份预设。复测时先确认实际队列生效，按原训练的精度验收方式核对输出和梯度。
3. 在相同模型、路由和采样条件下比较多个稳定窗口。先比较每个窗口的组内最晚完成时间，再取配对差值的中位数。若只有单 rank 采样，单独报告本卡结果。整网性能以训练日志为准。

## 输入与通信配置

`--profile` 可以是单个文件或递归包含 `trace.json`、`trace.json.gz` 的目录。用 `--phase backward` 或 `--invocation 3` 限定范围。同一目录用同一模型、固定 EP 组和相同的 rank 覆盖。多次调用应有可区分的 step、layer 和 microbatch 标签。若同时包含正反向，工具分别模拟两个阶段，导出时合并已验证的参数。使用 `analyze` 后，从 `summary.json` 的 `phases.<phase>.scheduler` 查看当前调度配置。

### 通信方向与精度

模拟器复用训练侧构图、输入重算融合和反向队列生成逻辑。采样计划中的 `dispatch_mode`、`forward_dispatch_dtype`、`backward_dispatch_dtype` 和 `input_replay_dtype` 分别决定通信方向、正向 X、反向 dY 和重算 X 的传输格式。三条路径按实际生效的 BF16 或 MXFP8 配置回放。只有启用输入重算时才会生成重算 Dispatch。

| 路径 | Push | Pull |
| --- | --- | --- |
| Dispatch 和重算 Dispatch | 源 rank 发起 PUT，向接收 rank 发布计数 | 接收 rank 发起 GET，在本地完成计数，空分片也保留一次计数 |
| Combine | 按接收分片发起返回 PUT | 与 Push 相同 |
| 路由行数 | Dispatch 按目的端，Combine 按来源端，组内检查收发一致 | 两者都按来源端，检查本 rank 的两份行数相等 |

使用相同的模拟命令即可。候选只调整编排，不能拿 Push 的实测时长估算 Pull，也不能把 BF16 流水按字节比例缩放成 MXFP8。切换方向、精度或重算配置后应采集对应的流水。导出只覆盖 scheduler，训练侧仍需使用与采样匹配的基础 preset 和初始化参数。

旧版 Pull trace 可能没有内嵌执行计划。可使用 `--sample PLAN TRACE` 提供与该次调用匹配的计划，缺少分片行数时仅可进行不依赖行数的回放。单 rank 对称推演需要带计划和路由行数的采样。

## 从一个 rank 模拟 EP 组

使用 `--symmetric-ep` 同时生成两份结果。主目录按对称 EP 组传播事件，`balanced/` 保留采样中的 Combine 尾差。两者都用同一份采样分别回放原编排和候选，均不引入候选的实测时间。多阶段时，两个目录位于各自的 `forward/` 或 `backward/` 下。可在 `summary.json` 中对照同一阶段的 `candidates` 和 `balanced`。这两种假设不代表耗时上下界。

适用条件如下。

- 单个 EP rank 的索引 Push 或 Pull 流水，包含原生执行计划、分片信息及逐专家 Dispatch 和 Combine 行数。EP 规模取自采样。不能用 EP8 流水外推 EP32 的传输成本。
- 各 rank 使用相同编排、相同通信分片配置、相同专家布局，按相对 peer 轮转后流量一致。例如每个源 rank 向各专家发送相同的行数。Push 模式下若采样 rank 为 r，发往 r+d 的逐专家行数必须等于收到的 r−d 的对应行数，rank 按 EP 大小取模。Pull 模式只观察到本卡的接收行，按来源端相对位置旋转到其他卡，无法从单卡验证对端实际分布。单份采样无法确认其余 rank 的实际负载，平均负载相同也不能保证此条件成立。
- 对称模型假设各 rank 同时进入，复用采样时的计算、通信服务时间和队列发射间隔。它不能恢复实际慢卡、节点间速率差或网络变化。需要评估这些影响时，提供同一窗口的完整实测 EP 组并使用 `--joint-ep`。

HMC 按原生调度器重建各 rank 的队列，按通信阶段、相对 peer、专家槽位及分片匹配任务，校验成对 PUT 的物理载荷。Dispatch、输入重算 Dispatch 和 Combine 按计数释放接收端依赖。Combine 不再附加原先的发送到消费间隔。依赖改变可能改变就绪队列实际选择任务的顺序。

默认的 `--symmetric-ep` 会核对各卡队列、依赖、阈值和分片计数。满足轮转等价条件时只执行一份等价队列。若候选保持各核通信任务顺序，可复用已验证的轮转关系。无法折叠的队列走全组回放。路由、物理载荷或任务图不兼容时拒绝推演。用 `--symmetric-ep full` 强制逐卡构图和执行，适合检查等价性或查看全组流水。

`metrics.json` 中 `clock` 标记 `symmetric_folded` 或 `symmetric_full`。`samples` 的任务统计和回放误差对应输入 rank，`ep_ends_us` 按组内 rank 列出模拟完成时刻，`windows.end_us` 取其中最大值。对称模式下 `windows.last_ep_ranks` 列出同时最晚完成的组内编号，`rank` 和 `reference_rank` 置空，无法从单卡推断其他卡的全局编号。折叠时 Perfetto 只输出代表 rank，全组执行时输出第一个窗口的所有虚拟 rank。对称模式与 `--balanced`、`--joint-ep` 分开使用。

## 单 rank 的通信假设

`--balanced` 适用于同一 EP 组成员编排一致、同一专家槽位负载相近、专家放置稳定的索引 Push。Pull 的 GET 在本地完成，`--balanced` 沿用本地 GET 时序与 Combine 采样尾差，无需推断 Dispatch 到达。单份文件无法验证其他 rank 是否满足假设。只在已知训练条件满足时使用，例如固定均衡路由。输出时间属于采样 rank，无法估计其他机器的入场抖动或最慢卡时间。

- Push 的 Dispatch 与重算 Dispatch 分开处理。将本 rank 发往各目的端的同一专家槽位、同一分片的完成时间，作为不同源 rank 向本地发送的代理。按真实事件阈值累积计数，空分片仍由首分片代发。编排改变后，接收侧就绪时间随发送时刻重新计算。Combine 沿用本地最后一次发送加采样尾差的估计。
- 所有队列任务沿用实测时长。模拟不会按 EP 大小复制任务或叠加额外传输耗时。相同模型但执行图改变的配置需要重新采样。
- `metrics.json` 的 `inferred_dispatch_us` 给出推演的接收事件释放时间。事件表与模拟 trace 用 `inferred_trigger` 标记折算后的触发事件，事件表的 `trigger` 保留原始目标。最后提供计数的任务代表本地代理，不能据此认定实际慢卡。
- 省略该选项时，单 rank Push 按原采样消费者估计接收边界。提供完整 EP 组时默认切换到联合模拟。均衡推演与联合模拟互斥。

## 调整现有预设

[候选文件](examples/schedule_simulator/candidates.yaml) 中每一个名字对应一组 `tuning_options.scheduler` 改动。省略的字段沿用采样配置。`{}` 保持采样队列，`baseline` 和 `observed` 是保留名称。

```yaml
original: {}
early_columns:
  early_replay_quant_experts: 4
no_borrow:
  backward:
    vector:
      comm_aiv_work_sharing: default
```

- `early_columns` 将前四个本地专家的重算输入列量化排入主队列，仅适用于启用输入重算和路由优先级的反向路径。
- `no_borrow` 关闭反向通信 AIV 分担的 SwiGLU 梯度计算。原生 `swiglu_grad_quant` 策略自行确定迁移量。
- 可调整原生 `queue_ready_lookahead` 和 `priority`。指定 `priority.shared` 时完整替换共享专家的阶段映射，`{}` 取消共享优先级。原生调度语义见 [MegaMoE](mega_moe.md#执行预设)。

离线工具在 CPU 上调用原生 MXFP8 建图和调度逻辑。对非空候选先核对采样时的队列、任务和事件，再对同一批采样窗口重放候选队列。调整导致任务或事件改变时需要重新采样。旧流水缺少部分几何信息时，工具按历史配置尝试重建，校验失败时只能查看原始统计和基准回放。按单阶段模拟时仅验证该阶段。准备上机的候选建议同时采集正反向。

批量模拟可用 `--metrics-only` 跳过 HTML、Perfetto 和事件表。可通过 `--reference 名称` 指定实验对照，各样本和窗口的差值均相对指定对照，任务迁移数仍相对采样队列。

选择候选后使用 `export`。也可以在 `simulate` 时显式指定 `--export early_columns`，直接在结果目录生成 `preset.yaml`。默认以 `aiv_bound` 为基础，自定义预设需传入 `--base-preset`。

## 读取结果

- `summary.json` 汇总采样窗口数、目标规格、策略字段、各窗口最晚完成时间的中位数和配对差值中位数。差值为候选减指定对照（默认 `baseline`），单位 μs。候选按输入顺序列出。非法候选带有错误信息，不能导出。
- `observed.json` 逐样本列出实测跨度、资源组占用、内部空档和各阶段区间并集长度。`metrics.json` 逐方案列出每个窗口与每个 rank 的模拟值、任务迁移数和回放误差。实测跨度从第一个记录开始到最后一个记录结束。
- `run-*.json.gz` 可用 Perfetto 打开。联合模拟导出第一个窗口全组的 Cube、AIV0、AIV1，每个 EP rank 一个进程，时间已按组内时钟偏移。`peer` 对 PUT 表示接收端，对 GET 表示读取来源。GET 在发起端完成计数。`credits` 为发布数量，`payloads` 为参与搬运的对端和字节数，`last_remote_credit` 记录触发等待结束的远端 rank 和任务 ID。独立回放导出第一份样本。
- `comparison.html` 和 `events.json.gz` 展示第一份样本的全核时序。多个阶段的文件分别写入 `forward/` 和 `backward/`。事件表包含 `tasks`、队列内相邻任务间的 `idle`、队列外的 `fixed`、`events` 计数阈值。模拟记录额外提供事件释放时刻和最后一份计数来源，远端来源表示为组内 rank 与任务 ID，本地来源为任务 ID，固定边界为 null。空档不附带原因判断。
- 老版本单独的流水可用 `analyze` 读取调用跨度与事件次数，见 `summary.json` 的 `unbound`。模拟需要同时提供旧的 `--sample PLAN TRACE`，可多次追加。缺少执行计划、丢记录或任务归属不匹配时不生成候选模拟。

### 追踪队列关键路径与等待

先在 `comparison.html` 展开某个方案的“队列关键路径”和“最后计数来源”。例如想知道提前生产者能否缩短尾部，可在路径上找到消费任务，再查看生产任务关联的等待区间。修改队列后重新比较组内结束时刻。最后完成的 rank 和约束链都可能改变。

`metrics.json` 的 `candidates.<名称>` 包含以下结果，时间单位均为 μs。

| 字段 | 范围和含义 |
| --- | --- |
| `windows[].queue_path` | 每窗的一条模拟队列关键路径。包含终点 rank 和任务、组内结束时间、路径任务数、跨 rank 边数、路径上任务的执行时间之和。队列外的尾部不计入该路径，结束时刻可能早于内核结束 |
| `samples[].wait_breakdown_us` | 各卡工作核的累计等待。按下一项任务的最后依赖分为本地事件 `local`、远端事件 `remote`、固定释放边界 `fixed`，另列释放到重新扫描的 `rescan`。四项之和与 `worker_wait_us` 的合计一致 |
| `analysis` | 首窗的 `queue-*.json.gz` 文件名。联合回放含完整 EP 组，独立回放和对称折叠只展示采样 rank，完整对称展开显示虚拟 rank。启用 `--metrics-only` 时仅保留上述统计 |

解压 `analysis` 指向的文件。所有记录来自模拟，按组内时钟计时，使用 EP rank，旧计划缺少 EP 编号时使用采样 rank。通过 `(rank, task)` 关联任务。

- `critical_path` 按执行顺序列出任务。每项的 `edge` 表示本核入口、同核前序任务、最后依赖事件或固定边界。并列时展示其中一条路径。
- `waits` 记录核开始等待、最后依赖释放、任务启动的时刻，以及事件编号、阈值、最后计数来源和贡献。固定边界的来源为 `null`。轮询期间可能有多个任务转为就绪，记录只解释本次选中的任务。
- `producer_impacts` 按最后计数来源汇总有等待的消费任务数和核数。`worker_us` 为各核依赖等待的和，`union_us` 为等待区间并集长度。二者均排除重扫时间。多个生产者可能共同满足同一事件，不能把等待直接当成提前单个生产者的收益。
- `workers[].lanes` 记录物理核、任务数、服务时长和扣除发射间隔后的空档 `idle_us`。空档采用组时钟，截止到本 rank 的队列结束，可能含依赖等待。迁移任务还需满足核类型、队列和事件约束。
- 查看 `metrics.json` 中各样本的 `idle_workers`。原队列为空时，`entry_us` 给出采到的入口下界，缺失为 null。`ready_us` 使用同类活跃核首次可用时间的中位数，并受入口下界约束。`samples` 和 `ready_range_us` 给出参考核数和取值范围。`activated` 表示当前编排是否给该核分配了任务。

在 Perfetto 的任务参数中，`worker_ready_us` 为核首次可用时刻，`release_us` 为最后依赖释放时刻，`window_open_us` 为窗口首次允许扫描该槽的时刻。从核可用且依赖已满足到启动，分列窗口尚未开放的 `outside_window_us`、窗口内同核执行其他任务的 `ready_busy_us`，以及剩余的 `other_ready_us`。剩余时间可能含发射间隔或重扫。多个任务的就绪区间可重叠，不能与核等待累加。

例如，用 Python 查询实测 Cube 有任务执行、同时 AIV1 没有队列任务执行的区间。所有区间均相对于本 rank 入口，采用左闭右开表示。

```python
from hyper_multicore.modules.mega_moe.simulation.profile import read_json
from hyper_multicore.diagnostics.simulator.metrics import difference

events = read_json("inspection/backward/events.json.gz")["observed"]
def spans(group):
    return [(t["start"], t["end"]) for t in events["tasks"] if t["group"] == group]

print(difference(spans("Cube"), spans("AIV1")))
```

## 资源与通信时间

`resources` 中的 `mean_active_us` 为同类工作核的平均任务执行时间，`last_us` 为最后一个队列任务的结束时刻。`internal_gap_us` 统计内部空档，排除启动和尾部。固定前后处理单列在事件表中。

`communication` 合并 Dispatch、重算 Dispatch 和 Combine 任务覆盖的时间区间，包含本地搬运、空任务和任务内等待。`overlap_cube_us` 与 `outside_cube_us` 分别统计有任意 Cube 队列任务执行和没有 Cube 队列任务执行的时间。两者之和为 `active_us`。该差集不能直接解释为关键路径阻塞时间。有传输描述和路由行数时，均衡推演和联合模拟还会按实际远端载荷输出 `transport`，按阶段记录首尾时间与有效吞吐。

## EP 通信流水

每个采样窗口独立运行。完整实测组保留该窗口各 rank 的计算耗时、路由负载和按握手对齐的入口偏移。单 rank 对称推演只拥有采样卡的时长和负载。两者都无法预测下一次训练中哪个 rank 会变慢。相同候选在各窗口复用同一份编排，服务耗时与到达次序可不同。

| 指标 | 读法 |
| --- | --- |
| `windows[].clock` | `ready_handshake` 按握手结束对齐，`equal_start` 假设同步进入，`local` 为逐卡独立回放 |
| `measured_finish_us` | 输入采样中最晚的完成时间。对称推演时只有一个实测 rank |
| `fixed_service_finish_us` | 保持每个任务原耗时，仅重排队列与传播事件后的最晚完成时间 |
| `end_us` | 模拟窗口的最晚完成时间，对称推演时取虚拟 EP 组最大值 |
| `samples[].transport` | 各发起 rank 每阶段的远端载荷和任务数。`measured` 和 `simulated` 分列实测和模拟的有效吞吐、活跃时间及平均并发数 |
| `calibrated_tasks` 和 `adjusted_tasks` | 能估算并发影响的任务数和实际修改耗时的任务数 |

对称模式复用采样的服务时间。完整实测组在具备握手、节点标识、载荷和足够样本时可以修正传输并发变化。详见[传输耗时与并发修正](design/schedule_simulator_design.md#传输耗时与并发修正)。

## 模拟边界

### 完整 EP 组联合回放

如需检查节点差异或慢卡尾部，将同一 EP 组各成员的 `trace.json` 或 `trace.json.gz` 分目录存入 `ep-group/`。每个窗口必须覆盖全部组内 rank，勿混入其他 EP 组。

```bash
python -m hyper_multicore.schedule_simulator simulate --joint-ep \
    --profile ep-group --candidates docs/examples/schedule_simulator/ep32.yaml \
    --output joint-comparison
```

完整实测 EP 组使用组内 rank 和分片索引跨卡传递 PUT 的计数，GET 在本卡释放依赖，按专家校验行数。部分 rank 仅模拟本地队列，按首个消费者估计接收边界，可能含等待。此时无法计算缺失 rank 的尾部。用 `--joint-ep` 强制检查完整性，或 `--no-joint-ep` 指定独立回放。

按实际生产任务的模拟完成时间释放远端计数。完整组按 ReadyHandshake 结束时刻对齐各 rank 的相对时钟，全部未采到握手时假设同时进入，仅部分 rank 有握手记录时拒绝联合模拟。该假设无法还原跨机绝对时钟。联合模拟时 `windows` 以 `entry_us + end_us` 最晚的 rank 为准。样本中的任务时刻仍相对本 rank 的内核入口。`combine_end_us` 表示本地发送结束，`combine_ready_us` 表示接收端满足依赖。

### 回放误差与依赖

`metrics.json` 中的 `candidates.baseline.samples` 提供任务起点绝对误差 `start_p90_us`、核均内部空档误差 `gap_error_us` 和总耗时误差 `end_error_us`。后两项均为模拟减实测。各方案的 `stage_end_us`、`internal_gap_us` 用于定位时序变化。基准回放误差与候选收益预测误差要分开计算，候选的实测数据仅用于独立核验。

队列外的 PrepareReplayX 和共享 QuantXRow 由快照声明就绪事件，按各生产核完成时间释放。TokenUnpermute 同时等待本核队列和 Combine 接收结束。支持带任务编号的详细打点名。缺失生产者、采样丢失和事件计数不一致会报错。

## 接入新的编排

训练已经支持的编排优先走上面的 YAML 流程。开发阶段想验证一种新的任务排布，可以在 Python 中给 `simulate` 传入 `queue_builder`。以下示例只修改 AIV 主队列的就绪窗口，沿用原始任务、事件和通信分组。

```python
from pathlib import Path
from hyper_multicore.modules.mega_moe.simulation.batch import simulate
from hyper_multicore.modules.mega_moe.simulation.profile import load_profile


def place(plan, options):
    for queue in plan["queues"]:
        if queue["kind"] == "aiv":
            queue["queue_ready_lookahead"] = options["depth"]
    return plan["queues"]


samples, _ = load_profile(Path("baseline/rank-0/trace.json"), phase="backward")
result = simulate(samples, {"trial": {"depth": 4}}, symmetric_ep="auto", queue_builder=place)
print(result["candidates"]["trial"])
```

模拟前先用训练构图器重建采样编排，核对原始队列、任务、事件和已记录的传输分组。每个非空候选调用同一个构造函数，输入是该 rank 的独立计划副本和候选参数。函数只返回队列。相同计划和共享专家行数会复用构造结果，函数应只依赖这两个输入参数。空候选始终沿用采样编排。

- 保留物理 worker 列表、任务集合、执行核类型以及每个核上通信任务的相对次序和归属。主队列、候选队列和 FIFO 的边界必须自洽。构造函数可抛出 `ValueError` 说明不支持的组合。
- 对称 EP 模式会逐 rank 调用自定义构造函数。所有队列满足旋转等价才允许折叠，否则在完整 EP 时钟上执行。
- 自定义结果带有 `custom_queues` 标记，仅用于离线模拟。要把策略用于训练，须将其接入原生构图器和 preset，再通过原生路径验证和导出。新增算子、改变事件图或物理传输分组后需要重新采样。

组件适配边界和回归检查见[扩展与验证](design/schedule_simulator_design.md#扩展与验证)。

## 用独立采集核验候选

实验入口只处理已绑定副本表的完整 EP 组，一次处理一个方向。同一作业内将各轮输出放在独立目录。显式反向策略示例使用[候选文件](examples/schedule_simulator/holdout.yaml)。先用 A 生成预测并留存文件摘要，之后才读取复跑 A′ 和候选 B。自动调度用仅含 `control: {}` 的 YAML 单独回放，避免用显式执行器替代自动路径。

```bash
validator=hyper_multicore.modules.mega_moe.simulation.validation
python -m "$validator" freeze --profile captures/A --phase backward \
    --candidates docs/examples/schedule_simulator/holdout.yaml --output frozen.json
sha256sum frozen.json > frozen.sha256

sha256sum -c frozen.sha256
python -m "$validator" compare --frozen frozen.json --repeat captures/A2 \
    --candidate captures/B --name defer --output comparison.json
```

- 校验窗口、全局 rank、计算几何、任务、事件、传输分组、逐源路由计数、副本映射和时钟方式。复跑必须匹配原物理队列，候选必须匹配预测队列。调度旋钮 `early_replay_quant_experts` 同时出现在目标描述中，按队列策略处理。相同生效队列在同一窗口内只模拟一次。
- 使用者另行核对构建、设备、输入及数值结果。逐专家计数相同不能证明每个 token 的路由顺序或输出逐位相同。记录缺失、执行计划变化或队列不符的窗口不能用于收益比较。
- `finish_us` 是组内最晚队列任务的完成时刻，`delta_us` 是同一情景下候选减基线，正数表示变慢。将它与实测差 `observed_delta_us` 对照。单次重复差 `repeat_gap_us` 只描述这两次观测的差异，不能由此估算显著性。任务队列以外的工作和整网 MFU 需要另测。

| 情景 | 相对固定耗时回放所做的变化 |
| --- | --- |
| `fixed` | 保留观测服务时长与入场偏移，按 10 微秒重扫 |
| `traffic` | 仅在组时钟对齐且存在同类样本时使用原传输并发修正，另记曲线数和调整任务数 |
| `link` | 显式输入链路参数时，按载荷限制发送任务吞吐，并延迟远端计数到达 |
| `equal_entry` | 对有握手的窗口移除 rank 入场差 |
| `poll_0`、`poll_20` | 分别设为立即唤醒和 20 微秒重扫 |
| `overlap_plus`、`overlap_minus` | 按计算任务与本 rank 发起的远端传输重叠占比变化，分别施加正负 10% 的一阶扰动 |

重叠占比按远端任务区间并集计算。占比增加 0.2 时，两档分别改变该任务服务时间 +2% 和 −2%，基线不变。这两档用于敏感性实验，不代表真实争用系数。若结论随假设变化，保留原始观测并增加独立复测。

### 比较给定候选的稳定性

以下示例假设额外信号延迟 2 μs、单发起任务吞吐上限 50 GB/s、分辨率 10 μs。数值仅用于演示，实际比较前根据独立测量设定。可以只指定其中一个链路参数。省略两者时沿用原有情景。

```bash
validator=hyper_multicore.modules.mega_moe.simulation.validation
python -m "$validator" freeze --profile captures/A --phase backward \
    --candidates docs/examples/schedule_simulator/holdout.yaml \
    --latency-us 2 --bandwidth-gb-s 50 --output link.json
python -m "$validator" assess --frozen link.json --resolution-us 10 --output tiers.json
```

- 先在各窗口内计算候选减基线，再按情景取中位数。按 `fixed` 中位差从小到大排列，以每档第一个差值为锚点，相差不超过分辨率的同档。所有窗口物理队列都相同的候选保留在同一项的 `names`。
- `speedup` 取各窗口基线耗时除以候选耗时再减一的中位数。`speedup_range` 取完整覆盖情景下该统计量的最小值和最大值。缺失窗口的情景记在 `incomplete_scenarios`。部分情景可能给出相同预测，`faster`、`slower` 和 `unresolved` 仅统计情景数，不能解释为概率。
- 结合 `clocks`、`transfer_curves` 和 `critical_path_changes` 检查对齐依据、校准覆盖和关键路径变化。更换最后完成任务可能改变收益方向。没有并发曲线时 `traffic` 沿用固定耗时，不能用于独立验证。

## 回放 MegaMHC 前向

A5 的 MegaMHC 前向使用静态轮转队列。使用包含一次完整前向调用的任务级 Chrome trace，允许同文件包含反向。输入形状、分块、缓存选项和构建需由采集侧记录。示例使用相同输入和缓存模式下独立采集的两个分块，`--target` 的两个参数分别是每块 token 数与 Cube 核数。

```bash
python -m hyper_multicore.modules.mega_mhc.simulation \
    --tokens 256 --hidden 512 \
    --sample 32 tile-32.json --sample 64 tile-64.json \
    --target 64 32 --target 32 16 --target 128 32 --output mhc.json
```

回放从首条任务或等待记录算至最后一次事件发布。使用生产构图器的任务、物理核、依赖阈值和信号，保留编号为 0 的屏障。设备按整数微秒严格大于 50 或 150 的条件刷新依赖，默认采用 AIC 51 微秒、AIV 151 微秒的理想轮询周期。用 `--poll-us 0` 观察立即唤醒的影响。实测服务时间包含任务到事件发布的间隔。输出保留每项模拟时间、关键路径、生产者和等待。

`lineage` 按相交的 token 行记录每个目标任务来自哪些源任务。修改分块后重新构建图和事件。仅复用相同有效分块、阶段和位置的实测服务时间中位数。缺少目标分块或物理核入场记录时只输出结构和缺口。缩小核数只给出固定服务时间下的敏感性结果。对新分块的首次采集和留出验证需要分开，不能用原分块耗时等比例推算。当前入口限前向，输入 trace 未自描述的维度由调用者保证。
