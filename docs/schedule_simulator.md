# MegaMoE 跨机 EP 离线编排调优指南

当目标训练使用 EP32、EP64 等跨机专家并行时，单机八卡很难重现目标 EP 组的 Dispatch 到达次序和 Combine 等待。可以先在目标集群采集一次 MegaKernel profiling，在 CPU 上用同一批实测时长回放多种队列编排，再把少量候选带回集群复测。

HMC 负责重建队列、校验依赖、输出时间线和统计量。使用者或 LLM 负责提出候选、分析差异、决定复测方案。模拟器不自动搜索或排名。计算与通信模型见[离线编排模拟器设计](design/schedule_simulator_design.md)。

## 适用场景

| 需要回答的问题 | 建议做法 |
| --- | --- |
| 目标 EP 组的布局固定，路由均衡且可重复。调整队列顺序或 AIV 分工后，接收端何时能开算？ | 优先采集一个 rank 的一个稳定窗口，使用 [`--symmetric-ep`](#从一个-rank-模拟-ep-组) |
| 想保留各 rank 在采样中实际出现的负载、算力和通信差异 | 采集同一 EP 组同一窗口的全部 rank，使用 [`--joint-ep`](#完整-ep-组联合回放) |
| 只有部分 rank，或专家负载不具备轮转对称性 | 分析已采集的本地流水，不能据此还原缺失 rank 的完成时刻 |
| 单机已能复现目标规模，或候选间差值与训练波动接近 | 优先做实机 A/B 对照 |
| 改变 EP 规模、硬件、通信方向、精度、重算方式或任务图 | 在新配置下重新采样。EP8 的流水不能推算 EP32 的跨机开销 |

支持整专家 MXFP8 计算、索引 Push 或 Pull、显式队列和固定专家放置。Token Wave、HotReplica 动态副本和标记为 `recompute` 的独立重算调用只保留原始采集，不生成模拟计划。反向内融合的输入重算仍随反向一起模拟。使用 fix-router 或 MoonEP 时仍需检查[对称条件](#从一个-rank-模拟-ep-组)，仅凭各 rank 收到的 token 总量相近无法确认逐专家流量对称。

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
