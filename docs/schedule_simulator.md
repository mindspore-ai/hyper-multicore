# HMC EP Schedule Simulator

使用训练中单个 rank 或完整 EP 组的 MegaKernel 流水，在 CPU 上比较不同编排对跨卡通信和计算时序的影响，再导出训练使用的预设 YAML。HMC 提供数据、模拟和合法性检查。人或 LLM 负责提出假设、编写候选、解释差异和决定实测方案。

## 从任务流水开始

适用于整专家 MXFP8 计算、索引 Push 或 Pull、显式队列和固定专家放置。优先使用负载可重复的样本。Token Wave 和动态副本迁移不在当前模拟范围内。

### 通信方向与精度

模拟器复用训练侧构图、输入重算融合和反向队列生成逻辑。采样计划中的 `dispatch_mode`、`forward_dispatch_dtype`、`backward_dispatch_dtype` 和 `input_replay_dtype` 分别决定通信方向、正向 X、反向 dY 和重算 X 的传输格式。三条路径按实际生效的 BF16 或 MXFP8 配置回放。只有启用输入重算时才会生成重算 Dispatch。

| 路径 | Push | Pull |
| --- | --- | --- |
| Dispatch 和重算 Dispatch | 源 rank 发起 PUT，向接收 rank 发布计数 | 接收 rank 发起 GET，在本地完成计数，空分片也保留一次计数 |
| Combine | 按接收分片发起返回 PUT | 与 Push 相同 |
| 路由行数 | Dispatch 按目的端，Combine 按来源端，组内检查收发一致 | 两者都按来源端，检查本 rank 的两份行数相等 |

使用相同的模拟命令即可。候选只调整编排，不能拿 Push 的实测时长估算 Pull，也不能把 BF16 流水按字节比例缩放成 MXFP8。切换方向、精度或重算配置后应采集对应的流水。导出只覆盖 scheduler，训练侧仍需使用与采样匹配的基础 preset 和初始化参数。

旧版 Pull trace 可能没有内嵌执行计划。可使用 `--sample PLAN TRACE` 提供与该次调用匹配的计划，缺少分片行数时仅可进行不依赖行数的回放。单 rank 对称推演需要带计划和路由行数的采样。

### 采集

日常调优只需采集一个 rank、一个 step、一个 MoE 层和一个 microbatch 的正反向。保留 step、layer 和 microbatch 标签。使用带执行计划的 HMC 版本，沿用 `task_unfenced` 或 `task` 采样。每个进程写入独立目录。只有实测 EP 组联合模拟需要同一组全部 rank 的匹配样本。

```python
from pathlib import Path
import torch.distributed as dist
from hyper_multicore import MegaMoeExperts
from hyper_multicore.diagnostics import profiler

output = Path("baseline") / f"rank-{dist.get_rank()}"
output.mkdir(parents=True, exist_ok=True)
experts = MegaMoeExperts(**options)
# 按原训练流程完成预热，然后在选定的一次 MoE 正反向外使用以下上下文
with profiler.profile(capture_mode="task_unfenced") as capture:
    y = experts(x, ids, probs, expert_weights=(w1, w2))
    y.backward(dy)
capture.export_chrome_trace(output / "trace.json")
```

执行计划在 profiler 原有设备同步之后生成。Chrome trace 的 `executionPlans` 按内容去重。`megaKernelCycleTrace.invocations` 中的 `executionPlanId` 指向计划，`workload` 记录当次共享行数、Dispatch 和 Combine 的路由行数，以及由主机名摘要生成的节点标识。主机名应能区分节点，同节点多容器需要核实标识。计划中的 `transfers` 记录分片行数上限、每行附加标量字节数和成对 PUT 的首任务 ID、配对分片索引。双 QP 沿用 `geometry` 的配置。导出的数据包含任务、队列、事件和规格，不包含输入或权重张量。普通训练不启用采样时无需生成这些数据。

安装后使用 `hmc-sim`，源码环境使用 `python -m hyper_multicore.schedule_simulator`。以下命令在 CPU 上运行，输出目录须尚未创建。

```bash
python -m hyper_multicore.schedule_simulator analyze --profile baseline --output inspection
python -m hyper_multicore.schedule_simulator simulate --symmetric-ep --profile baseline/rank-0/trace.json \
    --candidates docs/examples/schedule_simulator/candidates.yaml --output comparison
python -m hyper_multicore.schedule_simulator export --input comparison \
    --candidate early_columns --output trial.yaml
```

`--profile` 可以是单个文件或递归包含 `trace.json`、`trace.json.gz` 的目录。用 `--phase backward` 或 `--invocation 3` 限定范围。同一目录用同一模型、固定 EP 组和相同的 rank 覆盖。多次调用应有可区分的 step、layer 和 microbatch 标签。若同时包含正反向，工具分别模拟两个阶段，导出时合并已验证的参数。使用 `analyze` 后，从 `summary.json` 的 `phases.<phase>.scheduler` 查看当前调度配置。

## 从一个 rank 模拟 EP 组

使用 `--symmetric-ep` 同时生成两份结果。主目录按对称 EP 组传播事件，`balanced/` 保留采样中的 Combine 尾差。两者都用同一份采样分别回放原编排和候选，均不引入候选的实测时间。多阶段时，两个目录位于各自的 `forward/` 或 `backward/` 下。可在 `summary.json` 中对照同一阶段的 `candidates` 和 `balanced`。这两种假设不代表耗时上下界。

适用条件如下。

- 单个 EP rank 的索引 Push 或 Pull 流水，包含原生执行计划、分片信息及逐专家 Dispatch 和 Combine 行数。EP 规模取自采样。不能用 EP8 流水外推 EP32 的传输成本。
- 各 rank 使用相同编排、相同专家布局，按相对 peer 轮转后流量一致。例如每个源 rank 向各专家发送相同的行数。Push 模式下若采样 rank 为 r，发往 r+d 的逐专家行数必须等于收到的 r−d 的对应行数，rank 按 EP 大小取模。Pull 模式只观察到本卡的接收行，按来源端相对位置旋转到其他卡，无法从单卡验证对端实际分布。单份采样无法确认其余 rank 的实际负载，平均负载相同也不能保证此条件成立。
- 对称模型假设各 rank 同时进入，复用采样时的计算、通信服务时间和队列发射间隔。它不能恢复实际慢卡、节点间速率差或网络变化。需要评估这些影响时，提供同一窗口的完整实测 EP 组并使用 `--joint-ep`。

HMC 按原生调度器重建各 rank 的队列，按通信阶段、相对 peer、专家槽位及分片匹配任务，校验成对 PUT 的物理载荷。Dispatch、输入重算 Dispatch 和 Combine 按计数释放接收端依赖。Combine 不再附加原先的发送到消费间隔。依赖改变可能改变就绪队列实际选择任务的顺序。

默认的 `--symmetric-ep` 会核对各卡队列、依赖、阈值和分片计数。满足轮转等价条件时只执行一份等价队列。若候选保持各核通信任务顺序，可复用已验证的轮转关系。无法折叠的队列走全组回放。路由、物理载荷或任务图不兼容时拒绝推演。用 `--symmetric-ep full` 强制逐卡构图和执行，适合检查等价性或查看全组流水。

`metrics.json` 中 `clock` 标记 `symmetric_folded` 或 `symmetric_full`。`samples` 的任务统计和回放误差对应输入 rank，`ep_ends_us` 按组内 rank 列出模拟完成时刻，`windows.end_us` 取其中最大值。折叠时 Perfetto 只输出代表 rank，全组执行时输出第一个窗口的所有虚拟 rank。对称模式与 `--balanced`、`--joint-ep` 分开使用。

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

## 在训练中复测

`export` 默认从内置 `aiv_bound` 复制数值和通信配置，写入采样的调度配置及选定的改动。若原训练使用了自定义预设，传入 `--base-preset 原文件.yaml` 保持其他配置不变。`simulate --export early_columns` 也可在结果目录中直接生成 `preset.yaml`。未明确指定候选时不导出预设。

```python
experts = MegaMoeExperts(**options, preset="/shared/trial.yaml")
```

所有 EP 成员使用相同文件。保留原有模型、数值和通信配置。Python 显式传入的配置优先于预设，复测前检查待调参数没有被显式覆盖。文件按路径缓存，更新内容时换用新路径。复测时核对实际生效的调度、输出、梯度及每个窗口的最晚完成时间。

## 读取结果

- `summary.json` 汇总采样窗口数、目标规格、策略字段、各窗口最晚完成时间的中位数和配对差值中位数。差值为候选减指定对照（默认 `baseline`），单位 μs。候选按输入顺序列出。非法候选带有错误信息，不能导出。
- `observed.json` 逐样本列出实测跨度、资源组占用、内部空档和各阶段区间并集长度。`metrics.json` 逐方案列出每个窗口与每个 rank 的模拟值、任务迁移数和回放误差。实测跨度从第一个记录开始到最后一个记录结束。
- `run-*.json.gz` 可用 Perfetto 打开。联合模拟导出第一个窗口全组的 Cube、AIV0、AIV1，每个 EP rank 一个进程，时间已按组内时钟偏移。`peer` 标记计数的目标 rank，`credits` 为发布数量，`payloads` 为实际执行搬运的目标和字节数，`last_remote_credit` 记录触发等待结束的远端 rank 和任务 ID。独立回放导出第一份样本。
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

每个采样窗口独立运行。模拟保留该窗口各 rank 的计算耗时、路由负载和入口偏差，不预测下一次训练中哪个 rank 会变慢。相同候选在各窗口复用同一份编排，服务耗时与到达次序可不同。

| 指标 | 读法 |
| --- | --- |
| `windows[].clock` | `ready_handshake` 按握手结束对齐，`equal_start` 假设同步进入，`local` 为逐卡独立回放 |
| `measured_finish_us` | 原始采样窗口最晚完成时间，所有候选共用 |
| `fixed_service_finish_us` | 保持每个任务原耗时，仅重排队列与传播事件后的最晚完成时间 |
| `end_us` | 窗口的最终模拟时间，包含有数据支持的并发修正 |
| `samples[].transport` | 各发起 rank 每阶段的远端载荷和任务数。`measured` 和 `simulated` 分列实测和模拟的有效吞吐、活跃时间及平均并发数 |
| `calibrated_tasks` 和 `adjusted_tasks` | 能估算并发影响的任务数和实际修改耗时的任务数 |

**载荷与事件。** 统计远端有效载荷时包含 MXFP8 的 scale、实际携带的 FP32 路由概率或概率梯度。本地复制和空分片保留任务时间。索引 Push 的首分片代发空分片计数。成对 PUT 的首任务承担两个载荷，后一个任务按原队列位置发布自己的计数。双 QP 按同一个任务的实际载荷计量。`effective_GBps` 等于载荷字节数除以有远端传输的任务区间并集时长，再换算成十进制 GB/s。该值包含任务内索引、打包和等待开销，不能当作物理链路峰值。

**Pull 的预取与带宽。** 正向首次非空远端 GET 会批量预取索引记录。导出时拆开的 `Dispatch_IndexPrefetch` 与对应 Dispatch 共享任务 ID，回放将连续两段合回一次任务，避免重复计时。统计有效载荷时按每行 8 字节摊入 token ID 和概率，反向 dY 和重算 X 复用本地保存的信息。MXFP8 另计每 32 个元素 1 字节 scale。模拟不展开批量预取内部各次请求的时序。

**并发修正。** PUT 的发起端计入发送、对端计入接收，GET 的方向相反。对每个远端传输任务，在其执行区间内分别统计发送端和接收端的平均活跃任务数，取较大者。成对 PUT 在发送端占一个任务，在两个接收端各占一个任务。按阶段、每个目标是否同节点及其载荷大小分组。每组按并发度排序，两端各取一半样本，至少各四份。如果高并发组的并发度和任务耗时中位数都更高，用两组中位数做线性插值，范围外沿用端点值。

候选先按原耗时运行一次。根据这次与原编排回放之间的并发变化，用插值耗时的比值修正原实测耗时，再传播一次事件。这样保留各 rank 的服务时间差异，避免重复叠加通信耗时。该模型只描述采样中观察到的相关性，没有模拟交换机、QP 内部队列和其他作业的干扰。基准回放不应用修正。核验收益时，应同时比较固定耗时结果、修正结果和独立实测。

缺失握手、节点标识、实际载荷或足够的同类样本时，对相应任务保留原耗时。历史流水没有分片行数时无法还原空分片的合并计数，按每个任务发布一次计数回放。不要把单卡流水复制到其他 rank 或跨 EP 规模外推。

## 模拟边界

完整实测 EP 组使用组内 rank 和分片索引跨卡传递 PUT 的计数，GET 在本卡释放依赖，按专家校验行数。部分 rank 仅模拟本地队列，按首个消费者估计接收边界，可能含等待。此时无法计算缺失 rank 的尾部。用 `--joint-ep` 强制检查完整性，或 `--no-joint-ep` 指定独立回放。

按实际生产任务的模拟完成时间释放远端计数。完整组按 ReadyHandshake 结束时刻对齐各 rank 的相对时钟，未采到握手时假设同时进入。该假设无法还原跨机绝对时钟。联合模拟时 `windows` 以 `entry_us + end_us` 最晚的 rank 为准。样本中的任务时刻仍相对本 rank 的内核入口。`combine_end_us` 表示本地发送结束，`combine_ready_us` 表示接收端满足依赖。

`baseline.samples` 提供任务起点绝对误差 `start_p90_us`、核均内部空档误差 `gap_error_us` 和总耗时误差 `end_error_us`。后两项均为模拟减实测。各方案的 `stage_end_us`、`internal_gap_us` 用于定位时序变化。基准回放误差与候选收益预测误差要分开计算，候选的实测数据仅用于独立核验。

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

### 维护边界

[通用模拟器](../hyper_multicore/diagnostics/simulator/)接收任务依赖、队列和传输记录。
[MegaMoE 适配层](../hyper_multicore/modules/mega_moe/simulation/)负责从 profiling 构建这些输入，并将候选配置交给训练侧构图器。
命令行入口 `hyper_multicore/schedule_simulator.py` 只在离线运行时加载这两部分。

| 变化 | 修改位置 |
| --- | --- |
| 任务排序、计算核分工、已有就绪窗口 | 离线试验使用 `queue_builder`。原生策略在 `simulation/presets.py` 映射配置，`simulation/geometry.py` 复用训练构图器 |
| 分片、成对 PUT、完成计数归属 | `simulation/transport.py` 将任务转换为物理载荷和事件计数。两者独立表达，允许任务只发计数 |
| 算子特有的首尾处理、握手、路由旋转 | `simulation/replay.py`、`simulation/ep.py`、`simulation/symmetric.py` |
| Cube、AIV0、AIV1 的核编号与时间区间统计 | `simulator/worker.py` 对齐物理核编号，`simulator/metrics.py` 计算区间并集、交集、差集与资源占用 |
| 通用的跨 rank 计数校验、端点并发模型和对称性校验 | `simulator/communication/` 只依赖任务计划、传输记录和时钟偏移 |
| 设备队列选择或事件语义变化 | `simulator/engine.py` 和 `simulator/worker.py` 按 `TaskPlan` 和显式队列执行，返回 `Timeline`，不读取算子名或训练配置 |

新增编排至少要验证原编排可以重建、候选队列与训练生成结果一致、非法候选不会污染基准。对称模式还要对照全组展开结果。评估预测误差时，只用 A 的耗时和 B 的编排参数生成预测，B 的真实队列和实测耗时留作核验。
