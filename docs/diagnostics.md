# HyperMulticore 诊断指南

HyperMulticore 提供 megakernel 内部任务时间线和张量快照采集。Profiler 用于分析任务执行、依赖等待及
计算通信重叠；tensor dump 用于检查调用边界或 task 执行前后的张量值。两类工具通过 Python context
启用，只采集已接入诊断能力的调用，不会自动采集模型中的所有 Torch 算子或任意中间张量。

在设备上采集前按[构建与安装](build.md)准备并激活与 Python 包匹配的 native payload。组件接入、采样与存储实现见
[诊断设计](design/diagnostics_design.md)；组件的输入和数值约束仍由各自的特性指南说明。

## 选择诊断工具

| 要解决的问题 | 工具 | 主要产物 |
| --- | --- | --- |
| 哪些任务在等待，计算与通信是否重叠？ | Profiler | Chrome Trace JSON |
| 一次 native 调用的输入输出是否异常？ | Kernel dump | 张量 `.pt` 文件和 manifest |
| 哪个任务阶段开始产生数值偏差？ | Task dump | 按 task/worker 区分的快照和 manifest |
| 调整编排后，计算与跨卡通信的重叠如何变化？ | [离线编排模拟](schedule_simulator.md) | 模拟时间线、分阶段耗时与候选编排统计 |
| 内部任务如何对应外层 kernel？ | Trace 融合 | 合并后的时间线与对齐诊断 |

Profiler 与 dump 在同一进程中互斥，需要分次采集，不能嵌套启用。Task 只支持组件已提供的安全端口，
MXFP8 当前只支持 Profiler；具体范围见[支持范围与使用限制](#支持范围与使用限制)。

跨机 EP 调优时，先在目标集群采集稳定窗口，再在 CPU 上比较编排。若专家布局固定且各 rank 的流量可按相对位置轮转，可以从一个 rank 的采样推演整个 EP 组。若要保留实测的各卡差异，需要同一窗口的完整 EP 组。具体选择见[适用场景](schedule_simulator.md#适用场景)和[EP32 调优示例](schedule_simulator.md#ep32-调优示例)。

使用 MXFP8 融合索引 Push 的 HotReplica 时，任务级采集还会在回读时导出当前调用的 EP 分发表、副本映射、拓扑、执行配置摘要和当次生效的队列计划。各 rank 应截取相同调用范围，保留各自的原始 trace。采样窗口越长，输出文件和待回读数据占用越大。分析方法见[分析 HotReplica 负载](schedule_simulator.md#分析-hotreplica-负载)。

## 采集任务时间线

### 基本用法

下面是单卡 MegaGate native Route 的完整前向采集示例。投影仍是外层 Torch 计算，内部时间线记录的是
Route 的 task。示例先在 context 外完成一次真实 warmup，再采集一次调用：

```python
from pathlib import Path

import torch
import torch_npu

from hyper_multicore import MegaGate
from hyper_multicore.diagnostics import profiler

torch.npu.set_device(0)
gate = MegaGate(
    hidden_size=128, num_experts=33, top_k=4,
    scoring_func="sqrtsoftplus", routed_scaling_factor=1.0,
).to(device="npu:0", dtype=torch.bfloat16)
hidden_states = torch.randn(2, 64, 128, device="npu:0", dtype=torch.bfloat16)

with torch.no_grad():
    gate(hidden_states)
    torch.npu.synchronize()
    with profiler.profile() as capture:
        logits, routing_weights, expert_indices = gate(hidden_states)

trace_path = Path("./traces/gate.json")
trace = capture.export_chrome_trace(trace_path)
print(trace_path.resolve())
print(trace["megaKernelCycleTrace"])
```

省略 schedule 时，context 中的调用属于同一个采集窗口；正常退出后即可导出。包含反向的 context 也会
记录已接入的反向调用。`export_chrome_trace()` 创建父目录并写入指定文件，同名文件会被覆盖。

### 查看与理解时间线

将导出的 JSON 在支持 Chrome Trace 格式的查看器中打开，例如 Perfetto。每条 AIC/AIV worker track
展示该 worker 的内部区间；一个窗口可以包含多层、多次正反向调用，通过事件详情中的
`invocation_id`、`step`、`direction` 区分。`owner_id` 是可选的业务归属，例如 MoE 的全局专家编号。

| 区间 | 表示什么 |
| --- | --- |
| `WaitDependency` | 已选中 task 对自身依赖的检查与等待；无依赖的 task 不产生该区间 |
| `ReadyQueueWait` | 就绪窗口内没有可执行任务时，worker 等到选中下一任务的时间；关联随后选中的 task，可能涵盖多个候选任务的等待 |
| 计算阶段名，如 `GMM1`、`Softplus` | 相应 task 的计算区间；图外 task 可使用 task type 兜底名称 |
| `TriggerEvent` | 公共 runtime 发布 task 完成事件的区间；由通信计算核自行发出的通知不另记这一公共区间 |

FIFO 队列直接选择队首，只有 task 级依赖等待；启用就绪扫描的队列可以同时出现两种等待区间。
阶段信息存在时，Wait/Trigger 名称会带上阶段名，例如 `GMM1_WaitDependency`。

事件的 `args` 保留以下定位信息，不依赖展示名称是否详细：

| 字段 | 含义 |
| --- | --- |
| `rank`、`device_id` | 数据来源 |
| `core_type`、`block_id` | worker 类型和编号 |
| `task_id`、`desc_id` | 当前诊断执行配置中的任务与阶段标识 |
| `task_stage` / `task_type` | 可解析的图阶段；只有 task-type 兜底记录带 `task_type` |
| `stage_task_index`、`task_number` | 阶段内零起始索引和一起始展示序号 |
| `invocation_id`、`step`、`direction` | 调用、逻辑 step 和正反向归属 |
| `owner_id` | 可选业务归属 |
| `start_cycle`、`end_cycle`、`core_entry_cycle` | 原始设备计数与 worker 入口计数 |

先检查顶层 `megaKernelCycleTrace`：当前 `schemaVersion` 为 1，`invocationCount` 和 `recordCount`
应与实际采集相符，`droppedRecordCount` 应为 0。若存在 dropped records 或 `warnings`，需先排查原因。
`invocations` 提供每次调用的 kernel、direction、rank、device、时间锚点及记录数。
若设备槽已记录入口且没有任务记录，`invocations[].idleWorkerEntryUs` 保存可选的三元组列表。
每项依次为核类型、物理核编号和相对本次首条记录的入口偏移，单位为微秒，允许负值。
该字段用于[离线回放](schedule_simulator.md)，缺少入口的核不会写入该列表。

采集会增加执行和显存开销；性能对比请关闭诊断，按[测试指南](../tests/README.md)测量。

### Atlas A3系列产品的 BF16 HotReplica 流水线

使用 `capture_mode="task"` 且调用实际启用融合副本时，可以查看下列专属设备事件。
`task_unfenced` 仍记录普通任务。融合副本调用的前反向 trace 带有 `replica_mode`、`replica_ep_rank`、
`replica_home_slots`、`replica_physical_slots` 和 `replica_guest_experts`。最后一个字段按本 rank
的 guest 槽顺序记录逗号分隔的逻辑专家 ID，`-1` 表示空槽。用 `owner_id % replica_physical_slots`
得到 rank 内物理槽，减去 `replica_home_slots` 后可索引 guest 表。跨 rank 的 token Dispatch
使用目的端的落位表。

| 事件 | 时间边界 |
| --- | --- |
| `ReplicaW13WeightWait`、`ReplicaW2WeightWait` | Guest AIC 读取权重前的 epoch 检查，嵌在相应 GMM 任务内。`stage_task_index` 是 guest 槽号。 |
| `ReplicaDW13OwnerReduce`、`ReplicaDW2OwnerReduce` | Owner AIV 的分带阶段，包括 producer flag 等待、远端读取和归并写回。 |
| `ReplicaDW13LongestBandReadyWait`、`ReplicaDW2LongestBandReadyWait` | 每个 AIV、每个投影最长一次 producer flag 等待，包含本地 owner 与相关 guest。`owner_id` 是该 owner 的物理专家 ID，`stage_task_index` 是 band。 |
| `ReplicaDW13OwnerDrain`、`ReplicaDW2OwnerDrain` | Owner 的 ACK 发起 worker 等待本 rank 的归并 worker 全部完成。 |
| `ReplicaDW13AckPublish`、`ReplicaDW2AckPublish` | Owner 发出该投影的 ACK 信号。 |
| `ReplicaDW13GuestAckWait`、`ReplicaDW2GuestAckWait` | Guest 的 ACK worker 检查或等待单个槽的 ACK。`stage_task_index` 是 guest 槽号。 |

同一 rank、同一次反向先找到最后的普通计算和 token 通信结束点，再看 `OwnerReduce`、
`OwnerDrain` 或 `GuestAckWait` 是否越过该点，定位露在流水线末尾的阶段。最长 ready 等待
嵌在归并区间里，不宜把两段时长相加。结合该次调用的 CANN trace 中 owner 的 SDMA 复制流，
可判断分投影权重搬运与 guest GMM 消费的重叠。普通无梯度前向走 staged 路径时，在 CANN
trace 中查看独立的权重预取 kernel；训练的 dW 归并在融合反向中完成。

### 采集配置

`profiler.profile()` 接受以下关键字参数：

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `schedule` | `None` | 采集整个 context；需要控制窗口时传入公共 `schedule()` 的返回值 |
| `on_trace_ready` | `None` | 每个窗口完成后调用 `callback(capture)` |
| `detailed_task_names` | `False` | 显示 owner 和 task 编号，例如 `Expert3_GMM1_task72`。Token Wave 同时显示行块和 Wave 编号。 |
| `max_pending_calls` | `16` | 正整数，限制同步回读之前保留的调用 buffer 数量 |
| `capture_mode` | `"task"` | `"task"` 逐任务采集，`"task_unfenced"` 去掉打点专用同步，`"wave"` 在支持的路径上稀疏采集。业务依赖和结果回读保持原有等待。 |

rank、device、cycle 频率和 RuntimeConfig 由实际调用自动确定。待回读调用达到 `max_pending_calls` 后，
profiler 在准备下一次受支持的采集调用时同步回读。使用默认值时，同一窗口的第 17 次采集调用前就可能触发回读。
降低上限可减少显存占用，但回读会更频繁。该上限与单个 worker 的记录容量独立。

一个采集会话使用同一种 `capture_mode`。
请安装并激活与当前版本配套的原生制品。
当前 Python 接口用 `capture_mode` 选择模式。旧的 `granularity="task"` 搭配 `lightweight=False` 或
`True` 分别对应 `"task"` 和 `"task_unfenced"`，旧的 `granularity="wave"` 对应 `"wave"`。
导出的 Trace 仍保留 `granularity` 和 `lightweight` 供已有读取工具使用。

### Wave 采集

启用 `policy="token_wave"` 的 MXFP8 MegaMoE 支持 `capture_mode="wave"`。Wave 记录稀疏任务事件，
可按 Tile 定位提交、计算及写回的观测位置。比较内部区间时须区分提交和完成，衡量端到端性能时另采关闭内部
打点的对照。字段和标签的详细解释见[诊断设计](design/diagnostics_design.md#wave-事件与字段)。

不支持 Wave 的调用照常执行，采集摘要保留其位置。零记录调用也保留匹配位置。
外层与内部 Trace 应来自同一次运行、同一 rank。Wave 跨流调用无法根据现有信息唯一配对时会报告歧义，
可用单流采集窗口明确对应关系。融合后用对齐报告核对匹配数和范围。

```python
with profiler.profile(capture_mode="wave", detailed_task_names=True) as capture:
    train_step()

capture.export_chrome_trace(f"traces/rank{rank}.json")
```

### 与 CANN 同轮采集

需要观察任务重叠时，可选 `capture_mode="task_unfenced"`。它省去打点专用同步，并保留业务依赖、
通信完成和结果回读所需的等待。打点仍有执行开销，区间表示代码进入和返回的观测边界。
完整 kernel 耗时及 Cube MAC、MTE 等硬件指标以 CANN 记录为准。

在同一个 profiler context 中使用 `schedule(..., warmup=1, ...)` 预热，执行与正式窗口等价的调用并用
`capture.step()` 推进。普通训练预热只准备训练本身。采集预热应覆盖正式窗口使用的调用类型、尺寸和在途调用数，
以便正式窗口复用采样缓冲。CANN 也完成预热后，再让两套采集同时覆盖目标调用。

按训练 step、layer、microbatch 和正反向对应同一次调用，再在目标 Event 计时结束后导出与解析。
如要避免内部采集在目标区间同步回读，可缩小窗口，或在显存允许时把 `max_pending_calls` 调到足以覆盖该区间。
核外耗时应从同一次调用的时间线计算。

## 采集张量快照

### Kernel：调用边界快照

Kernel 在选中的 native 调用前复制外部输入，调用完成后复制中间和最终结果，并保留原始 dtype。
它保存的是这些边界上的实际存储值，不能恢复原地更新或 workspace 复用前的历史中间值。
目录中的 stage 表示端口归属，不表示该 stage 执行结束时曾单独采样。

以下片段沿用上例创建的 `gate`、`hidden_states`，在 Profiler context 结束后独立执行。
`mkdtemp()` 为本次采集创建新目录，便于重复运行示例：

```python
import tempfile

from hyper_multicore.diagnostics import dumper

dump_dir = tempfile.mkdtemp(prefix="hyper-multicore-kernel-")
config = dumper.DumpConfig(dump_dir, level=dumper.DumpLevel.KERNEL, directions="forward")
with torch.no_grad(), dumper.dump(config) as kernel_capture:
    logits, routing_weights, expert_indices = gate(hidden_states)

print(kernel_capture.last_manifest_paths)
```

窗口结束后，`last_manifest_paths` 提供最近窗口各 rank 的 manifest 路径。快照先保存在 CPU，直到窗口结束
才写文件；长窗口会积累 CPU 内存，目前没有独立的 Host 总量预算。可缩短窗口、筛选 tensor、方向或 rank。

### Task：任务边界快照

Task 在 task 依赖满足后采集所选输入，在计算及所需同步完成后采集所选输出，再发布原业务完成事件。
它只读取已适配的 task 端口，不是任意时刻的全量内存快照。

必须指定 `stages`、`task_ids`、`stage_task_indices`、`owner_ids` 或 `tensor_names` 中至少一种有效筛选。
仅提供 `ranks`、`core_types`、`core_ids` 或 `io` 不满足这一要求。下面继续使用同一 MegaGate，
只采集 Softplus 的 logits 输入；该端口按实际 AIV worker 的 token 行分片导出：

```python
task_dir = tempfile.mkdtemp(prefix="hyper-multicore-task-")
config = dumper.DumpConfig(
    task_dir, level="task", directions="forward",
    stages="Softplus", tensor_names="logits", io="input",
)
with torch.no_grad(), dumper.dump(config) as task_capture:
    logits, routing_weights, expert_indices = gate(hidden_states)

print(task_capture.last_manifest_paths)
```

`device_memory_budget_mb` 默认为 512，限制单次 Task launch 的设备 buffer，包含记录表、对齐与快照数据。
超过预算会在分配前失败；可减少采集对象，或在确认显存足够后调整预算。`max_bytes_per_tensor` 默认为
`None`，设置正整数后限制每条快照的字节数；截断结果保存为展平前缀，不能当作完整张量比较。
这两个配置只控制 Task，不限制 Kernel 的 CPU 快照积累。

### 筛选采集对象

字符串或整数筛选可传单个值或集合，多个筛选条件同时生效。名称按精确值匹配，不是正则表达式。

| 配置 | 适用范围 | 值从哪里取得 |
| --- | --- | --- |
| `kernel_names`、`directions`、`ranks` | Kernel / Task | manifest 的 `kernelName`、`direction` 和 job-global `rank`；方向为 `forward` / `backward` |
| `tensor_names` | Kernel / Task | Kernel manifest 中 tensor 的 `name`；Task 只可选该任务实际支持的端口 |
| `roles` | Kernel | `external_input`、`stage_output`、`final_output`；默认全部 |
| `stages` | Task | Kernel manifest 的 `ports[].stage` 或 trace 的 `args.task_stage`，不使用带 task 后缀的展示名 |
| `task_ids`、`stage_task_indices` | Task | 当前 trace 的 `task_id`、`stage_task_index`；或 Task manifest 的 `taskId`、`stageTaskIndex` |
| `owner_ids` | Task | trace 的 `owner_id` 或 Task manifest 的 `owner.id` |
| `core_types`、`core_ids` | Task | trace 的 `core_type`、`block_id`；类型为 `AIC` / `AIV` |
| `io` | Task | `input`、`output` 或二者的集合；省略时默认两者 |

可以先用一次小范围 Kernel 或 Profiler 采集确认名称，再配置 Task。Task 仅支持各组件已适配的安全端口，
远端地址、协作累加和非连续存储等限制见下文的支持表。部分诊断路径会重映射 task ID，
应从本次采集输出确认 task ID 和阶段内索引，并在输入、调度或实现变化后重新确认。

### 读取快照与 manifest

输出按 `rank_<rank>/window_<index>/` 组织，每个窗口的 `manifest.json` 索引各 invocation。
根输出目录可以已经存在，但同名窗口目录存在时会抛出 `FileExistsError`，不会覆盖旧采集；重新采集请换目录。
Kernel 的多个 stage 端口可以通过硬链接引用同一快照，因此输出文件系统需要支持硬链接。

下面的读取片段适用于前面的 Kernel 和 Task 示例。`file` 相对 manifest 所在窗口目录，不应从当前工作目录拼接：

```python
import json

for session in (kernel_capture, task_capture):
    for manifest_path in session.last_manifest_paths:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for invocation in manifest["invocations"]:
            groups = [invocation] if manifest["level"] == "kernel" else invocation["tasks"]
            for group in groups:
                for item in group["tensors"]:
                    tensor_path = manifest_path.parent / item["file"]
                    tensor = torch.load(tensor_path, map_location="cpu", weights_only=True)
                    print(item["name"], item["capturePhase"], tensor.shape, tensor.dtype)
```

只加载可信的采集文件。当前 manifest 的 `schemaVersion` 为 5；以下字段用于解释结果：

| 位置 / 字段 | 含义 |
| --- | --- |
| 顶层 `level`、`capturePhaseSemantics` | Kernel 为 `mega_kernel_boundary`，Task 为 `task_boundary` |
| invocation 的 `invocationId`、`step`、`direction`、`kernelName` | 将文件对应到一次调用 |
| Kernel tensor 的 `role`、`producers`、`consumers`、`ports` | 图上的来源、去向与 stage 端口关系 |
| Task 采集记录的 `taskId`、`stageTaskIndex`、`stage`、`owner`、`coreType`、`coreId` | task 与执行 worker；广播任务可能同一 task ID 对应多个 worker |
| tensor 的 `capturePhase`、`actualShape` | 采样在 `before` 还是 `after`；Kernel 是调用边界实际张量形状，Task 是所选端口视图的完整形状 |
| tensor 的 `originalDtype`、`storedDtype`、`file` | 原始与存储 dtype，以及 `.pt` 文件位置 |
| Kernel 的 `declaredShape` | 图上声明的形状；动态端口应以 `actualShape` 为准 |
| Task 的 `storedShape`、`fullBytes`、`storedBytes`、`truncated` | 实际保存形状、完整及保存字节数、是否截断；截断时不能直接 reshape 为 `actualShape` |
| Task 的 `sourceOffsetBytes`、`note` | 所选视图相对源 Tensor 的字节偏移，以及组件补充的解释 |

Task 的每个 task 另有 `task.json`，manifest 中的 `metadataFile` 指向它。比较结果时以 manifest 中的调用、
task、worker 和端口标识为准。

## 控制采集窗口

### schedule 与 step

两种工具共用 `from hyper_multicore.diagnostics import schedule`，但采样行为不同：

| Action | Profiler | Dump |
| --- | --- | --- |
| `NONE` | 不采集 | 不复制张量 |
| `WARMUP` | 采样，在 step 结束后同步并丢弃 | 不复制张量 |
| `RECORD` | 保留调用数据 | 保留 CPU 快照 |
| `RECORD_AND_SAVE` | 完成窗口并回调 | 写出窗口文件并回调 |

`schedule(wait=..., warmup=..., active=..., repeat=0, skip_first=0)` 的参数均为非负整数，且
`active > 0`。先跳过 `skip_first` 个 step，再重复 wait、warmup、active；`repeat=0` 表示持续重复。
逻辑 step 从 0 开始，在每次训练迭代完成后调用一次 `step()`，不应在每层或每个 kernel 后调用。
`step()` 必须在 context 内执行。正常退出会完成尚未保存的有效窗口；异常退出丢弃未完成窗口，
已完成并导出的窗口不因此删除。

### 训练循环与窗口回调

以下是接入已有训练循环的片段：`data_loader`、`optimizer` 和 `train_step(batch)` 由应用提供，
`train_step` 返回待反向的 loss。每个窗口单独导出，避免只保留最后一个窗口：

```python
import torch.distributed as dist

from hyper_multicore.diagnostics import profiler, schedule

rank = dist.get_rank() if dist.is_initialized() else 0

def save_trace(capture):
    capture.export_chrome_trace(f"./traces/rank{rank}_step{capture.step_num}.json")

with profiler.profile(
    schedule=schedule(skip_first=5, wait=1, warmup=1, active=2, repeat=3),
    on_trace_ready=save_trace,
) as capture:
    for batch in data_loader:
        optimizer.zero_grad()
        loss = train_step(batch)
        loss.backward()
        optimizer.step()
        capture.step()
```

`export_chrome_trace()` 导出最近完成的窗口；尚无已完成窗口时会报错。当前窗口仍在采集时，
导出的仍是上一窗口。需要保存每个窗口时，使用 `on_trace_ready` 回调，在窗口完成后接收 capture 并导出。

dump 则自动写文件，可向 `dumper.dump(config, schedule=..., on_dump_ready=...)` 传回调，
通过回调参数的 `last_manifest_paths` 处理刚写出的文件。两种回调都应在数据已就绪时处理结果，而不是再次
调用 `step()`。

### 分布式采集

分布式采集需区分诊断选择与业务参与。dump 的 `ranks` 只过滤采集结果；Profiler 没有 rank 筛选参数，
可由应用只在目标进程启用 context。无论是否采集，所有相关 rank 都必须继续参与同一业务通信序列。
配置 [HotReplica](hot_replica.md) 后，EP 组内所有 rank 须在相同前向调用和窗口启用 Tensor Dump；路由交换会校验活动状态。
普通 MegaMoE（包括 planner 最终选择或回退到原属布局）照常支持采集。
若最终绑定了活跃副本，整个 EP 组在前向 kernel 启动前报错，该规则不受 `ranks` 或其他过滤条件影响。
若前向已完成、仅反向开启 Tensor Dump，活跃副本沿用原绑定正常计算，记录跳过该次采集的日志。
要采集对应场景的普通 MegaMoE 张量，可关闭 `expert_placement`。活跃 HotReplica 仍支持 [Profiler](#atlas-a3系列产品的-bf16-hotreplica-流水线)。
每个 rank 使用独立的 trace 文件。稳态分析应先在 context 外用等价 shape 做真实 warmup，
同步 NPU，并在需要比较 rank 启动时序时让所有参与 rank 完成 barrier。

例如，下列是已初始化 EP 的 MegaMoE 正向调用片段；对象、输入和权重准备见
[MegaMoE 基本用法](mega_moe.md#基本用法)。两次调用都传入当前权重：

```python
with torch.no_grad():
    experts(hidden_states, topk_ids, topk_weights,
            expert_weights=expert_weights, tokens_per_expert=tokens_per_expert)
    torch.npu.synchronize()
    dist.barrier()
    with profiler.profile(detailed_task_names=True) as capture:
        output = experts(hidden_states, topk_ids, topk_weights,
                         expert_weights=expert_weights, tokens_per_expert=tokens_per_expert)

capture.export_chrome_trace(f"./traces/rank{dist.get_rank()}_moe.json")
```

## 与外层 Trace 融合

内部 Profiler 不启动或包装 `torch.profiler`、CANN `msprof`。外层 trace 需单独采集，并与内部 trace 覆盖
同一次运行的调用。取得对应 rank/device 的外层 Chrome Trace JSON 后，可离线融合。

外层 trace 若包含内部采集窗口之前的预热或其他同名调用，需要通过 `kernel_index` 指向本窗口对应的
第一次调用，或让外层采集范围与内部窗口一致。下面假设外层记录了基本示例中恰好一次预热和一次正式
Route，因此使用 `kernel_index=1` 跳过预热；若外层只记录正式采集，应使用 `0`。

```python
from hyper_multicore.diagnostics import profiler

# 替换成同一次运行中实际生成的文件。
merged = profiler.merge_chrome_traces(
    framework_trace="./traces/framework.json",
    mega_kernel_trace="./traces/gate.json",
    output="./traces/merged.json",
    kernel_index=1,  # 本例外层 trace 包含一次未纳入内部采集的 Route 预热。
)
print(merged["megaKernelTraceMerge"])
```

前两个参数可传路径或 trace 对象；外层 trace 也支持顶层 event list。结果写入 `output` 并作为 dict 返回。
`kernel_pattern` 可显式指定外层 kernel 的正则，`kernel_index` 指定匹配起点（默认 `0`），`outer_pid` 可限制进程。
默认只选择设备 kernel；`allow_host_wrapper=True` 才允许 Host wrapper 的近似对齐。

融合按 invocation 顺序匹配外层 kernel，保持内部区间的持续时间与相对时间，再平移到外层时间轴；
多 rank 结果应按 rank/device 分别融合。自动名称匹配失败时可能按时长降级选择；显式 `kernel_pattern` 未命中则直接失败。

通过返回结果中的 `megaKernelTraceMerge` 核对对齐质量：

| 字段 | 用途 |
| --- | --- |
| `mergedInvocationCount`、`mergedEventCount` | 核对融合规模 |
| `usedFallbackKernelSelection` | 是否发生名称匹配降级 |
| `alignments` | 每次调用选中的外层事件、时间及评分 |
| `exceedsOuterKernelUs`（各 alignment 内） | 内部 span 超出外层 kernel 的时长 |
| `warnings` | 降级、Host 对齐及边界异常 |

## 支持范围与使用限制

采集范围以 native 调用和已接入端口为边界，同一模块中的其他 Torch 算子不自动进入内部时间线。

| 路径 | Profiler | Kernel / Task |
| --- | --- | --- |
| MegaMoE BF16 正反向 | `task`、`task_unfenced` | Kernel 调用边界；Task 按动态专家/token 视图采集。Pull 不将远端源地址当本地输入；协作 GMM 输出需选已满足依赖的下游输入 |
| MegaMoE MXFP8 正反向 | `task`、`task_unfenced`，Token Wave 调用还支持 `wave` | 尚不支持张量快照，启用 dump 会报错 |
| MegaMHC 正向 | 内部 task 时间线 | Kernel 调用输入、输出及已接入的工作张量；Task 连续 token 分块。不包含环形 X-cast workspace 和非连续 Sinkhorn cache |
| MegaMHC 反向 | 内部 task 时间线 | Kernel 包括归约后的参数梯度；Task 仅安全的 token 局部端口，协作累加的参数梯度只允许 Kernel |
| MegaGate native Route | AIV 流水 task | Kernel logits、bias、mask 和 native 结果；Task 已接入的 task 输入输出，按 worker 的 token 行分片采集，不包含内部 CANN workspace |
| MegaGate native RouteGrad | megakernel 内 task | Kernel 包括 ACLNN 后处理后的 `grad_logits`；Task 仅内部 task 的已接入输入，scatter/sqrt/softplus 后处理不属于该 task 序列 |
| MegaGate Torch fallback | 无内部 task 采集 | 不通过 native dump 采集，使用外层 Torch 诊断工具 |

MXFP8 重计算执行正向算子，因此 `direction` 本身不能区分普通 forward 与 recompute。
区分二者需要训练集成层附加阶段标签，内部接入方式见 [MegaMoE 辅助计算与诊断](design/mega_moe_design.md#辅助计算与诊断)。
所有模式都需要兼容的 Python/native 制品；新增组件的接入方式见
[诊断设计](design/diagnostics_design.md#组件接入)。

## 常见问题

| 现象 | 检查项 |
| --- | --- |
| `no completed ... window` | 是否完成 active 窗口、调用了边界 `step()`，或正常退出 context |
| trace 或快照为空 | 是否实际调用已接入路径；是否处于 NONE/WARMUP；筛选值是否匹配 |
| 时间线零散或启动有大空洞 | 是否使用业务等价 shape、完成真实 warmup，以及必要的同步与 rank barrier |
| 未知 SoC | 当前 device name 是否有已知 system counter 频率映射；不要猜测频率换算 |
| dropped records | 记录容量由当前队列计算；需核对配置与设备执行是否一致，不能通过 `max_pending_calls` 修复 |
| Task 缺少筛选或不支持端口 | 检查必需筛选及组件 Task 支持范围 |
| Task 超预算 / CPU 内存增长 | 分别减少单次 Task 对象或缩短窗口；Task 设备预算不约束窗口 CPU 总量 |
| 输出窗口已存在 | 使用新目录；保留旧结果，不自动覆盖或续写 |
| 硬链接失败 | Kernel 输出文件系统需支持同目录树内硬链接 |
| merge 无匹配或告警 | 核对同次运行、rank/device、pattern/index/pid、invocation 顺序及是否误选 Host wrapper |
| context 冲突 | 同一进程只允许一个活动诊断 session，Profiler 与 dump 分次运行 |

排查实现或补充接入时阅读[诊断设计](design/diagnostics_design.md)；执行验证的环境与入口集中维护在
[测试指南](../tests/README.md)。
