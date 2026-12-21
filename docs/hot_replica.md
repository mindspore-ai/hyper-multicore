# HotReplica

HotReplica（热点专家副本）根据本次 MoE 路由负载，在空闲 EP rank 上临时复制热点专家权重并分担其 token 计算，从而降低最繁忙 rank 的执行耗时。它不改变逻辑专家、Top-K 语义或参数归属：专家参数、优化器状态与 checkpoint 仍归原属 rank，训练梯度归回原属专家。算法及执行协议见 [HotReplica 设计](design/hot_replica_design.md)，基础接口见 [MegaMoE](mega_moe.md)。

## 快速开始

在多 rank BF16 MegaMoE 中通过实验性调优配置启用（下例假设 EP 组及模型参数已初始化）：

```python
from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions

experts = MegaMoeExperts(
    hidden_size=512, intermediate_size=128, num_experts=4, top_k=2, ep_group=ep_group,
    tuning_options=MegaMoeTuningOptions(dispatch_mode="push", expert_placement=HotReplicaPlanner()),
)
```

`forward` 仍传入原属权重。配置 `expert_placement` 后，省略 `dispatch_mode` 时默认使用 Push，
也可显式选择 `"pull"`。省略 `expert_placement` 时使用原属路由。自动模式根据成本模型决定每次调用是否启用副本。

## 支持范围

| 特性 | Atlas A2系列产品 | Atlas A3系列产品 | Ascend 950PR&950DT系列产品 |
| --- | --- | --- | --- |
| BF16 HotReplica · Push / MTE | 不支持 | 支持 | 不支持 |
| BF16 HotReplica · Pull / MTE | 不支持 | 支持（需支持实际行数 GET 制品） | 不支持 |
| EIO / EOI 权重布局 | — | 支持 | — |
| BF16 / FP32 partial dW | — | 支持（需对应融合协议） | — |
| MXFP8 | — | — | EIO Push / Pull，精确或有界路由，32 Cube，HotReplicaPlanner 或 MoonEPPlanner |

要求显式 EP 组（至少 2 rank），各 rank 的有效配置必须一致。A3 BF16 需要 `ascend910_93` 和相应的融合梯度回传协议。

### Ascend 950 MXFP8

使用配套的 `ascend950` 制品。启动前全组设置 `HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable`。Ascend 950 默认使用 `mte_udma`。首次创建 SHMEM 通信组时，若已注册的 MegaMoE 层中有 MXFP8 HotReplica，默认使用 8 个 QP，适用于 `HotReplicaPlanner` 和 `MoonEPPlanner`。所有 rank 的[通信配置](shmem.md)须一致。

显式设置 `HYPER_MULTICORE_SHMEM_UDMA_QP_NUM` 可覆盖默认值。普通 MegaMoE 单独建组时默认 2 个 QP。后加入的层复用已有通信组的实际 QP 数，扩容保留原配置。

| `HYPER_MULTICORE_SHMEM_UDMA_QP_NUM` | Token 通信 | 权重预取和梯度回传 |
| --- | --- | --- |
| 2 | QP0 | QP1 串行处理全部 4 个分片 |
| 4 | QP0 | QP1、QP2、QP3、QP1 依次对应 4 个分片 |
| 5 | QP0 | QP1 到 QP4 |
| 8（默认）、16、32（索引 Push） | QP0、QP1 | QP2 到 QP5 |
| 8、16、32（其他路径） | QP0，可使用 QP5 | QP1 到 QP4 |

副本需要至少一个独立于 token 的 QP。显式使用 2 或 4 个 QP 时，多个分片会在同一个队列上串行传输。

```python
from hyper_multicore import MegaMoeNumericsOptions
experts = MegaMoeExperts(
    hidden_size=5120, intermediate_size=1792, num_experts=288, top_k=8, ep_group=ep_group, precision="mxfp8",
    numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32"),
    tuning_options=MegaMoeTuningOptions(route_mode="bounded_device", device_route_token_bound=4096,
        expert_placement=HotReplicaPlanner()),
)
```

EP48 时上例每卡有 6 个原属专家，默认接收倍率 1.25，每卡预留 5 个借入槽和 40960 行。显式指定 `device_route_receive_factor=2.0` 则预留 2 个借入槽和 65536 行。原属参数、TN 累加及返回的权重梯度均为 FP32。

### 有界 MXFP8 索引 Push

上例使用 UDMA、FC2 前加权和有界设备路由。`HotReplicaPlanner` 和 `MoonEPPlanner` 默认继承 [`aiv_bound` 预设](mega_moe.md#执行预设)，前向 X 使用 MXFP8 索引 Push，反向 dY 和输入重放 X 保持 BF16。切换前向精度和归并顺序可能改变输出和梯度。

需要保留原有 BF16 通信和归并顺序时，给 `MegaMoeExperts` 传入 `preset=None`，或在上例的 `MegaMoeTuningOptions` 中设置 `forward_dispatch_dtype="bf16"`。显式设置 `dispatch_mode="pull"` 时，目标卡读取源端排好的 BF16 行。

前向按逻辑 ID 生成索引，整专家执行默认在同一个核内交换计数、规划 K64 切分并生成物理偏移。每个来源只需对逻辑 ID 排序一次。前反向共用落位和索引，调用方无需判断路由是否均衡。全组无副本时没有权重或梯度跨卡传输，仍会进行规划、维护借入槽和完成事件。

设置 `fuse_route_metadata=False` 时先独立完成设备规划，再发射索引 Push。Token Wave 使用此方式，需显式设置 `forward_dispatch_dtype="mxfp8"` 并开启输入重放。给定形状的规划临时空间超过核内预算时，默认自动使用独立设备路径，显式要求融合会报错。

### 训练时的通信精度

下表适用于保留反向状态的 MXFP8 专家。反向 dY 和输入重放 X 的精度分别由 `backward_dispatch_dtype` 和 `input_replay_dtype` 选择。两项均默认 BF16。

| 规划器与路径 | 前向 X | 反向 dY | 输入重放 X |
| --- | --- | --- | --- |
| `HotReplicaPlanner` 有界索引 Push | MXFP8（预设默认） | BF16 或 MXFP8 | BF16 或 MXFP8 |
| `MoonEPPlanner` 有界索引 Push | MXFP8（预设默认） | BF16 或 MXFP8 | BF16 或 MXFP8 |
| 两种规划器的 BF16 前向、精确路由或 Pull | BF16 | BF16 | BF16 |

两种规划器都支持[选择性重算](#训练与资源管理)。仅 `permute=True` 时重放输入。改用 MXFP8 传输 dY 或重放 X 会分别影响 dW2 或 dW1 的量化输入。关闭梯度记录时，非索引 Push 可在源端将 X 及其 scale 打包为 MXFP8，此优化与上表的训练通信选项独立。

### 融合本地共享专家

在 MXFP8 模式下，构造 `MegaMoeExperts` 时传入 `shared_intermediate_size`，每次调用传入 `shared_expert_weights=(gate_up, down)`。两份本地权重形状分别为 `[2 * I_s, H]` 和 `[H, I_s]`。共享专家直接处理本卡输入，其输出和输入梯度分别与路由结果相加。规划器只迁移路由专家。

可通过 [MegaMoE 共享专家调度](mega_moe.md#共享专家调度) 指定允许提前执行的阶段。`MegaMoeRecomputeOptions(shared="full")` 只重放共享专家的 FC1 和激活，反向需要当前的 FC1 前向权重。使用 `weight_grad_buffers` 时，依次为路由 gate/up、路由 down、共享 gate/up 和共享 down 提供四个独立 FP32 目标，累加掩码必须为零。

## 接口说明

`HotReplicaPlanner`、`MoonEPPlanner`、`BasePlanner`、`PlacementRequest`、`ExpertPlacement` 及 `MegaMoeTuningOptions` 均从 `hyper_multicore.experimental` 导入（实验接口）。

### HotReplicaPlanner

`HotReplicaPlanner(*, replica_slots_per_rank=None, cross_node_cost=None, preserve_token_order=False)`

| 参数 | 默认值 | 含义与约束 |
| --- | --- | --- |
| `replica_slots_per_rank` | `None` | 每 rank 副本槽上限；Host 规划默认等于每 rank 原属专家数 L，显式值须为 1..L 整数（上限而非每次实际副本数）。 |
| `cross_node_cost` | `None` | 跨节点副本传输相对成本倍率（`None` 等同 1.0，须为有限正数，非带宽限制）。 |
| `preserve_token_order` | `False` | 仅 Ascend 950 MXFP8 可设为 `True`。每个物理槽按来源 rank、源 token、TopK 位置保序，仍可分批传输。所有 EP rank 需取相同值。 |

接收倍率统一在 `MegaMoeTuningOptions.device_route_receive_factor` 设置。内置 `HotReplicaPlanner` 接受不小于 1.0 的有限数，步长为 0.01。全组使用相同配置。倍率只控制目标卡接收行数，源卡输入上界由 `device_route_token_bound` 指定。

A3 BF16 使用默认的 `route_mode="exact"` 和 Host 规划。Ascend 950 MXFP8 使用设备规划，规则如下。

- 只设置 `expert_placement=HotReplicaPlanner()` 时，精确和有界模式均按 1.25 倍规划。`cross_node_cost` 仅接受默认值或 1.0。
- 省略槽数时，从 1 到 L 取首个满足[容量条件](design/hot_replica_design.md#mxfp8-设备规划)的槽数，找不到时按 L 个槽尝试规划。每卡 6 个原属专家时，倍率 2.67、2.0、1.5、1.25 分别预留 1、2、3、5 个槽。
- 只提供 `replica_slots_per_rank` 时，执行器反推满足条件的最小倍率。每卡 6 个原属专家时，1、2 个槽分别对应 2.67、1.69。同时显式设置两项时，保留指定的两项预算。过紧组合可能无解。
- 两种路由均支持各卡输入长度不同。常规规划目标为 `ceil(T × factor / P)`，T 是本轮全组按 Top-K 展开后的行数，P 是 EP 大小。
- 默认 `route_mode="exact"` 时不传 `device_route_token_bound`。设备规划后，主机读取物理路由摘要，按实际输入和接收量准备空间。调用可能触发同步和 SHMEM 扩容。
- `route_mode="bounded_device"` 必须指定每卡源 token 上界 `B = device_route_token_bound`。接收硬限为 `ceil(B × top_k × factor)`，不使用对齐填充。稳态无需将路由计数读回主机。
- 极小输入可能无法在本轮目标内完成 K64 切分。常规规划和多槽修复均未能满足本轮目标时，设备可在预留硬限内将本轮目标提高到 K64 修复所需行数。例如每卡 6 个原属专家且只设置倍率 2.0 时，该值为 768 行。拓扑受限、预留不足或过紧配置仍可能触发设备错误。不会丢弃 token 或转为 Host 规划。有界模式不会根据本轮接收量扩容。

需要比较行序时，可用 `HotReplicaPlanner(preserve_token_order=True)`。同一组输入计数下，开关不改变专家选择、槽号或每槽物理行数。默认允许将来自多个 rank 的完整 64 行分组分摊到两批。Pull 等已经按来源顺序执行的路径无需调整。对照 PanGu 原生落位时请使用 `MoonEPPlanner()`，两个规划器的专家选择和切分配额可能不同。

有界索引 Push 的 `aiv_bound` 预设按逻辑专家 ID 升序归并输出和 dX。非索引路径在支持的 BF16 Top8 归约形状上（隐藏维度为 64 的倍数且不超过 5120，偏移可用 32 位表示），两个设备规划器都按选择 0 到 7 的顺序以 FP32 累加并转为 BF16。该规则用于 FC2 前乘时的输出和反向 dX，独立于保序开关。FC2 后乘的加权输出仍走原有路径。

Host 规划省略倍率时按成本自动决策。显式设置倍率后，每卡硬上限为 `ceil(T × factor / P)`。原属峰值超限时，必须找到并执行满足限制的布局，即使净收益非正，找不到则报错。

### 独立 K64 设备规划

只需要专家配额时，可以复用 HotReplica 的设备规划，交给调用方完成权重、梯度和 token 通信。每个设备创建一次规划器，后续各层在同一流上复用。此接口不创建进程组、通信窗口或专家权重池。

```python
from hyper_multicore.experimental import HotReplicaPlanner

planner = HotReplicaPlanner(replica_slots_per_rank=2).bind_device(
    ep_size=8, num_experts=16, top_k=6, hidden_size=5120,
    token_bound=4096, receive_factor=1.3, device=counts.device,
)
placement = planner.plan(counts, rank)
physical_counts = placement.dispatch_counts
guest_ids = placement.copies_by_rank
```

- 各卡提供相同的 INT32 设备矩阵 `counts[来源卡, 逻辑专家]`。调用方应先验证每行来自不重复的 Top-K 选择，行和等于本卡 token 数乘 K，且 token 数不超过上界。K 取值为 1 到逻辑专家数。使用已有通用 K64 算子，不使用 Top8 专用归约。
- `physical_counts` 每行按目标卡排列，卡内依次是原属专家、借入槽。`guest_ids[目标卡, 借入槽]` 为逻辑专家号，空槽为 -1。空槽可以在有效槽之前。两项输出均留在设备上，调用方负责将配额映射回 token。
- 按整数百分比指定接收倍率。实际接收受全组平均负载和工作区上限约束。过小的倍率或不可达的拓扑可能无法满足 K64 切分。默认拓扑假设单机全互通，其他拓扑应显式传入 `rank_nodes` 和 `mte_edges`。

### MoonEPPlanner

在 Ascend 950 上与 PanGu MoonEP 做逐位对照时，设置 `expert_placement=MoonEPPlanner()`。该策略只使用 MegaMoE 的设备计数、规划与通信资源，无需安装 PanGu 或额外创建通信窗口。以下示例使用 EP8，每卡 6 个原属专家。

```python
from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
from hyper_multicore.experimental import MegaMoeTuningOptions, MoonEPPlanner

experts = MegaMoeExperts(
    hidden_size=5120, intermediate_size=1792, num_experts=48, top_k=8,
    precision="mxfp8", ep_group=ep_group,
    numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32"),
    tuning_options=MegaMoeTuningOptions(
        expert_placement=MoonEPPlanner(), route_mode="bounded_device",
        device_route_token_bound=4096, dispatch_mode="push", forward_dispatch_dtype="bf16"),
)
```

- 所有 EP rank 选用相同策略。要求 MXFP8、Top8、FC2 前乘、FP32 权重梯度，以及 64 对齐且不超过 5120 的隐藏维度。
- Push 和 Pull 均支持。每卡保留与原属专家数相同的借入槽，保留空槽位置。倍率不改变专家选择、借槽、行序或归约顺序。
- 上例显式指定 BF16，以便和使用 BF16 通信的 PanGu 对照。使用 UDMA 时，去掉 `forward_dispatch_dtype="bf16"` 即采用默认的 MXFP8 索引 Push。通信精度变化可能影响逐位对齐。
- 整专家索引调度下，`aiv_bound` 默认融合路由元数据。设置 `fuse_route_metadata=False` 可改用独立设备规划。两条路径都按原始 Top8 顺序归约，不接受 `token_reduction="expert_order_fp32"`。
- 有界模式默认根据源上界、Top-K 和原属专家数自动预留。记 `M = device_route_token_bound × top_k`，每卡原属专家数为 L。若 `M < 192 × L` 则预留 M 行，否则预留 `M + 127 × L` 行。上例每卡上限为 33530 行，工作区再按计算块对齐。推导见[设备规划](design/hot_replica_design.md#moonep-均衡策略)。
- 显式设置 `device_route_receive_factor` 时，有界接收硬限改为 `ceil(M × factor)`，不额外补齐安全余量。倍率须为不小于 1.0 的有限数。1.0 可能不足以容纳均衡容差和切分取整。超过上限或预取边不可达时会报错。
- 切换到 `route_mode="exact"` 时，省略源上界和接收倍率，按实际落位准备工作区。
- 规划器按来源顺序分配连续区间。输出和 dX 按八个选择的顺序做 FP32 累加，最后转为 BF16。额外槽位会增加显存占用。策略细节见[设备规划](design/hot_replica_design.md#moonep-均衡策略)。
- 逐位对照还需要相同的原生规划规则、初始权重、输入、路由概率、激活参数和确定性设置。不同模型、训练配置和运行时版本应分别验证。

### 与 MegaMoE 配置的关系

| 配置 | 含义 |
| --- | --- |
| `MegaMoeTuningOptions.expert_placement` | `None`（默认）关闭，或传入 `HotReplicaPlanner` / `MoonEPPlanner`（仅 A5 MXFP8）/ 自定义 `BasePlanner`（仅 A3 BF16）。 |
| `MegaMoeTuningOptions.replica_bank` | `"shared"`（默认）串行借用兼容副本缓冲区；`"dedicated"` 独占缓冲区（须同时设置 planner）。 |
| `MegaMoeTuningOptions.dispatch_mode` | `"push"` 源端写入或 `"pull"` 目标端读取；结果合并均使用 PUT。 |
| `MegaMoeNumericsOptions.partial_weight_grad_dtype` | A3 的 `None` / `"native"` 使用 BF16 partial，`"float32"` 使用 FP32 partial。A5 活跃训练副本使用 FP32 partial。 |

其他数值与调度选项见 [MegaMoE 接口](mega_moe.md#接口说明)。融合副本步使用逐专家任务，不使用同阶段专家批处理以保留独立投影就绪依赖。

### A3 BF16 自定义放置策略

继承 `BasePlanner` 实现 `plan(request)`，带参策略须覆写 `configuration_key()` 返回 EP 组一致的稳定字符串（不含 rank 局部或可变状态）。所有 rank 对同次请求须返回相同 `ExpertPlacement` 或同返 `None`。

- `PlacementRequest`（只读 Host 数据）：`counts_by_source`（P×E 逻辑计数）、`maximum_received`、`total_rows`、`rank`、`hidden_size`、`intermediate_size`、`cube_cores`、`training`、`checkpointing`（checkpoint 首次无梯度前向按训练合同处理）、`ordinary_receive_capacity`（已提交普通 Push workspace 行数或 `None`，非硬上限）、`apply_probs_before_fc2`、`rank_nodes`（空 tuple 表示未提供拓扑）、`dispatch_mode`、`transport_engine`、`device_route_receive_factor`（默认 `None`）。
- `ExpertPlacement`：`copies_by_rank`（P×G 副本槽到全局逻辑专家 ID，`-1` 为空槽，宽度一致）与 `dispatch_counts`（P×`P*(L+G)` 逐 source 配额，空槽须为 0）。例（EP=2, E=4, rank 1 放专家 0 副本将 12:2 调为 7:7）：

```python
ExpertPlacement(copies_by_rank=((-1,), (0,)), dispatch_counts=((3, 0, 0, 1, 0, 3), (4, 0, 0, 1, 0, 2)))
```

执行器校验逐 source 守恒、槽映射与 EP 全组一致性，并完成 token 映射；自定义 planner 不分配设备资源或执行通信。

## 训练与资源管理

A5 MXFP8 可使用[训练框架回调](mega_moe.md#训练框架回调)换出 FC1 输出，或直写原属专家的两个 FP32 权重梯度目标。直写要求累加掩码为零，副本归并与原属梯度使用同一目标，提交回调排在归并之后。

A5 MXFP8 默认保存反向所需的中间结果。显存紧张时，可给 `MegaMoeExperts` 传入 `recompute_options=MegaMoeRecomputeOptions(activation=True, permute=True)`，两个选项可以单独开启。融合共享专家时，两项路由重算均可与共享专家的 `shared="none"`、`"activation"` 或 `"full"` 组合。输入重放沿用本次前向的物理路由，额外执行一次 Dispatch。Push 将这次通信和列量化放进反向图，用独立的 BF16 接收区让 X 和 dY 同时在途，所需对称内存按每个工作区的接收行数上限 × 隐藏维度 × 2 字节计算。Pull 仍在反向图启动前重放。共享专家选择 `"full"` 时，反向还需提供共享 FC1 的前向权重。

- `activation=True` 保留 FC1 输出，在反向重做 SwiGLU 和列轴量化。使用 FC2 前概率加权时，同时恢复计算概率梯度所需的未加权激活。
- `permute=True` 保留本地输入，在反向按前向的映射和分段多做一次 Dispatch 与输入列轴量化。通信开销随实际路由变化。

[选择性重算](mega_moe.md#选择性重算)沿用本次前向的副本落位和接收上限。`bounded_device` 不需要为此读回行数，`exact` 保留原有的前向摘要读取。整层 checkpoint 重新进入前向时仍会重新规划。原属参数及优化器状态留在原属 rank。
所有 rank 必须满足预留空间和可达性约束。训练中使用固定顺序归并 FP32 权重梯度，切分可能改变浮点累加顺序。

### A3 BF16 的资源与重算

- **梯度精度与参数归属**：各物理槽完成本地 token 归约后写出 BF16 或 FP32 partial，由原属 rank 以 FP32 固定顺序归并并转回参数梯度 dtype；两种配置物理 guest 上限均为 L。FP32 partial 避免归并前 BF16 舍入但增加缓冲区开销；不同分片/精度不承诺与普通路径逐位一致。
- **内存与回退**：普通与副本路径共用物理 workspace，兼容串行层可[共享执行资源](mega_moe.md#资源共享与关闭)。
  `replica_bank` 控制副本缓冲区策略。可选副本布局超出 `HYPER_MULTICORE_SHMEM_HEAP_SIZE`，或缺少本次训练所需的融合梯度回传协议时，
  可回退到原属布局。原属布局仍须满足堆预算和接收硬约束。强制布局失败、设备或输入校验失败会报错。
- **激活重算**：重算需与原前向协调布局（当前内部适配，尚未在 `experimental` 导出）：

```python
from torch.utils.checkpoint import checkpoint
from hyper_multicore.modules.mega_moe.hot_replica.checkpoint import ReplayCheckpoint, wrap_checkpoint

replay = ReplayCheckpoint(parameter_version)  # 非重入：每次调用新建
output = checkpoint(block, x, use_reentrant=False, context_fn=replay.contexts)
output = checkpoint(wrap_checkpoint(block, parameter_version), x, use_reentrant=True)  # 重入
```

`parameter_version` 返回原属参数逻辑版本（相同版本表示参数未更新，不可简单用 FSDP 临时地址代替）。原前向与重算须保持有序 Top-K IDs、执行流、诊断模式及 `tokens_per_expert` 传参方式一致。非重入重算无法在 EP 组确认原布局时报错；重入模式未命中时可重新规划。权重/激活复用需满足各自版本与预算条件。

## 诊断、验证与旧接口迁移

- 原属路径按普通 MegaMoE 采集 [Profiler](diagnostics.md#采集任务时间线) 与 [Tensor Dump](diagnostics.md#采集张量快照)；活跃副本支持 Profiler、暂不支持前向 Tensor Dump（已提交前向的 backward-only dump 会跳过并记录日志）。内部统计见 [HotReplica 设计](design/hot_replica_design.md#资源重算与诊断)。
- 性能验证应在代表性负载预热后对比无 planner、planner 选原属、活跃副本三路径的完整前反向与 Host 规划开销。
- 旧独立 Native EP `HotReplica`、`plan_native()`、`source_token_bound`、顶层 `MegaMoePlacementOptions` 及 `MegaMoeExperts(expert_placement=...)` 已退役，统一改用 `MegaMoeTuningOptions(expert_placement=...)`。
