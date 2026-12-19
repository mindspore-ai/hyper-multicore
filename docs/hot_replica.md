# HotReplica

HotReplica 根据本轮路由负载，在有余量的 EP rank 上临时复制专家并分担计算。模型仍提供原始 Top-K、概率和本卡的原属权重。参数、优化器状态与 checkpoint 留在原属 rank，反向把借入部分的梯度归还给它。算法及执行协议见 [HotReplica 设计](design/hot_replica_design.md)，基础接口见 [MegaMoE](mega_moe.md)。

## 快速开始

下面以 BF16、每卡 8 个原属专家为例。需要已初始化的 EP 组，且所有成员使用同一份配置。

```python
import torch.distributed as dist

from hyper_multicore import HotReplicaPlanner, MegaMoeExperts, MegaMoeRoutingOptions

experts = MegaMoeExperts(
    hidden_size=3584, intermediate_size=1792, num_experts=8 * dist.get_world_size(ep_group),
    top_k=8, ep_group=ep_group,
    routing_options=MegaMoeRoutingOptions(planner=HotReplicaPlanner(), token_bound=4096),
)
```

`token_bound` 是每卡每次调用在 Top-K 展开前的最大 token 数。可变长度输入可共用同一上界。省略时按本轮实际落位申请空间，需要读取设备摘要。省略 `planner` 时使用普通专家路由。若用本例做普通 BF16 基线，请同时省略 `planner` 和 `token_bound`，普通 BF16 仅支持精确路由。所有反向完成后，在各 rank 上按相同顺序调用 `experts.close()`。

## 支持范围

两种内置规划器均通过 `MegaMoeRoutingOptions` 使用设备规划。自定义 Host 策略另见 [A3 BF16 自定义放置策略](#a3-bf16-自定义放置策略)。

| Eager 能力 | Atlas A3 BF16 | Ascend 950 BF16 | Ascend 950 MXFP8 |
| --- | --- | --- | --- |
| `HotReplicaPlanner` / `MoonEPPlanner` | 两者 | 两者 | 两者 |
| 精确 / 有界，Push / Pull | 支持 | 支持 | 支持 |
| 路由权重布局 | EIO、EOI | EIO、EOI | EIO |
| 权重梯度部分和 | BF16、FP32 | FP32 | FP32 |
| 输入重放、激活重算 | 可独立启用 | 可独立启用 | 可独立启用 |
| 融合本地共享专家及其重算 | — | — | 支持 |
| 自定义 `BasePlanner` | Host 精确路径 | — | — |

要求显式 EP 组，至少两个 rank。Atlas A2 不支持 HotReplica。三条路径都要求对应 SoC 的构建产物和 K64 容量修复算子。基础 MegaMoE 的形状、拓扑和激活约束仍适用。两种内置规划器默认使用 Push，也可以显式选择 `dispatch_mode="pull"`。

### BF16 设备规划

Atlas A3 需要 `ascend910_93`、MTE 和设备放置制品，Pull 还需要按实际行数 GET。Ascend 950 需要支持 FP32 梯度回传的 `ascend950` 制品。BF16 设备规划要求 EP 组内任意两卡可直接通过 MTE 访问副本，每卡原属专家数至多 64，并满足[设备角色表的容量限制](design/hot_replica_design.md#bf16-权重与重放)。输入、Dispatch 和激活采用 BF16。激活重算沿用前向的 SwiGLU 裁剪参数或 SiTUGLU 参数。每种权重布局对应的逻辑维度和调用方式见 [MegaMoE 接口](mega_moe.md#接口说明)。

同一组参数可以用 BF16 根张量，也可以在启用 FP32 权重梯度时提供两个 FP32 根张量。A3 默认使用 BF16 部分和，设置 `MegaMoeNumericsOptions(partial_weight_grad_dtype="float32")` 可改用 FP32。Ascend 950 设备副本默认使用 FP32 部分和，显式选择 `"native"` 会报错。每个原属专家以 FP32 归并并写回参数梯度对应的数据类型。

### Ascend 950 MXFP8

使用含 K64 容量修复的 `ascend950` 制品。启动前全组设置 `HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable`、`HYPER_MULTICORE_SHMEM_DATA_ENGINE=mte_udma`、`HYPER_MULTICORE_SHMEM_UDMA_QP_NUM=8`。支持 5、8、16 或 32 个 QP。5 个 QP 时，QP0 传 token，QP1 到 QP4 用于副本。配置 8、16 或 32 个 QP 时，索引 Push 用 QP0 和 QP1 传 token，副本使用 QP2 到 QP5。原有整专家副本队列保留 QP1 到 QP4，token 可使用 QP0 和 QP5。[本地路由](shmem.md) 默认使用 `auto`。

```python
from hyper_multicore import (
    HotReplicaPlanner, MegaMoeExperts, MegaMoeNumericsOptions,
    MegaMoeRecomputeOptions, MegaMoeRoutingOptions,
)

experts = MegaMoeExperts(
    hidden_size=5120, intermediate_size=1792, num_experts=288, top_k=8, ep_group=ep_group, precision="mxfp8",
    numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
    routing_options=MegaMoeRoutingOptions(
        planner=HotReplicaPlanner(), token_bound=4096,
        forward_dispatch_dtype="mxfp8", backward_dispatch_dtype="bf16", input_replay_dtype="mxfp8",
    ),
    recompute_options=MegaMoeRecomputeOptions(permute=True, activation=True),
)
```

EP48 时上例每卡有 6 个原属专家，默认接收倍率 1.25，每卡预留 5 个借入槽和 40960 行。显式指定 `receive_factor=2.0` 则预留 2 个借入槽和 65536 行。原属参数、TN 累加及返回的权重梯度均为 FP32。

### 有界 MXFP8 索引 Push 和 Pull

上例使用 UDMA 和 FC2 前加权。两种内置规划器在新入口下均可继承 [`aiv_bound` 预设](mega_moe.md#执行预设)。满足索引条件时，整专家和 Token Wave 的前向 X 均默认传 MXFP8，反向 dY 和输入重放 X 默认传 BF16。上例显式选择 MXFP8 重放，以复用前向量化表示。改成 BF16 前向或关闭 `permute` 重算时，请同时省略 `input_replay_dtype`。

整专家调度下的有界索引 Push 和 Pull 可在核内交换计数、规划切分并生成物理偏移。前反向共用落位，调用方无需检查路由是否均衡。全组无副本时没有权重或梯度的跨卡传输，仍会进行规划、维护借入槽和完成事件。

设置 `MegaMoeTuningOptions(fuse_route_metadata=False)` 可将设备规划与索引执行分开。精确模式和 Token Wave 使用独立规划。融合所需临时空间超过核内预算时，默认转用独立设备规划，显式要求融合会报错。

### 训练时的通信精度

| 执行路径 | 前向 X | 反向 dY | 输入重放 X |
| --- | --- | --- | --- |
| BF16 计算，Push 或 Pull | BF16 | BF16 | BF16 |
| MXFP8 计算，索引 Push 或 Pull | BF16 或 MXFP8 | BF16 或 MXFP8 | BF16，或沿用前向 MXFP8 |
| MXFP8 计算，非索引 Push 或 Pull | BF16 | BF16 | BF16 |

- 索引 Dispatch 需要 MXFP8 计算、UDMA 和 FC2 前加权。`forward_dispatch_dtype` 与 `backward_dispatch_dtype` 分开设置。切换 dY 精度可能改变 dW2 的量化输入。
- `input_replay_dtype="mxfp8"` 要求 `permute=True` 且前向使用 MXFP8 Dispatch。用原始 BF16 X 重放会重新生成列表示，dW1 可能不同。对比 Push 和 Pull 时应固定三项精度。
- `preset=None` 下，`HotReplicaPlanner` 可通过 `token_reduction="expert_order_fp32"` 选择索引执行并传输 BF16 行。`MoonEPPlanner` 保留原始 Top-K 顺序。关闭梯度记录时，非索引 Push 可在源端将 X 及其 scale 打包为 MXFP8，此优化与上表的训练通信选项独立。

Token Wave 在专家内按 256 或 512 行分块。用 `MegaMoeSchedulerOptions(policy="token_wave")` 选择调度，方向与三项精度仍由 `routing_options` 指定。两种内置规划器在索引路径上均支持分块。切换分块时，`routing_options` 继承的通信精度与归约顺序保持不变。若显式选择前向 MXFP8 并关闭输入重算，前向会保留反向 dW1 需要的列表示。

比较整专家与 Token Wave 时请同时固定三项通信精度和 `MegaMoeNumericsOptions.token_reduction`。传入 `routing_options` 时，普通路由和 `HotReplicaPlanner` 在 `aiv_bound` 索引执行下默认按专家号归约，整专家和 Token Wave 相同。`preset=None` 或仅使用旧调优入口的 Token Wave 默认按 Top-K 顺序归约。两种顺序都可确定性执行，浮点加法顺序不同仍可能产生舍入差异。选用 `"default"` 可以与 `MoonEPPlanner` 保持相同的归约顺序。

### 融合本地共享专家

在 MXFP8 模式下，构造 `MegaMoeExperts` 时传入 `shared_intermediate_size`，每次调用传入 `shared_expert_weights=(gate_up, down)`。两份本地权重形状分别为 `[2 * I_s, H]` 和 `[H, I_s]`。共享专家直接处理本卡输入，其输出和输入梯度分别与路由结果相加。规划器只迁移路由专家。

可通过 [MegaMoE 共享专家调度](mega_moe.md#共享专家调度) 指定允许提前执行的阶段。`MegaMoeRecomputeOptions(shared="full")` 只重放共享专家的 FC1 和激活，反向需要当前的 FC1 前向权重。使用 `weight_grad_buffers` 时，依次为路由 gate/up、路由 down、共享 gate/up 和共享 down 提供四个独立 FP32 目标，累加掩码必须为零。

## 接口说明

从 `hyper_multicore` 导入 `MegaMoeRoutingOptions`、`HotReplicaPlanner` 和 `MoonEPPlanner`。内置规划器的旧具名导入仍可用。`BasePlanner`、`PlacementRequest`、`ExpertPlacement` 和 `MegaMoeTuningOptions` 保留在 `hyper_multicore.experimental`。

### MegaMoeRoutingOptions

| 参数 | 省略时的行为 | 用途 |
| --- | --- | --- |
| `planner` | 普通路由 | 选择 `HotReplicaPlanner()` 或 `MoonEPPlanner()` |
| `token_bound` | 精确路由 | 指定正整数后启用有界设备路由 |
| `receive_factor` | 按规划器确定 | 控制接收预算，范围见下文 |
| `dispatch_mode` | 启用副本时为 Push | `"push"` 由源端写入，`"pull"` 由目标端读取 |
| `forward_dispatch_dtype` | 按执行预设 | 前向 X 的通信精度 |
| `backward_dispatch_dtype` | 按执行预设 | 反向 dY 的通信精度 |
| `input_replay_dtype` | 按执行预设 | 选择性重算时的 X 通信精度 |

`token_bound` 限制每卡实际输入行数。调度按计算块对齐输入行数，接收硬限仍用未对齐的 `token_bound` 计算。Pull 可以通过 `MegaMoeTuningOptions(initial_capacity_factor=...)` 多预留工作区。额外空间不增加可接收行数，也不改变调度分块。

路由选项与两种内置规划器都是不可变的配置对象。可以在加载 Torch 之前构造它们，复制配置后仍能按字段比较。需要改变一个选项时，可用 `dataclasses.replace` 创建新配置。

同一个模块使用一套路由配置。`routing_options` 可以与 `tuning_options` 的调度、诊断和副本缓冲区选项组合。若 `tuning_options` 中的规划器、路由模式、token 上界、接收倍率、方向或通信精度偏离该字段的默认值，构造时会报冲突。显式传入默认值与省略等效。例如，旧字段 `route_mode="exact"` 仍允许新接口通过 `token_bound` 启用有界路由。

### HotReplicaPlanner

`HotReplicaPlanner(*, replica_slots_per_rank=None, cross_node_cost=None, preserve_token_order=False)`

| 参数 | 默认值 | 含义与约束 |
| --- | --- | --- |
| `replica_slots_per_rank` | `None` | 每卡借入槽上限，可选 1 到每卡原属专家数 L |
| `cross_node_cost` | `None` | 设备规划只接受默认值或 1.0。旧 Host 策略可指定有限正数作为相对传输成本 |
| `preserve_token_order` | `False` | 要求每个物理槽按来源 rank、源 token、Top-K 位置保序。只对允许分批调整行序的布局有影响 |

所有 EP 成员使用相同的预算。`receive_factor` 至少为 1.0，步长为 0.01。设 P 为 EP 大小，T 为本轮全组按 Top-K 展开后的行数，B 为源 token 上界。

- 同时省略倍率和槽数时采用 1.25 倍。只指定倍率时，从 1 到 L 取首个满足[容量条件](design/hot_replica_design.md#设备规划)的槽数，找不到时按 L 个槽尝试。每卡 6 个原属专家时，倍率 2.67、2.0、1.5、1.25 分别预留 1、2、3、5 个槽。
- 只提供槽数时，执行器反推满足条件的最小倍率。每卡 6 个原属专家时，1、2 个槽分别对应 2.67、1.69。同时显式指定两项时保留两项约束，过紧的组合可能无解。
- 常规规划目标为 `ceil(T × factor / P)`。精确和有界都支持各卡 token 数不同，包含空卡。精确模式按设备落位后的实际接收量准备空间。
- 有界模式的接收硬限为 `ceil(B × top_k × factor)`，不含对齐填充。预热完成后无需读回路由计数。小输入可能无法在本轮目标内完成 K64 切分。常规规划和多槽修复均未能满足目标时，设备可在硬限内提高本轮目标。拓扑受限或预算不足时会报错，所有 token 均须保留。
- `preserve_token_order=True` 固定每个物理槽的行序，保持同一组计数的专家选择、槽号和行数。已有序的路径无需调整。物理行序和输出归并顺序分别控制。通过 `routing_options` 使用 `aiv_bound` 索引路径时，整专家和 Token Wave 默认按逻辑专家 ID 升序归并，切换规划器或执行预设时应核对数值。

### MoonEPPlanner

`MoonEPPlanner()` 使用 MoonEP 的均衡、槽位和顺序归约规则。执行仍由 MegaMoE 完成。每卡预留 L 个借入槽。示例采用 BF16 训练通信，便于按相同精度对照原生实现。

```python
from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRoutingOptions, MoonEPPlanner

experts = MegaMoeExperts(
    hidden_size=5120, intermediate_size=1792, num_experts=288, top_k=8, ep_group=ep_group, precision="mxfp8",
    numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
    routing_options=MegaMoeRoutingOptions(
        planner=MoonEPPlanner(), token_bound=4096, dispatch_mode="pull",
        forward_dispatch_dtype="bf16", backward_dispatch_dtype="bf16",
    ),
)
```

- 要求 `apply_probs_before_fc2=True`、隐藏维度为 64 的正整数倍、`1 ≤ top_k ≤ 512`，并满足普通路由的专家数和偏移约束。输出和 dX 按 token 的原始选择顺序在 FP32 中累加，最后转为 BF16。不接受 `token_reduction="expert_order_fp32"`。
- 精确模式省略 `token_bound` 和 `receive_factor`。有界模式令 `M = token_bound × top_k`。若 `M < 192 × L`，预留 M 行，否则预留 `M + 127 × L` 行。上例在 EP48 下每卡上限为 33530 行，工作区按计算块对齐。推导见[均衡策略](design/hot_replica_design.md#moonep-均衡策略)。
- 有界模式可以显式指定不小于 1.0 的有限 `receive_factor`，硬限改为 `ceil(M × factor)`，不再补安全余量。倍率 1.0 可能不足以容纳均衡容差和切分取整。超过上限或预取边不可达时会报错。
- 对照 PanGu 时还需保持对应版本的原生规划规则、初始权重、输入、概率、通信精度、激活参数和确定性设置一致。接口支持的 Top-K 范围不代表外部算子支持的范围，也不保证不同模型训练逐位一致。

### A3 BF16 自定义放置策略

使用 `MegaMoeTuningOptions(expert_placement=planner)` 配置自定义策略。继承 `BasePlanner` 实现 `plan(request)`，带参策略须覆写 `configuration_key()` 返回 EP 组一致的稳定字符串（不含 rank 局部或可变状态）。所有 rank 对同次请求须返回相同 `ExpertPlacement` 或同返 `None`。

- `PlacementRequest`（只读 Host 数据）：`counts_by_source`（P×E 逻辑计数）、`maximum_received`、`total_rows`、`rank`、`hidden_size`、`intermediate_size`、`cube_cores`、`training`、`checkpointing`（checkpoint 首次无梯度前向按训练合同处理）、`ordinary_receive_capacity`（已提交普通 Push workspace 行数或 `None`，非硬上限）、`apply_probs_before_fc2`、`rank_nodes`（空 tuple 表示未提供拓扑）、`dispatch_mode`、`transport_engine`、`device_route_receive_factor`（默认 `None`）。
- `ExpertPlacement`：`copies_by_rank`（P×G 副本槽到全局逻辑专家 ID，`-1` 为空槽，宽度一致）与 `dispatch_counts`（P×`P*(L+G)` 逐 source 配额，空槽须为 0）。例（EP=2, E=4, rank 1 放专家 0 副本将 12:2 调为 7:7）：

```python
ExpertPlacement(copies_by_rank=((-1,), (0,)), dispatch_counts=((3, 0, 0, 1, 0, 3), (4, 0, 0, 1, 0, 2)))
```

执行器校验逐 source 守恒、槽映射与 EP 全组一致性，并完成 token 映射；自定义 planner 不分配设备资源或执行通信。

## 训练与资源管理

A5 MXFP8 可使用[训练框架回调](mega_moe.md#训练框架回调)换出 FC1 输出，或直写原属专家的两个 FP32 权重梯度目标。直写要求累加掩码为零，副本归并与原属梯度使用同一目标，提交回调排在归并之后。

两种内置规划器均可使用 `MegaMoeRecomputeOptions(activation=True, permute=True)`，两个开关独立。设备路径按本次前向保留的物理映射和接收上限重放。重放不会再次调用规划器或交换计数。整层 checkpoint 重新进入前向时会重新规划。

- `activation=True` 保留 FC1 输出，在反向恢复激活。使用 FC2 前加权时还需要恢复概率梯度所需的未加权激活。
- `permute=True` 保留本地输入和重排映射，反向多执行一次 Dispatch。BF16 重放沿用前向的物理队列及接收完成依赖。MXFP8 还要恢复输入列表示。
- MXFP8 融合共享专家时，两项路由重算可与共享专家的 `shared="none"`、`"activation"` 或 `"full"` 组合。开启 `"full"` 后需在反向提供共享 FC1 的前向权重。
- 多个未完成反向的前向调用各自保留路由描述符。兼容的串行层可通过 `MegaMoeTuningOptions(replica_bank="shared")` 共享缓冲区，默认即为共享。选择 `"dedicated"` 将独占副本缓冲区。

设备路径在首次预留时计入必需的副本缓冲区。无借入边的调用仍保留已分配的空间。需同时考虑全部工作区、共享专家、参与反传的层数和 SHMEM 堆上限。数值对照应固定计算精度及物理切分，切分本身可能改变浮点加法顺序。

### A3 BF16 旧 Host 路径

旧入口 `MegaMoeTuningOptions(expert_placement=HotReplicaPlanner())` 在 BF16 精确模式默认走 Host，原有自定义策略也保留这条路径。有界模式、要求设备行序或选择 `MoonEPPlanner` 时使用设备规划。迁移到新接口时，BF16 内置规划器全部使用设备执行。

仅在 Host 规划的可选副本布局超出堆预算或缺少相应梯度协议时，可回到原属布局。原属布局仍须满足接收硬限。强制布局或设备规划失败会报错。Host 规划的整层 checkpoint 可通过下列内部适配保留重算记录。

```python
from torch.utils.checkpoint import checkpoint
from hyper_multicore.modules.mega_moe.hot_replica.checkpoint import ReplayCheckpoint, wrap_checkpoint

replay = ReplayCheckpoint(parameter_version)  # 非重入：每次调用新建
output = checkpoint(block, x, use_reentrant=False, context_fn=replay.contexts)
output = checkpoint(wrap_checkpoint(block, parameter_version), x, use_reentrant=True)  # 重入
```

`parameter_version` 返回原属参数逻辑版本（相同版本表示参数未更新，不可简单用 FSDP 临时地址代替）。原前向与重算须保持有序 Top-K IDs、执行流、诊断模式及 `tokens_per_expert` 传参方式一致。非重入重算无法在 EP 组确认原布局时报错；重入模式未命中时可重新规划。权重/激活复用需满足各自版本与预算条件。

## 诊断、验证与旧接口迁移

每个 EP 成员都要满足 `token_bound`，包括动态变长、重算和仅部分 rank 有输入的调用。首次调用时，绑定阶段会先交换本地参数检查结果。正常执行期间，有界路由在设备上检查长度、容量和协议。若运行中触发设备断言，应保留首个失败 rank 的日志，修正上界或输入后重启全组。

- 原属路径按普通 MegaMoE 采集 [Profiler](diagnostics.md#采集任务时间线) 与 [Tensor Dump](diagnostics.md#采集张量快照)；活跃副本支持 Profiler、暂不支持前向 Tensor Dump（已提交前向的 backward-only dump 会跳过并记录日志）。内部统计见 [HotReplica 设计](design/hot_replica_design.md#a3-bf16-host-资源重算与诊断)。
- 性能验证应在代表性负载预热后对比无 planner、planner 选原属、活跃副本三路径的完整前反向与 Host 规划开销。
- 使用旧 `MegaMoeTuningOptions(expert_placement=...)` 时，两种内置规划器在 MXFP8、UDMA、FC2 前加权下均可指定 Token Wave，即使 X 和 dY 都传 BF16。旧入口的 Wave 默认传 BF16，权重梯度部分和仍需显式指定 FP32。迁移到 `MegaMoeRoutingOptions` 时，若要沿用这些通信和归并设置，可同时选择 `preset=None`，或显式填写各方向精度和 `token_reduction`。
- 旧独立 Native EP `HotReplica`、`plan_native()`、`source_token_bound`、顶层 `MegaMoePlacementOptions` 及 `MegaMoeExperts(expert_placement=...)` 已退役，内置规划器改用 `routing_options=MegaMoeRoutingOptions(planner=...)`。旧 `device_route_token_bound` 和 `device_route_receive_factor` 分别对应 `token_bound` 和 `receive_factor`。
