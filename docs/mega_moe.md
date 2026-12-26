# MegaMoE

`MegaMoeExperts` 根据路由结果分发 token，执行专家计算并合并输出。它组织 Dispatch、专家计算和 Combine 的依赖，
让通信与计算在数据就绪后交叠。调用方管理 Router、专家参数及优化器。

## 用途与计算关系

路由专家执行 FC1、门控激活和 FC2，调用结果恢复到原 token 顺序。每个 token 的输出汇合其 Top-K 个专家的贡献。
模型如果包含共享专家，可以在支持的 MXFP8 配置下将共享专家一并交给同一个执行器。
概率加权位置、激活和梯度精度应与模型约定一致。

以下记专家输入为 X，gate/up 投影权重为 W1，down 投影权重为 W2。

| 阶段 | 计算与数据关系 |
| --- | --- |
| dispatch | 按专家归属传输路由后的输入行 |
| up_proj | U = X · W1，得到 gate/up 两个分支 |
| SwiGLU | A = silu(gate) · up；裁剪及概率加权由数值选项决定 |
| down_proj | Y = A · W2 |
| combine | 将结果返回源 rank，再按组件选定的概率语义恢复 token 输出 |

这里的矩阵表达省略了 dtype 转换与存储布局。EOI 使用相应转置解释；数值选项决定裁剪位置和
路由概率在 FC2 前还是之后参与计算，调度策略不改变这些数学选择。
每个 token 最终得到一个 H 维输出，汇合所选 K 个专家的贡献。

## 基本用法

先按[构建与安装](build.md)准备运行环境。以下示例使用已初始化的两成员 HCCL EP 组。
`hidden_states`、`topk_ids`、`topk_weights` 和当前本地权重均由模型提供。

```python
from hyper_multicore import MegaMoeExperts

experts = MegaMoeExperts(
    hidden_size=512,
    intermediate_size=128,
    num_experts=4,
    top_k=2,
    ep_group=ep_group,
)
output = experts(
    hidden_states,
    topk_ids,
    topk_weights,
    expert_weights=(gate_up_weight, down_weight),
)
```

所有 EP 成员以相同顺序参与前向及反向，包括本次输入为空的成员。
多层模型应在首次 forward 前让兼容且串行执行的 MoE 层[共享执行资源](#资源共享与关闭)。
完整初始化、前反向和退出步骤见[两卡示例](../examples/mega_moe_minimal.py)与[模型接入示例](../examples/README.md)。

## 接口说明

`MegaMoeExperts`、激活和数值配置及 `MegaMoeRecomputeOptions` 从 `hyper_multicore` 导入。
实验性执行选项从 `hyper_multicore.experimental` 导入。

| 构造参数 | 默认值 | 用途 |
| --- | --- | --- |
| `hidden_size` | 必填 | 输入及输出的隐藏维度 H |
| `intermediate_size` | 必填 | 每个路由专家的激活后宽度 I |
| `num_experts` | 必填 | 全局路由专家数 E，须能被 EP 组大小整除 |
| `top_k` | 必填 | 每个 token 选择的专家数 K。MXFP8 使用 FC2 前加权时，输出恢复要求 `top_k ≤ 512` |
| `ep_group` | `None` | HCCL EP 组。独立单进程可省略。分布式多进程需显式传入 EP 组，包括单成员子组 |
| `precision` | `"bf16"` | 专家计算精度，支持 `"bf16"`、`"mxfp8"`、`"block_fp8"` |
| `preset` | `"aiv_bound"` | [执行预设](#执行预设)。显式传入 `None` 时使用基础配置 |
| `activation` | `None` | 默认 SwiGLU。可传入[激活参数](#模型数学与数值语义) |
| `numerics_options` | `None` | 路由概率加权位置、正反向 Top-K 归并顺序及 partial dW 精度 |
| `recompute_options` | `None` | 默认保存前向状态。MXFP8 可配置[选择性重算](#选择性重算) |
| `tuning_options` | `None` | 选择[公开实验性配置](#公开实验性调优配置) |
| `shared_intermediate_size` | `None` | 设为共享专家的激活后宽度 (I_s) 时启用 MXFP8 共享专家，须为 64 的正整数倍 |

构造参数在实例生命周期内固定。EP 大小由 `ep_group` 推导，专家归属按组内 rank 顺序确定。

### 执行预设

`MegaMoeExperts(...)` 和 `MegaMoeExperts(..., preset="aiv_bound")` 等价。
[预设文件](../hyper_multicore/modules/mega_moe/presets/aiv_bound.yaml)随 wheel 安装。
每个进程在首个适用的执行器构造时读取一次。后续实例复用解析结果，前反向只使用已确定的配置。
文件按构造参数分组，`numerics_options` 管理归并顺序，`tuning_options` 管理通信和路由优化，
`tuning_options.scheduler` 管理调度。表中的值为实例构造完成后的有效值，选项对象中可继承的字段以 `None` 表示未指定。

`aiv_bound` 针对 AIV 计算受限的整专家 MXFP8 索引 Dispatch，需要 UDMA 和 FC2 前加权。
BF16 专家、非索引路径、Token Wave 和显式 `preset=None` 使用基础值。
模型决定是否融合共享专家、是否重算以及是否使用设备路由，预设不改变这些选择。

| 配置 | 基础值 | `aiv_bound` |
| --- | --- | --- |
| Dispatch 方向 | Pull，HotReplica 默认 Push | Push |
| Dispatch / Combine 分片行数 | 4096 / 4096 | 4096 / 4096 |
| 就绪窗口 / 路由优先 | 8 / 允许 | 8 / 允许 |
| 前向 X 通信 | BF16 | MXFP8 |
| 反向 dY / 输入重算通信 | BF16 / BF16 | BF16 / BF16 |
| 输出和 dX 归并 | `default` | `expert_order_fp32` |
| 有界设备路由 | 独立准备，接收系数 1.25 | 融合准备，接收系数 1.25 |
| 共享专家提前调度 | 后置 | 前向到 `down`，反向到 `dx` |
| 输入重算提前列量化 | 0 | 路由优先且窗口为 8 时取 2 |
| 反向通信 AIV 借核 | `default` | `swiglu_grad_quant` |

显式选项按字段覆盖预设，包括 `False`、`0`、`"bf16"` 和 `"default"`。
普通路由下，`MegaMoeTuningOptions(dispatch_mode="pull", forward_dispatch_dtype="bf16")` 只切换方向与 X 通信精度。
使用 [HotReplicaPlanner](hot_replica.md#有界-mxfp8-索引-push) 或 [MoonEPPlanner](hot_replica.md#moonepplanner) 时，仅有界设备路由的 MXFP8 索引 Push 继承此预设。省略方向与前向精度时默认选择该路径，显式选择 Pull 或 `forward_dispatch_dtype="bf16"` 时使用基础配置。MoonEPPlanner 的输出和 dX 始终按 Top8 选择顺序归约。
`priority.shared` 整张映射覆盖，传入 `{}` 使两个方向都后置。显式传入的非法组合仍会报错。

**迁移已有训练配置时请核对数值和容量。** 前向 X 通信从 BF16 切换为 MXFP8 后，FC1 及反向计算的输入可能变化。归并顺序也可能改变输出和 dX。
需要保留 BF16 通信与原归并时可使用 `preset=None` 再按需指定优化。
使用有界路由前请确认接收峰值。增大接收系数会增加接收缓冲区的显存占用。
若框架按缓冲区全容量换出激活，换入和换出的数据量也会增加。负载峰值难以估计时可使用精确路由。

### 输入与权重

设 `S` 为一个或多个 token 维度，`T=prod(S)` 为本 rank 的 token 数，
`e=E/EP` 为每 rank 的路由专家数。输入、路由张量及本地权重位于同一 NPU。

| `forward` 参数 | 形状或类型 | 用途 |
| --- | --- | --- |
| `hidden_states` | BF16 `[*S, H]` | 本 rank 的输入 token |
| `topk_ids` | INT32/INT64 `[T, K]` | 按展平 token 顺序排列的全局专家 ID，范围为 `[0, E)`，每行唯一 |
| `topk_weights` | 浮点 `[T, K]` | 与 ID 一一对应的路由权重，支持求梯度 |
| `expert_weights` | 二元组 | 当前本地 gate/up、down 权重，每次调用都传入 |
| `tokens_per_expert` | 可选 INT32/INT64 `[E]` | 当前 rank 按全局专家编号的精确计数。传入时由调用方保证与 ID 一致，省略时自动统计 |
| `shared_expert_weights` | 可选二元组 | 配置共享专家时传入其本地 gate/up、down 权重 |
| `weight_grad_buffers` | 可选 MXFP8 回调 | 由训练框架提供当前反向的 FP32 权重梯度目标 |
| `routed_up_offload` | 可选 MXFP8 回调 | 由训练框架管理路由专家 FC1 输出的换出与恢复 |

返回值的 shape 和 dtype 与 `hidden_states` 一致。EP 成员须采用一致的梯度参与策略。

BF16 权重支持 EIO `([e,H,2I], [e,I,H])` 和 EOI `([e,2I,H], [e,H,I])`。
布局在首次使用时确定，后续须一致。EOI 权重须连续。
FSDP 等参数管理机制应在专家模块的 forward 中传入本次已 unshard 的权重。MXFP8 权重见[下节](#mxfp8-权重约定)。

### 自适应专家放置

在支持专家放置的 BF16 和 MXFP8 路径上，可通过 `MegaMoeTuningOptions(expert_placement=planner)` 配置 HotReplica。
普通调用默认 Pull。配置专家放置后默认 Push，显式 `dispatch_mode="pull"` 需要与支持副本 Pull 的制品配合。
模型仍提供逻辑专家参数和原始路由，放置策略负责本轮的副本分配。见 [HotReplica 指南](hot_replica.md)。

### 训练框架回调

Ascend 950PR&950DT系列产品的 MXFP8 路径提供两个实验性框架扩展，分别用于权重梯度直写和 FC1 激活换出。
框架适配器可以按调用独立传入回调。

- **权重梯度直写。** `weight_grad_buffers(roots)` 接收当前的权重根，顺序为路由 gate/up、路由 down，启用共享专家时再接共享 gate/up、共享 down。
  返回本轮的同形状连续 FP32 梯度目标、累加位掩码和完成回调，或返回 `None` 使用普通梯度输出。
  提供目标时，对应权重梯度由框架接管。
  FP32 partial dW 直接写入目标时，累加位掩码须为零。
  完成回调在反向提交流上调用。跨流消费梯度时，调用方须通过事件建立依赖。
- **路由专家 FC1 激活换出（Swap）。** `routed_up_offload` 接收本次前向保存的 FC1 输出，由训练框架管理换出和恢复。
  返回 `None` 时保留张量，返回无参回调时由该回调在反向核启动前恢复同内容、同形状、同设备的连续 BF16 张量。
  整专家调度下，精确路由的 MXFP8 索引 Push 按本卡实际接收行数分配私有计算张量，空卡保留一行。
  对称通信区与缓存计划仍按全组上界分配。有界设备路由传入完整容量，回调须按收到的形状恢复。
  搬运流须等待前向消费完成。无须保存反向状态时，MegaMoE 不调用此回调。
- 对每个回调，同一 EP 组的成员须在本次调用中一致选择启用或省略。回调异常在发生错误的进程抛出，由训练框架负责终止或恢复分布式作业。

## 平台与功能支持

表中的 BF16 和 MXFP8 指专家计算精度。Dispatch 载荷精度由独立的[调优选项](#公开实验性调优配置)控制。
产品系列、SoC 构建目标与 NPU 架构的对应关系见 [SoC 选择](build.md#soc-选择)。

| 用户能力 | Atlas A2系列产品（BF16） | Atlas A3系列产品（BF16） | Ascend 950PR&950DT系列产品（BF16） | Ascend 950PR&950DT系列产品（MXFP8） |
| --- | --- | --- | --- | --- |
| Eager 前反向、精确路由、Push / Pull | 支持 | 支持 | 支持 | 支持 |
| SiTUGLU、SiLU 后裁剪 | 支持 | 支持 | 支持 | — |
| FC2 前后加权、FP32 partial dW | 支持 | 支持 | 支持 | 支持 |
| PyTorch FX 前反向，使用 FC2 前加权 | 支持 | 支持 | 支持 | — |
| [有界设备路由](#设备路由) | Pull | Pull | Pull | Pull、索引 Push 或 HotReplica Push / Pull |
| HotReplica 专家放置 | — | MTE，默认 Push，可选 Pull¹ | — | UDMA，默认 Push，可选 Pull，FP32 partial dW |
| [共享专家融合](#mxfp8-共享专家) | — | — | — | 支持 |
| [选择性重算](#选择性重算) | — | — | — | 支持路由输入重放、路由激活重算和共享专家重算 |
| [外部权重梯度缓冲](#训练框架回调) | — | — | — | 支持 |
| [路由专家 FC1 激活换出](#训练框架回调) | — | — | — | 支持 |
| 索引 Dispatch | — | — | — | UDMA、FC2 前加权，支持 Pull 和 Push |
| 核内前向输出恢复 | — | — | — | 随索引 Dispatch 启用，要求 `top_k ≤ 512` |
| MXFP8 Dispatch | — | — | — | UDMA，见前反向 Dispatch 的[配置条件](#公开实验性调优配置) |
| Token Wave | — | — | — | UDMA，支持 Pull 或启用 MXFP8 前向 Dispatch 的 Push |
| `task` / `task_unfenced` 采集 | 支持 | 支持 | 支持 | 支持 |
| `wave` 采集 | — | — | — | 支持 Token Wave 调用 |

¹ HotReplica Pull 需要支持按实际行数 GET 的构建产物，见 [HotReplica 指南](hot_replica.md)。

### Ascend 950PR&950DT系列产品的 MXFP8 分发路径

| 路径 | 前向 / 反向 Dispatch 载荷 | 路由 | Token Wave |
| --- | --- | --- | --- |
| Pull | X、dY 分别可选 BF16 或 MXFP8 | 精确或有界 | UDMA 下可开启 |
| 索引 Push | X、dY 分别可选 BF16 或 MXFP8 | 精确或有界 | 仅 MXFP8 前向通信 |
| 普通 Push | BF16 / BF16 | 精确 | — |
| HotReplica Push / Pull | BF16 / BF16 | 精确或有界 | — |
| HotReplica 索引 Push | MXFP8 / BF16 或 MXFP8 / MXFP8 | 有界 | UDMA 下可开启 |

普通MXFP8 专家计算使用 UDMA 和 FC2 前加权时，Pull 和 Push 自动使用索引 Dispatch 和核内输出恢复。
前向 BF16 的 Push 也遵循这一规则。普通 Push 用于不满足索引条件的配置。MXFP8 通信要求索引 Dispatch。
整专家调度下，X 和 dY 的通信精度均不要求输入重算。Token Wave 使用 MXFP8 通信时，仍要求前向
MXFP8 Dispatch 和 `permute=True`。设备路由的等长和容量约束见[设备路由](#设备路由)。

前向 MXFP8 Dispatch 直接将接收的 X 行表示交给 FC1。关闭输入重算时，训练前向另由 AIV0 的
`RequantizeXCol` 在 UB 内解码行表示并按专家列量化，保存结果及 scale 供反向 dW1 使用。
无梯度前向不执行该任务。开启输入重算时，若需要相同的列量化输入，设置 `input_replay_dtype="mxfp8"`。
默认的 BF16 重传从原始 X 生成列表示，结果可能不同。

启用 MXFP8 前向 Dispatch 并融合共享专家时，BMM1 直接复用源端 X 的行量化数据和 scale。
AIV0、AIV1 共同执行 `QuantXRow`。要让共享 BMM1 参与提前调度，前向终点至少指定到 `up`。

`input_replay_dtype` 控制反向为计算路由 dW1 重传的 X，与 dY 的 `backward_dispatch_dtype` 独立。
启用 MXFP8 重传后，接收端在 UB 内解码行表示，再按专家顺序做列量化。每 32 个元素的载荷从 64 字节降到
33 字节，额外舍入可能改变路由 dW1。共享全量重算时可复用本次重算的 X 行表示。调度选项
`early_replay_quant_experts` 只控制列量化顺序。

### 外部框架管理副本权重

BF16 Push 和 indexed MXFP8 Push 支持通过 `prepared=PreparedExpertInvocation(virtual_ids, counts_by_source, weight_binding)`
向 `MegaMoeExperts.forward` 提交一次已经在 EP 组内校验的物理路由。模块用包含所有 home 和 guest
槽的全组专家数初始化。调用仍传递本 rank 真实的 home 参数和可微 scores。INT32 counts 的行对应 EP 源 rank，列对应物理专家 ID。设备计数表须同时提供每个源 rank 的
七字段 Host 摘要。字段依次为错误码、源 token 数、参与标记、该源分配总行数、最小列计数、最大列计数和
同编号目的 rank 从所有来源接收的行数。可统一追加第八字段，表示该目的 rank 各物理槽接收行数的最小值，
包含未使用的槽。大于零时反向可跳过空专家梯度清零。外部 BF16 Push 直接从设备物理计数矩阵生成偏移，
无需补集合通信表头或从 Host 再次上传计数。调用方须保证摘要与物理矩阵对应同一次分配。
设备上的 virtual_ids 保留原 source token 和 Top-K 次序。
调用方负责在提交前对齐输入、错误状态和梯度参与。每个原始调用持有独立的 prepared 对象，重算可复用其
离散路由，并使用本次输入重新做 token permutation。

如果外部框架只提供物理 ID 和权重绑定，可将 `counts_by_source=None`，由设备根据本次 ID 生成路由元数据。
该模式仅支持 indexed MXFP8 Push，要求 `route_mode="bounded_device"`、`fuse_route_metadata=True`
并配置统一的 `device_route_token_bound`。不能同时提供外部摘要或预制排列。框架须根据最坏物理路由选择
`device_route_receive_factor`，并在重算时保留相同的物理 ID 和权重绑定。

显式传入外部计数时，BF16 Push 保持 `exact`。indexed MXFP8 Push 可选 `bounded_device`，沿用外部已校验的
物理计数，不再调用内置 planner 或额外收集计数。请显式设置 `fuse_route_metadata=False`。
对于已均衡的物理路由，设置 `device_route_receive_factor=1.0`。`device_route_token_bound` 指定全组一致的单卡源 token
上限，省略时采用已提交摘要的最大源长度。接收容量为该上限乘 Top-K 后向上对齐到 128 行。
外部规划器须保证每个目的端收量不超过此容量。源长度或收量越界会在提交前报错。
两种 Push 均可设置 `initial_token_capacity` 和 `initial_receive_capacity` 预留通信工作区，
按 128 行对齐，后续允许扩容。初始预留不改变实际专家计数。

对于已绑定、上界固定的 indexed MXFP8 Push，外部调用方可在等待路由控制信息时调用
`module.prepare_indexed_push(hidden)`。将结果赋给本次 `prepared.forward_preparation`，
并在同一设备、同一流中消费。首次绑定和扩容时返回空值，走按需准备。事件计数器始终在消费时
初始化。预分配结果只消费一次，重算和工作区重建后不能复用。

`weight_binding.home_experts` 声明本 rank 的真实参数行数。`acquire(owner_weights)` 在当前执行流等待调用方
已提交的权重，并返回完整、连续的物理权重表。`release()` 在最后一次读取提交后调用，调用方可以延续重算期间
的租约。真实反向先调用 `begin_backward()`，融合 kernel 提交后调用
`gradients((dW1, dW2), owner_weights)`，回调在当前流取得物理槽梯度。此模式反向重新借用物理权重，
梯度回调的 owner_weights 为两个空值。调用方在转移 dW 到其他流前须建立设备依赖，并将 home 梯度返回
给 autograd，或由外部所有者消费并返回 `(None, None)`。`finish_backward()` 在释放权重后调用。
`finish_forward(requires_backward)` 按原生输出的梯度需求完成无梯度调用。反向失败时调用 `fail()`；
前向失败由创建 binding 的调用方处理。内部 adaptive placement 与该入口互斥。

### 精度支持

MXFP8 计算仅支持 Ascend 950PR&950DT系列产品，H 与 I 均须为 64 的正整数倍。
BF16 的 H、I 须为正整数并满足目标硬件的计算尺寸要求。硬件构建目标见[SoC 选择](build.md#soc-选择)。

### MXFP8 权重约定

`expert_weights` 需传入两个 Tensor root（如 `torch.nn.Parameter` 或自定义 Tensor 子类），
并通过下表属性提供当前阶段的物理量化存储。

设本地专家数 `e=E/EP`。对任一权重，记逻辑形状为 `[e,M,N]`：

| 权重 | 逻辑 EIO 形状 | root 接受的形状 |
| --- | --- | --- |
| gate/up | `[e,H,2I]` | `[e,H,2I]` 或 `[e*H,2I]` |
| down | `[e,I,H]` | `[e,I,H]` 或 `[e*I,H]` |

M 和 N 必须均为 64 的倍数。root 上的物理字段按以下布局解释：

| 属性 | dtype | 消费时的视图 | 何时必须存在 |
| --- | --- | --- | --- |
| `col_data` | `torch.float8_e4m3fn` | `[e,M,N]` | 前向（包括重算） |
| `col_scale` | `torch.uint8`，物理 E8M0 编码 | `[e,M/64,N,2]` | 前向（包括重算） |
| `row_data` | `torch.float8_e4m3fn` | `[e,M,N]` | 反向 |
| `row_scale` | `torch.uint8`，物理 E8M0 编码 | `[e,M,N/64,2]` | 反向 |

当前阶段所需的物理 Tensor 须连续、元素数匹配表中视图形状，并与 root、输入位于同一 NPU。
scale 最后一维的两个值分别对应同一 64 元素组中的两个 32 元素量化块；行向与列向数据各自配套对应的 scale。

前向需要当前的 `col_data/col_scale`，反向只需要当前的 `row_data/row_scale`。
如果反向期间执行前向重算，重算时仍需提供 col 方向数据。

调用方负责量化并提供这些字段。FSDP 等参数管理机制应在前向、反向各自的 gather 完成后，
将当前物理字段更新到同一个原始 root 上；执行器保留 root，并在反向重新读取字段，
以使用当前权重。

### MXFP8 共享专家

设定 `shared_intermediate_size` 后，每次调用传入 `shared_expert_weights`。
共享专家对本 rank 的全部输入 token 执行 FFN，其输出与路由专家结果相加。
共享专家权重使用 MXFP8 root，采用 Dense EOI 形状 `([2I_s,H], [H,I_s])`。
当前前向提供 `row_data/row_scale`，当前反向提供 `col_data/col_scale`。
共享专家使用执行器的激活与 partial dW 精度设置。

### 通信与诊断支持

Push 用 PUT 分发，Pull 用 GET 分发，两者均用 PUT 返回专家结果。Ascend 950PR&950DT系列产品默认使用 UDMA，
Atlas A2/A3系列产品默认使用 MTE。编译目标、部署和通信环境见 [构建与安装](build.md)与 [SHMEM 指南](shmem.md)。
Atlas A2/A3系列产品和 Ascend 950PR&950DT系列产品的 BF16 路径支持任务采集和适配范围内的张量快照。MXFP8 支持任务采集，
Token Wave 调用也可采 Wave 事件。采集范围和限制见[诊断指南](diagnostics.md)。

## 数值配置

### 模型数学与数值语义

| 参数 | 默认值 | 效果 |
| --- | --- | --- |
| `SwiGLUParameters.clamp_limit` | `None` | 给定正且可表示为有限 FP32 的上限时截断 gate 上界，up 截到 `[-limit, limit]` |
| `SwiGLUParameters.clamp_after_silu` | `False` | 有裁剪上限时选择在 SiLU 前裁剪 gate。设为 `True` 时在 SiLU 后裁剪，仅支持 BF16 |
| `SiTUGLUParameters.beta` | 必填 | SiTUGLU 的 beta。beta 和倒数须是正的 FP32 正常数 |
| `SiTUGLUParameters.linear_beta` | `0.0` | 正值开启 up 分支 tanh，须可表示为有限正 FP32 |
| `MegaMoeNumericsOptions.apply_probs_before_fc2` | `False` | 默认对 FC2 输出加权。设为 `True` 时先按 FP32 概率加权 BF16 激活，再按目标精度执行 FC2 |
| `MegaMoeNumericsOptions.token_reduction` | `None` | 继承执行预设。显式 `"default"` 保留原有归并。选择 `"expert_order_fp32"` 时，按逻辑专家 ID 稳定升序对路由输出和输入梯度执行分段 FP32 归并 |
| `MegaMoeNumericsOptions.partial_weight_grad_dtype` | `None` | `None` 和 `"native"` 使用原生 partial dW 精度，`"float32"` 使用 FP32 partial dW |

SiTUGLU 使用 BF16，且 I 须为 16 的倍数。

### 按专家顺序归并

当参考实现按逻辑专家 ID 稳定排序、在 FC2 前加权，前向用确定性 FP32 `scatter_add_` 恢复输出，
反向用确定性 BF16 `index_add_` 恢复输入梯度时，可选择以下配置。

```python
from hyper_multicore import MegaMoeNumericsOptions

numerics_options = MegaMoeNumericsOptions(
    apply_probs_before_fc2=True,
    token_reduction="expert_order_fp32",
)
```

将此对象传给 `MegaMoeExperts` 的 `numerics_options`。该选项要求 Ascend 950PR&950DT系列产品、
MXFP8 专家计算和 UDMA 索引 Dispatch。Pull 和 Push 均支持 BF16 或 MXFP8 前向通信。
保留原有通信和重算约束。逻辑专家 ID 须可由 FP32 精确表示。归并支持沿隐藏维度分块，
隐藏维度遵循 MXFP8 的通用约束。

当隐藏维度超出确定性 ScatterAdd 的整行分块容量（例如 248 KiB UB 下，按 64 对齐的隐藏维度超过 9856），
且本地实际输入 token 数与 Top-K 的乘积小于设备 AIV 核数的 4 倍时，Native 可能沿列分核，
改变 FP32 累加的分段边界。此时 MegaMoE 仍按原有分段顺序执行，不保证路由输出和输入梯度与 Native 逐位一致。

`TokenUnpermuteExpertOrder` 和 `BackwardRestoreDxExpertOrder` 分别归并路由输出和路由输入梯度。
两个任务都先在段内按序累加，再按段序合并 FP32 部分和，最后转为 BF16。启用共享专家融合时，
路由输入梯度转为 BF16 后再与共享输入梯度相加。概率梯度仍按原始 Top-K 槽位恢复。

每次调用生成一张额外的 INT32 行号表，占用 `4 × T × K` 字节。需要反向时保留至本次调用的反向归并，
例如 T=4096、K=8 时为 128 KiB。全局确定性开关不会自动切换策略。显式选择 `"default"` 时沿用
`TokenUnpermute` 和 `BackwardRestoreDx`，不生成额外索引。

### 裁剪与概率加权

设 FC1 的 BF16 gate/up 输出为 `g`、`u`，clamp 上限为 `L`。转为 FP32 后，
两种 clamp 的计算顺序可写成以下数学示意，变量由前述定义给出：

```python
gate, up = g.float(), u.float()

# clamp_after_silu=False
activation = torch.nn.functional.silu(gate.clamp(max=L)) * up.clamp(-L, L)

# clamp_after_silu=True
activation = torch.nn.functional.silu(gate).clamp(max=L) * up.clamp(-L, L)
```

这里的 after 指 SiLU 之后，不是对完整 SwiGLU 乘积截断。两者定义不同的函数和梯度；
backward 和重算使用对应的 clamp 位置。`activation.clamp_limit=None` 时两种位置都走不截断路径。

BF16 专家计算开启 `apply_probs_before_fc2=True` 时保留两处 BF16 舍入：先将 SwiGLU 激活写为 BF16，
再以 FP32 乘对应路由概率，舍入为 BF16 后供 FC2 使用。其顺序可写成：

```python
activation_bf16 = activation.to(torch.bfloat16)
fc2_input = (activation_bf16.float() * probability.float()).to(torch.bfloat16)
```

`probability` 在此按专家行广播。BF16 路径保留这两处舍入，因此 FC2 前后乘概率的舍入结果可能不同。
裁剪梯度在边界处保留：gate 在裁剪变量不大于 `L` 时传递梯度（SiLU 前为 `g`，SiLU 后为 `SiLU(g)`），
up 在 `-L <= u <= L` 时传递梯度；越过边界后相应分支梯度为零。

公开的 `partial_weight_grad_dtype` 控制专家权重 partial dW 的写出精度。
最终 `.grad` 仍由叶子参数 dtype、autograd 和外层的分布式梯度归并决定。

### FC2 前加权的反向计算

BF16 路径的概率数学保留两次舍入：

```text
a0 = BF16(a)
a1 = BF16(FP32(a0) * p)
dp = sum(FP32(a0) * FP32(d_fc2_input))
d_a = BF16(FP32(d_fc2_input) * p)
```

其中 a 是 SwiGLU 激活，p 按专家行广播，dp 沿激活特征维规约。
反向使用未加权、已经舍入的 BF16 激活 a0 计算 dp，再将 FC2 输入梯度以 FP32 乘 p 并舍入为 BF16。
它通过重算恢复未加权激活，不执行除以 p；因此 p=0 时仍计算对应的 dp。
`dW2` 使用前向实际送入 FC2 的加权激活。checkpoint 重算执行相同的裁剪位置、概率位置和两处 BF16 舍入。

MXFP8 前加权时，概率乘法在激活量化前执行，dW2 使用 FC2 实际消费的激活。
每条路由的概率梯度由未加权的 BF16 激活与 FC2 输入梯度做 FP32 点积得到，
沿专家中间维度按 CANN 双轴 SwiGLU 反向算子的顺序规约。概率为零时仍计算该梯度。
`token_reduction` 控制跨路由的输出和输入梯度归并，不改变这个点积的顺序。
与使用旧版标量规约的参考算子对比时，概率梯度可能存在 FP32 末位差异。
切换加权位置会改变舍入与量化边界，须与模型数值语义对齐。

## 训练与资源管理

### 选择性重算

MXFP8 可通过 `recompute_options=MegaMoeRecomputeOptions(...)` 用额外反向计算换取前向激活显存。

| 字段 | 默认值 | 效果 |
| --- | --- | --- |
| `permute` | `False` | 在反向恢复路由专家输入 |
| `activation` | `False` | 在反向根据保存的 FC1 输出恢复路由专家激活 |
| `shared` | `"none"` | `"activation"` 恢复共享专家激活，`"full"` 从共享专家的输入重放 FC1 和激活。两者均要求共享专家融合 |

使用 `shared="full"` 时，框架需在反向提供共享 FC1 重放所需的前向权重。
融合共享专家时，普通 MXFP8 索引 Push 和 HotReplica 索引 Push 均可显式设置
`MegaMoeRecomputeOptions(permute=True, activation=True, shared="full")`，同时重放路由输入、路由激活和共享 FC1。
启用 HotReplica 不会自动更改重算选项。
整模块 checkpoint 由外部框架控制。依据训练显存和耗时选择覆盖范围。

### 动态 token 与通信容量

默认的精确路由按本轮实际 token 数和路由分布处理，支持 EP 成员的输入长度不同。
稳定尺寸和容量可复用已有计划。首次绑定、首次出现的尺寸或容量不足时会增加准备时间。
即使输入 token 数固定，Push 也可能因热点专家触发接收区扩容。改变堆容量时，SHMEM root 的成员共同协调重建，
模型持有的专家参数仍由框架管理。

索引 Pull 按计划 token 数预留两份 BF16 源数据空间，供反向 dY 和重放 X 同时使用。
低精度通信另预留打包 scale 所需的空间。索引目录仍按计划路由行数存储，专家接收缓冲在本地分配。

索引 Push 按配置确定每行接收存储。正反向 Dispatch 均为 MXFP8 时，X 和 dY 共用一份 MXFP8 数据及 scale
空间，任一方向使用 BF16 时保留完整 BF16 空间。仅在 `recompute_options.permute=True` 时为输入重算单独
预留接收区，格式由 `input_replay_dtype` 决定。存储格式不改变接收行数上限，也不随本轮路由负载切换。

从普通 BF16 Push 迁移到自动索引 Push 后，反向可在同一内核中分发 dY 和重传 X。
若开启输入重算，需为重传 X 增加一份 BF16 接收区。例如接收容量为 32768 行、隐藏维为 3584 时，
每份工作区增加 224 MiB。SHMEM 预算紧张时可选索引 Pull，同时核对接收容量系数和堆上限。

`HYPER_MULTICORE_SHMEM_HEAP_SIZE` 可限制每 rank 的 SHMEM 堆大小，单位为字节，须为 2 MiB 的整数倍。
所需布局超出上限时会报错。通信容量倍数见[实验性调优配置](#公开实验性调优配置)，
堆重建及错误处理见 [SHMEM runtime restart](shmem.md#runtime-restart)。

### 资源共享与关闭

在多个兼容且串行执行的 MoE 层首次 forward 前，调用 `MegaMoeExperts.share_execution_resources(executors)` 共享 workspace。
各层的参数、梯度和供反向使用的状态保持独立。共享成员须有相同的有效配置和权重布局。
跨 stream 执行时由调用方建立输入依赖。并发执行的层使用独立资源。
执行器支持 non-reentrant checkpoint 和 `retain_graph=True`。
MXFP8 反向失败后，须重新执行 forward，再对新输出求梯度。

通常由运行时在 EP 组销毁或进程正常退出时回收资源。需要提前释放时调用 `close()`，
共享资源在最后一个成员关闭后释放。关闭前完成在途调用及待执行的反向，各 EP 成员同序关闭。
直接销毁底层通信域前应显式关闭。通信堆配置与关闭约定见 [SHMEM 指南](shmem.md)。

例如模型已组装好多个配置与权重布局相同的串行专家层，可在首次执行前统一调用：

```python
MegaMoeExperts.share_execution_resources(layer.mlp.experts.executor for layer in model.layers)
```

混合 dense/MoE 或不同配置的模型应分组选取兼容执行器。GC 时机不一致或仍持有反向图会延后回收。
显式关闭失败时保留句柄可供安全重试，部分关闭的模块须保持停用。对称内存部分释放状态不一致或运行时关闭失败时，
按 [SHMEM 指南](shmem.md)重建作业环境。

### 模型接入

模型持有参数和 checkpoint 键。使用独立 gate 和 up 参数时，模型按权重布局合并后交给执行器。
模块替换后的参数和优化器状态处理见[模型接入示例](../examples/README.md)。

### 接入 PyTorch FX 联合图

已使用 FX 前反向联合图的模型，在专家模块的 forward 中调用
`experts.forward_fx(hidden_states, topk_ids, topk_weights, expert_weights=weights)`。
使用 BF16 或 Block FP8，选择 FC2 前加权，并关闭 HotReplica。执行器须在图捕获及所有回放期间存活。
权重布局沿用[输入与权重](#输入与权重)。

Block FP8 的 FX 入口接收 BF16 EIO 权重，前向和反向分别对权重执行块量化。
前向算子将路由信息和 FC1（W13 矩阵乘法）的输出作为额外结果，通过 FX 联合图传给反向算子。
可通过 `MegaMoeRecomputeOptions` 分别启用以下两项重计算，减少前向需要保留的激活显存。

- `permute=True` 时，反向根据保存的路由信息重新执行 Token 排列、Dispatch 和输入列量化。
- `activation=True` 时，反向复用前向保存的 FC1 输出，重新执行 SwiGLU 和激活量化，无需重算 FC1 矩阵乘法。

```python
# 在路由专家模块的 forward 中，self.experts 是预先创建的 MegaMoeExperts。
return self.experts.forward_fx(
    hidden_states,
    topk_ids,
    topk_weights,
    expert_weights=(self.gate_up_weight, self.down_weight),
)
```

### 设备路由

默认的 `route_mode="exact"` 使用本轮精确接收量，支持各 EP 成员输入长度不同。
普通精确路由会在任一 EP 成员缺少索引所需的设备信息时使用常规重排与输出恢复。
启用有界路由、低精度 Dispatch 或共享专家融合时，若有任一 EP 成员缺少所需设备信息，执行器会在初始化时报错。
实验性 `"bounded_device"` 保留设备端真实计数与容量校验，可省去稳态路由计数回读。

[Ascend 950 MXFP8 HotReplica](hot_replica.md#ascend-950-mxfp8) 支持 Push 和 Pull，可选内置规划器或面向 PanGu 逐位对照的 [MoonEPPlanner](hot_replica.md#moonepplanner)。精确模式读回落位后的接收摘要，按需扩容。有界模式必须指定源 token 上界。内置 HotReplicaPlanner 在两种模式下均接受 `device_route_receive_factor`，省略时按指定槽数反推，未指定槽数时默认 1.25。MoonEPPlanner 有界模式自动预留，也可用倍率覆盖，精确模式不传倍率。两者都支持[有界 MXFP8 索引 Push](hot_replica.md#有界-mxfp8-索引-push) 的核内路由融合。

以下容量规则适用于未启用 HotReplica 的路径。

`dispatch_mode` 选择 Pull 或 Push，`forward_dispatch_dtype` 单独选择前向 Dispatch 的载荷精度。
有界路由支持 Pull 和索引 Push。`backward_dispatch_dtype` 独立控制 dY 的通信精度。

有界路由默认要求同一次调用中各 EP 成员的输入 token 数相同，跨调用可以变化。
非索引 Pull 按输入行数乘以 Top-K 预留接收容量。以下两个选项适用于有界索引 Pull 和 Push，
独立元数据和融合元数据使用相同的计算方式，所有 EP 成员必须使用相同配置。

- `device_route_token_bound` 是单个来源 rank 的输入 token 上界。各 rank 输入不等长时必须指定。
  记该上界为 T，省略时 T 为各 rank 本次共同的输入行数。
- `device_route_receive_factor` 是单个目标 rank 的接收容量系数，默认值为 1.25，须为不小于 1 的有限数。
  系数只影响接收容量，不会增加发送端输入行数。

每个 token 的 K 个专家互不重复，每个目标 rank 有 L 个本地专家，最多接收该 token 的
`min(K, L)` 行。因此索引 Dispatch 预留 `ceil(T × min(K × factor, EP × min(K, L)))` 行。
Pull 和 Push 的接收容量都向上对齐到 128 行，最少 128 行。设备按本次对齐后的容量校验。

以 EP32、每卡 8 个专家、T=4096、Top-8 为例，默认系数 1.25 每卡预留 40960 行。
均衡路由下，确认每卡接收峰值不超过 32768 行后，可显式设置 `device_route_receive_factor=1.0`。
存在偏斜时，按最忙 rank 的接收峰值选择系数。独立和融合路径超限都会报错，不截断或自动重试。
无法预估峰值时可改用精确路由，并省略有界路由专用选项。
旧实验参数 `device_route_receive_bound` 已移除。若原上界为 R 且 T 固定，可按 `max(1, R / (T × K))` 迁移。

### 前向路由准备融合

在 Ascend 950PR&950DT系列产品上，`aiv_bound` 为整专家有界索引 Dispatch 融合路由准备。
所有 EP 成员须使用相同配置。下面的示例使用 200B VLM 的输入上界和均衡路由，可用于每卡 8 个路由专家的 EP8 或 EP32 对照。
模型需设置 `precision="mxfp8"` 和 `MegaMoeNumericsOptions(apply_probs_before_fc2=True)`。
输入重算可独立开启，开启后默认以 BF16 重传 X。

```python
from hyper_multicore.experimental import MegaMoeTuningOptions

tuning = MegaMoeTuningOptions(
    dispatch_mode="push",
    forward_dispatch_dtype="mxfp8",
    backward_dispatch_dtype="mxfp8",
    route_mode="bounded_device",
    device_route_token_bound=4096,
)
```

传给 `MegaMoeExperts(tuning_options=tuning, ...)`。该路径要求 UDMA、整专家编排和有界索引 Dispatch。
全局专家数须能被 EP 大小整除。支持 EP1 和非 2 次幂 EP，融合本身不再限制为 EP32 或 256 个专家。
实际规模仍须满足设备内存、通信域、任务图与算子支持的形状要求。Token Wave 和精确路由不支持此开关。两种 HotReplica 规划器仅在有界 MXFP8 索引 Push 下支持此开关。
反向 dY 和重算 X 的通信精度仍由各自选项控制。共享专家融合可独立启用。

前向 `HyperMegaMoeMxfp8` 根据最终 Top-K ID 生成稳定的专家内顺序和反向映射。
EP1 直接使用本地计数。多卡时每个来源用 UDMA QP0 发布本轮计数，保留 Ready 握手和逐源到达检查。只交换控制信息，
Push 可在生成索引记录时通知对端计数已就绪。Pull 等到本地源数据、索引记录和所需的 scale 全部就绪后才通知对端发起 GET。
Combine 始终使用 PUT。可省略 `tokens_per_expert`。若提供，
主核会逐专家核对它与 ID 的一致性。ID 越界、计数不匹配或接收超限会触发设备错误，
可能在后续同步时报告。首次绑定时，输入形状、Top-K 张量、可选计数张量、token 上界和专家权重的 Host 校验失败通过已有资源协商传给其他 rank。
绑定后，只要能确定共同工作区，输入校验失败的 rank 就用本轮失败头通知其他 rank。出错端保留原始异常，
其他 rank 可能收到设备错误。设备错误必须终止作业并重启进程。
未指定输入上界且无法推导共同长度时，协议无法保证通知其他 rank。它也不处理进程丢失或显存分配失败。

使用 task profiling 可以查看 `RouteHistogram`、`PublishRouteCountsAndPack`、`WaitForRouteCounts`、
`JoinRouteCounts` 和 `RouteMetadata`。`WaitForRouteCounts` 记录本核等待所负责来源的信号，
`JoinRouteCounts` 记录本地各核汇合。前者受来源就绪时间影响，无法单独衡量网络传输时延。
显式设置 `fuse_route_metadata=False` 可恢复计数 AllGather 和独立 Metadata 路径。

## 执行调优

### 公开实验性调优配置

多数用户可以使用默认配置。需要选择通信格式、设备路由或专家放置时，将 `MegaMoeTuningOptions` 传给执行器。
同一 EP 组须使用一致的配置。实验性字段及策略可能随版本调整。

| 字段 | 默认值 | 用途和限制 |
| --- | --- | --- |
| `dispatch_mode` | `None` | 可选 `"pull"` 或 `"push"`。基础值为 Pull，`aiv_bound` 或 HotReplica 默认 Push |
| `initial_capacity_factor` | `None` | 初始容量倍数，Pull 源数据默认 1.0，Push 接收默认 1.25 |
| `capacity_growth_factor` | `None` | 容量增长倍数，默认 1.25。两个倍数均支持有限且不小于 1 的数值 |
| `dispatch_split`、`combine_split` | `4096` | 通信分片行数，须为 128 的正整数倍。Ascend 950PR&950DT系列产品上符合自动编排条件的 BF16 MTE Pull 会按容量调整值为 128 的分片设置 |
| `route_mode` | `"exact"` | 路由计数策略。可选 `"bounded_device"`，适用范围见[设备路由](#设备路由) |
| `fuse_route_metadata` | `None` | 仅 `aiv_bound` 在有界索引 Dispatch 上默认开启，见[前向路由准备融合](#前向路由准备融合) |
| `device_route_token_bound` | `None` | 有界索引 Dispatch 每个来源的 token 上界，不等长时必填，MXFP8 有界 HotReplica 必填 |
| `device_route_receive_factor` | `None` | 有界索引 Dispatch 接收容量系数，默认值为 1.25，HotReplica 的自动推算规则见[设备路由](#设备路由) |
| `expert_placement` | `None` | 传入 [HotReplica Planner](hot_replica.md) 启用自适应专家放置 |
| `replica_bank` | `"shared"` | HotReplica 缓冲区共享策略，可选 `"dedicated"` |
| `forward_dispatch_dtype` | `None` | 基础值 `"bf16"`，`aiv_bound` 取 `"mxfp8"`。后者要求 Ascend 950PR&950DT系列产品的 MXFP8 路径、UDMA、索引分发和 FC2 前加权 |
| `backward_dispatch_dtype` | `"bf16"` | 可选 `"mxfp8"`。要求索引 Dispatch，启用后会改变 dW2 的量化数值 |
| `input_replay_dtype` | `"bf16"` | 可选 `"mxfp8"`，要求 MXFP8 前向 Dispatch 和 `permute=True`，可能改变路由 dW1 |
| `scheduler` | `None` | 可传入 `MegaMoeSchedulerOptions` |
| `compute_split` | `None` | Token Wave 计算分片，支持 256 或 512 行，启用 Wave 后默认 256 |
| `shared_compute_split` | `None` | 共享专家计算分片。须为 64 的正整数倍，要求同时启用 Token Wave 和共享专家 |

### 调度选项

| `MegaMoeSchedulerOptions` 字段 | 默认值 | 用途和限制 |
| --- | --- | --- |
| `policy` | `None` | 自动选择。Ascend 950PR&950DT系列产品可指定 `"builder_order"`、`"two_expert_pipeline"`，MXFP8 UDMA Pull 或 MXFP8 索引 Push 可选择 `"token_wave"` |
| `queue_ready_lookahead` | `8` | 就绪查看范围，支持 1 至 256。Token Wave 使用自身的设备窗口，未提前列量化的整专家路由优先使用窗口 8 |
| `lowering` | `"auto"` | 可指定 `"dense"`，Atlas A2/A3系列产品上满足条件的 BF16 路径可指定 `"compact"` |
| `batch_experts`、`nominal_schedule` | `None` | Atlas A2/A3系列产品上 BF16 路径的实验选项。后者要求紧凑调度 |
| `priority` | `MegaMoePriorityOptions()` | 配置共享专家和路由专家的[调度优先级](#专家调度优先级) |
| `early_replay_quant_experts` | `None` | 基础值为 0，`aiv_bound` 在满足下述条件时取 2 |
| `forward`、`backward` | `None` | 在 Ascend 950PR&950DT系列产品的整专家路径中，用 `PhaseScheduleOptions` 覆盖指定方向的 Cube 或 Vector 顺序。未指定的项继承 `policy` |

`early_replay_quant_experts=N` 将本地编号小于 `N` 的路由专家的 X 列量化放入主队列，提前为 dW1 供数。
省略时，仅 `aiv_bound` 使用窗口 8 且路由优先生效时取 2，其他情况取 0。
显式设置 `0` 会延后全部专家的列量化，超过本地专家数时覆盖全部本地专家。正值要求整专家 MXFP8、Pull 或索引 Push、
`recompute_options.permute=True` 和 `priority.routed=True`。基础窗口可取 1 至 256。
计算 AIV 按主队列长度调整有效窗口，上限为 256，以便越过等待 X 的列量化，推进其他就绪任务。
例如，以下配置在窗口 4 下显式提前调度前两个本地专家，保持 X 的通信精度不变。

```python
scheduler = MegaMoeSchedulerOptions(
    queue_ready_lookahead=4,
    priority=MegaMoePriorityOptions(routed=True),
    early_replay_quant_experts=2,
)
```

增大 `N` 会占用更多主队列时隙，可能推迟后续专家的梯度量化。建议按实际负载比较反向耗时。
旧实验字段 `input_replay_quant` 已移除。迁移时，整数值不变，`"deferred"`、`"first_expert"`、`"first_two_experts"` 分别改为 `0`、`1`、`2`。

`CubeScheduleOptions.order` 和 `VectorScheduleOptions.order` 可选 `"two_expert_pipeline"` 或 `"builder_order"`。
`VectorScheduleOptions.comm_aiv_work_sharing` 省略或为 `None` 时，`aiv_bound` 的反向默认使用
`"swiglu_grad_quant"`，其他路径保持原有分工。该策略最多将后半组本地专家各一半的 SwiGLU 梯度量化分片分配给通信 AIV。
后半组的专家数量按本地专家总数除以二向下取整。
每个 AIV0 仅将分片交给同核 AIV1，空闲的 AIV1 也可参与。AIV1 先完成 dY 和重放 X 的 Dispatch，
再依次检查借入的梯度、已有的 X 列量化候选，最后按原顺序推进 Combine 等任务。
若 Dispatch 依赖其他任务、队列不满足配对条件或候选总数超过 256，整层保留原调度。
以下配置关闭反向借核，两个方向的计算顺序继续继承预设。Token Wave 使用联合调度。

```python
from hyper_multicore.experimental import (
    MegaMoeSchedulerOptions,
    MegaMoeTuningOptions,
    PhaseScheduleOptions,
    VectorScheduleOptions,
)

scheduler = MegaMoeSchedulerOptions(
    backward=PhaseScheduleOptions(
        vector=VectorScheduleOptions(comm_aiv_work_sharing="default"),
    ),
)
tuning = MegaMoeTuningOptions(scheduler=scheduler)
```

创建 `MegaMoeExperts` 时传入 `tuning_options=tuning`。

在 Atlas A2/A3系列产品的 BF16 Push 路径上，可选 Compact、Nominal 及专家批处理为小任务降低调度开销。
Compact 适用于中间维度小于 2048 且满足压缩条件的配置。Nominal 使用名义平均负载选择并行度，
热点负载应单独验证。专家批处理合并同阶段的 GMM 调度。Ascend 950PR&950DT系列产品使用逐专家 Dense，
MXFP8 可在满足条件时显式启用 Token Wave。

```python
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions

tuning = MegaMoeTuningOptions(
    dispatch_mode="push",
    scheduler=MegaMoeSchedulerOptions(
        lowering="compact", nominal_schedule=True, batch_experts=True,
    ),
)
```

在同一 EP 组设置一致的配置，创建执行器时传入 `tuning_options=tuning`。

Ascend 950PR&950DT系列产品的 MXFP8 路径可显式启用 Token Wave，选择与目标模型匹配的通信分片和行块。
以下配置使用 UDMA Pull，其他选项沿用默认值。

```python
tuning = MegaMoeTuningOptions(
    dispatch_mode="pull",
    compute_split=256,
    scheduler=MegaMoeSchedulerOptions(policy="token_wave"),
)
```

#### 共享专家调度

通过 `scheduler.priority.shared` 配置融合共享专家。在映射中以 `"forward"` 或 `"backward"` 为键指定
可提前执行的最后一个阶段。该方向从起点到指定阶段均可提前执行，后续阶段以及省略的方向按后置策略执行。
前向可选 `"quant_x"`、`"up"`、`"swiglu_quant"`、`"down"`。
反向可选 `"quant_dy"`、`"restore_activation"`、`"dw2"`、`"da"`、`"swiglu_grad_quant"`、`"dw1"`、`"dx"`。

#### 专家调度优先级

`MegaMoePriorityOptions` 从 `hyper_multicore.experimental` 导入。

| 字段 | 默认值 | 用途和限制 |
| --- | --- | --- |
| `shared` | `None` | 指定[共享专家](#共享专家调度)前向或反向可提前执行的阶段。基础配置后置，`aiv_bound` 允许全量提前 |
| `routed` | `True` | 允许在 MXFP8 输入重算时优先推进路由任务。适用于 Pull 或 MXFP8 索引 Push。整专家未开启提前列量化时要求就绪窗口为 8 |

两个字段可以同时设置，任务依赖仍决定何时可执行。以下示例允许融合共享专家的前向计算提前执行到 FC1，
并允许在满足条件时优先推进路由任务。

```python
from hyper_multicore.experimental import MegaMoePriorityOptions, MegaMoeSchedulerOptions

scheduler = MegaMoeSchedulerOptions(
    priority=MegaMoePriorityOptions(shared={"forward": "up"}, routed=True),
)
```

### Block FP8 路由专家

Ascend 950 上可设置 `precision="block_fp8"`，复用 MXFP8 执行计划，仅支持路由专家。
调用方提供 32×32 块量化的 EIO 权重。逻辑形状为 [E,M,N] 时，连续的 E4M3FN
`qdata` 由前反向共享，前向读取 `scale2` [E,M/64,N,2]，反向读取 `scale1` [E,M,N/64,2]。
两组 scale 均为 uint8 E8M0，M 和 N 必须是 64 的倍数。

### 外部 MoonEP 设备规划

当训练框架负责副本权重和梯度通信时，可单独使用设备规划接口。每个 EP 组绑定一次，
各卡按相同的 rank 顺序提交当前微批已校验的 INT32 路由计数。每个源的 token 数
不得超过 `token_bound`，一个 token 的 Top-K 专家不得重复。

```python
from hyper_multicore.experimental import MoonEPDevicePlanner

planner = MoonEPDevicePlanner(replica_slots_per_rank=1).bind_device(
    ep_size=16, num_experts=16, top_k=6, hidden_size=5120,
    token_bound=4096, receive_factor=1.3, device=device,
    rank_nodes=(0,) * 8 + (1,) * 8,
)
placement = planner.plan(counts_by_source, rank)
```

`dispatch_counts` 按源卡、目标卡、物理槽位排列，后两维展平。每张卡的本地槽位在前。
`copies_by_rank` 给出目标卡各副本槽位的逻辑专家编号，空位为 -1。
`rank_loads` 是每张目标卡的接收行数。设备标量 `status` 为 0 时才能消费结果，
为 1 表示本次搜索未找到可行方案，此时首个槽位标记为 -2，所有卡应在通信前拒绝该方案。
可将状态并入已有的控制信息回读。若 `planner.requires_status_check(local_rows)` 返回
False，则在约定输入范围内由全连接拓扑、完整副本预算和舍入余量保证可构造，
其中 `local_rows` 是当前卡的 token 数乘以 Top-K。

规划首先按实时组均值与系数计算向上取整的行数上限。优先通过单次迁移消除超载，
比较候选迁移后的跨节点收发峰值与跨节点副本数，再在已有链路上平衡负载。
负载上限满足后，用每卡总行数加上最长专家分片行数估计计算尾部。先调整已有副本
的切分位置，再尝试配对尚未参与迁移的卡。只有在不提高当前跨节点单向收发峰值、
且有机会缩短计算尾部时才新增副本。已配对的卡决定计算瓶颈后，停止增加副本。
每份副本按等量计价，未建模实际链路带宽和融合梯度通信的其他流量。
若贪心匹配失败，按供需重新分配，允许发送方转为接收方。所有内部切分保持 64 行对齐，
因此严格均衡、有限槽位或受限拓扑下可能失败。规划不发起通信，也不要求 Top8。
内置的有序 Top8 执行策略仍由 `MoonEPPlanner` 选择。

### External MoonEP readiness scheduling

`hyper_multicore.experimental.MoonEPReadinessPlanner` inherits the device
planner binding and composes its bound native planner. It accepts the same
geometry and vote format. It scores complete EP placements on the device.
It neither transfers weights nor reads the previous microbatch.

The model uses one queue per directed source to destination link. Each
expert slot waits for arrivals and earlier compute. Its Combine tail
includes remaining rows on each return link. The forward estimate uses
one row of compute per token assignment. The backward estimate uses two
for dX and dW. Weight reads and reloads delay endpoint readiness separately.
The exposed gradient cost is the positive part of the reverse transfer
minus a supplied overlap budget. These are row equivalents, not measured
hardware timings. Setting the budget to zero assumes no hidden return.
The objective adds the slowest forward and backward completions, which
can occur on different ranks.

Candidates include native placement, reverting eligible isolated pairs,
all-local execution within capacity, and moving intact single-destination
guest intervals among isolated receivers. The latter preserves the
original inter-server traffic. A topology policy can additionally propose
a cross-server permutation before scoring. Invalid native search status is
preserved. Candidate ranking does not guarantee a globally optimal schedule.
For a bound NPU vote stream the planner captures only the fixed ranking
operations after warmup. Votes, HCCL and weight access remain outside the
graph. Other streams use eager evaluation. Use one binding per serialized
execution service.
