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
| `precision` | `"bf16"` | 专家计算精度，支持 `"bf16"`、`"mxfp8"` |
| `activation` | `None` | 默认 SwiGLU。可传入[激活参数](#模型数学与数值语义) |
| `numerics_options` | `None` | 路由概率加权位置及 partial dW 精度 |
| `recompute_options` | `None` | 默认保存前向状态。MXFP8 可配置[选择性重算](#选择性重算) |
| `tuning_options` | `None` | 选择[公开实验性配置](#公开实验性调优配置) |
| `shared_intermediate_size` | `None` | 设为共享专家的激活后宽度 (I_s) 时启用 MXFP8 共享专家，须为 64 的正整数倍 |

构造参数在实例生命周期内固定。EP 大小由 `ep_group` 推导，专家归属按组内 rank 顺序确定。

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

在 Atlas A3系列产品的 BF16 路径上，可通过 `MegaMoeTuningOptions(expert_placement=planner)` 配置 HotReplica。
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
| [有界设备路由](#设备路由) | Pull | Pull | Pull | Pull，或启用 MXFP8 前向 Dispatch 的 Push |
| HotReplica 专家放置 | — | MTE，默认 Push，可选 Pull¹ | — | — |
| [共享专家融合](#mxfp8-共享专家) | — | — | — | 支持 |
| [选择性重算](#选择性重算) | — | — | — | 支持路由输入重放、路由激活重算和共享专家重算 |
| [外部权重梯度缓冲](#训练框架回调) | — | — | — | 支持 |
| [路由专家 FC1 激活换出](#训练框架回调) | — | — | — | 支持 |
| 索引 Dispatch | — | — | — | UDMA、FC2 前加权，支持 Pull 或启用 MXFP8 前向 Dispatch 的 Push |
| 核内前向输出恢复 | — | — | — | 随索引 Dispatch 启用，要求 `top_k ≤ 512` |
| MXFP8 Dispatch | — | — | — | UDMA，见前反向 Dispatch 的[配置条件](#公开实验性调优配置) |
| Token Wave | — | — | — | UDMA，支持 Pull 或启用 MXFP8 前向 Dispatch 的 Push |
| `task` / `task_unfenced` 采集 | 支持 | 支持 | 支持 | 支持 |
| `wave` 采集 | — | — | — | 支持 Token Wave 调用 |

¹ HotReplica Pull 需要支持按实际行数 GET 的构建产物，见 [HotReplica 指南](hot_replica.md)。

### Ascend 950PR&950DT系列产品的 MXFP8 分发路径

| 路径 | 前向 / 反向 Dispatch 载荷 | 路由 | Token Wave |
| --- | --- | --- | --- |
| Pull | BF16 / BF16，或 MXFP8 / BF16、MXFP8 / MXFP8 | 精确或有界 | UDMA 下可开启 |
| 普通 Push | BF16 / BF16 | 精确 | — |
| MXFP8 索引 Push | MXFP8 / BF16 或 MXFP8 / MXFP8 | 精确或有界 | UDMA 下可开启 |

UDMA Pull 采用 FC2 前加权时可以自动使用索引 Dispatch，BF16 载荷也适用。前向 MXFP8 载荷要求
UDMA、FC2 前加权和输入重放。设备路由的等长和容量约束见[设备路由](#设备路由)。

### 外部框架管理副本权重

BF16 Push 和 indexed MXFP8 Push 支持通过 `prepared=PreparedExpertInvocation(virtual_ids, counts_by_source, weight_binding)`
向 `MegaMoeExperts.forward` 提交一次已经在 EP 组内校验的物理路由。模块用包含所有 home 和 guest
槽的全组专家数初始化。调用仍传递本 rank 真实的 home 参数和可微 scores。INT32 counts 的行对应 EP 源 rank，列对应物理专家 ID。设备计数表须同时提供每个源 rank 的
七字段 Host 摘要。设备上的 virtual_ids 保留原 source token 和 Top-K 次序。
调用方负责在提交前对齐输入、错误状态和梯度参与。每个原始调用持有独立的 prepared 对象，重算可复用其
离散路由，并使用本次输入重新做 token permutation。

外部路由下，BF16 Push 保持 `exact`。indexed MXFP8 Push 可选 `bounded_device`，沿用外部已校验的
物理计数，不再调用内置 planner 或额外收集计数。`device_route_token_bound` 指定全组一致的单卡源 token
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
| `MegaMoeNumericsOptions.partial_weight_grad_dtype` | `None` | `None` 和 `"native"` 使用原生 partial dW 精度，`"float32"` 使用 FP32 partial dW |

SiTUGLU 使用 BF16，且 I 须为 16 的倍数。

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
整模块 checkpoint 由外部框架控制。依据训练显存和耗时选择覆盖范围。

### 动态 token 与通信容量

默认的精确路由按本轮实际 token 数和路由分布处理，支持 EP 成员的输入长度不同。
稳定尺寸和容量可复用已有计划。首次绑定、首次出现的尺寸或容量不足时会增加准备时间。
即使输入 token 数固定，Push 也可能因热点专家触发接收区扩容。改变堆容量时，SHMEM root 的成员共同协调重建，
模型持有的专家参数仍由框架管理。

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
使用 BF16，选择 FC2 前加权，并关闭 HotReplica。执行器须在图捕获及所有回放期间存活。
权重布局沿用[输入与权重](#输入与权重)。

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
普通精确 Pull 会在任一 EP 成员缺少索引所需的设备信息时使用常规重排与输出恢复。
启用有界路由、低精度 Dispatch 或共享专家融合时，若有任一 EP 成员缺少所需设备信息，执行器会在初始化时报错。
实验性 `"bounded_device"` 保留设备端真实计数与容量校验，可省去稳态路由计数回读。该模式与 HotReplica 互斥。

`dispatch_mode` 选择 Pull 或 Push，`forward_dispatch_dtype` 单独选择前向 Dispatch 的载荷精度。
有界路由支持 Pull。使用有界 Push 时，需设置 `dispatch_mode="push"` 和 `forward_dispatch_dtype="mxfp8"`，
同时使用 UDMA、FC2 前加权和 `MegaMoeRecomputeOptions(permute=True)`。
执行器会自动使用索引 Dispatch，下文称为 MXFP8 索引 Push。
使用 BF16 载荷的 Push 时，应选择精确路由。

等长模式要求同次各成员的输入 token 数相同，接收容量按 `输入 token 数 × top_k` 向上对齐到 128 行，最少 128 行。
实际接收量须在容量内。

有界 Push 可通过 `device_route_token_bound` 指定不等长输入的共同上界。
单位是每个来源 rank 的原始输入 token 数，接收容量按 `上界 × top_k` 对齐计算。
EP 成员须使用同一上界。超出上界或接收容量会报错。

## 执行调优

### 公开实验性调优配置

多数用户可以使用默认配置。需要选择通信格式、设备路由或专家放置时，将 `MegaMoeTuningOptions` 传给执行器。
同一 EP 组须使用一致的配置。实验性字段及策略可能随版本调整。

| 字段 | 默认值 | 用途和限制 |
| --- | --- | --- |
| `dispatch_mode` | `None` | 可选 `"pull"` 或 `"push"`。普通路径默认 Pull，配置 HotReplica 后默认 Push |
| `initial_capacity_factor` | `None` | 初始容量倍数，Pull 源数据默认 1.0，Push 接收默认 1.25 |
| `capacity_growth_factor` | `None` | 容量增长倍数，默认 1.25。两个倍数均支持有限且不小于 1 的数值 |
| `dispatch_split`、`combine_split` | `4096` | 通信分片行数，须为 128 的正整数倍。Ascend 950PR&950DT系列产品上符合自动编排条件的 BF16 MTE Pull 会按容量调整值为 128 的分片设置 |
| `route_mode` | `"exact"` | 路由计数策略。可选 `"bounded_device"`，适用范围见[设备路由](#设备路由) |
| `device_route_token_bound` | `None` | MXFP8 索引 Push 的设备路由输入上界，须为正整数 |
| `expert_placement` | `None` | 传入 [HotReplica Planner](hot_replica.md) 启用自适应专家放置 |
| `replica_bank` | `"shared"` | HotReplica 缓冲区共享策略，可选 `"dedicated"` |
| `forward_dispatch_dtype` | `"bf16"` | 可选 `"mxfp8"`。要求 Ascend 950PR&950DT系列产品的 MXFP8 路径、UDMA、FC2 前加权和 `permute=True` |
| `backward_dispatch_dtype` | `"bf16"` | 可选 `"mxfp8"`。要求 MXFP8 前向 Dispatch，启用后会改变 dW2 的量化数值 |
| `scheduler` | `None` | 可传入 `MegaMoeSchedulerOptions` |
| `compute_split` | `None` | Token Wave 计算分片，支持 256 或 512 行，启用 Wave 后默认 256 |
| `shared_compute_split` | `None` | 共享专家计算分片。须为 64 的正整数倍，要求同时启用 Token Wave 和共享专家 |

### 调度选项

| `MegaMoeSchedulerOptions` 字段 | 默认值 | 用途和限制 |
| --- | --- | --- |
| `policy` | `None` | 自动选择。Ascend 950PR&950DT系列产品可指定 `"builder_order"`、`"two_expert_pipeline"`，MXFP8 UDMA Pull 或 MXFP8 索引 Push 可选择 `"token_wave"` |
| `queue_ready_lookahead` | `8` | 就绪查看范围，支持 1 至 256。Token Wave 使用自身的设备窗口，独立输入重放使用默认窗口 8 |
| `lowering` | `"auto"` | 可指定 `"dense"`，Atlas A2/A3系列产品上满足条件的 BF16 路径可指定 `"compact"` |
| `batch_experts`、`nominal_schedule` | `None` | Atlas A2/A3系列产品上 BF16 路径的实验选项。后者要求紧凑调度 |
| `priority` | `MegaMoePriorityOptions()` | 配置共享专家和路由专家的[调度优先级](#专家调度优先级) |
| `input_replay_quant` | `"deferred"` | 可选 `"first_expert"`，要求整专家 MXFP8 输入重算、路由任务优先和就绪窗口为 8 |
| `forward`、`backward` | `None` | 在 Ascend 950PR&950DT系列产品的整专家路径中，用 `PhaseScheduleOptions` 覆盖指定方向的 Cube 或 Vector 顺序。未指定的项继承 `policy` |

`CubeScheduleOptions.order` 和 `VectorScheduleOptions.order` 可选 `"two_expert_pipeline"` 或 `"builder_order"`。
`VectorScheduleOptions.comm_aiv_work_sharing` 默认为 `"default"`，沿用现有放置策略。Ascend 950PR&950DT系列产品
的整专家 MXFP8 反向可选 `"swiglu_grad_quant"`，最多将后半组本地专家各一半的 SwiGLU 梯度量化分片分配给通信 AIV。
后半组的专家数量按本地专家总数除以二向下取整。
EP32 或 EP64、32 个 Cube 核的配对输入重放配置会在任务边界先执行就绪的借用梯度。其他布局优先处理就绪通信。
以下配置只开启反向借核，两个方向的计算顺序继续继承预设。Token Wave 使用联合调度。

```python
from hyper_multicore.experimental import (
    MegaMoeSchedulerOptions,
    MegaMoeTuningOptions,
    PhaseScheduleOptions,
    VectorScheduleOptions,
)

scheduler = MegaMoeSchedulerOptions(
    backward=PhaseScheduleOptions(
        vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant"),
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
| `shared` | `None` | 指定[共享专家](#共享专家调度)前向或反向可提前执行的阶段。默认后置 |
| `routed` | `True` | 允许在 MXFP8 输入重算时优先推进路由任务。适用于 Pull 或 MXFP8 索引 Push。整专家策略要求就绪窗口为 8 |

两个字段可以同时设置，任务依赖仍决定何时可执行。以下示例允许融合共享专家的前向计算提前执行到 FC1，
并允许在满足条件时优先推进路由任务。

```python
from hyper_multicore.experimental import MegaMoePriorityOptions, MegaMoeSchedulerOptions

scheduler = MegaMoeSchedulerOptions(
    priority=MegaMoePriorityOptions(shared={"forward": "up"}, routed=True),
)
```
