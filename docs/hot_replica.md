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
| MXFP8 / UDMA / `forward_fx` | 不支持 | 不支持 | 不支持 |

要求显式 EP 组（至少 2 rank）、各 rank 有效配置一致、芯片标识 `ascend910_93`，且活跃训练副本必须具备所选精度的融合梯度回传协议（不允许仅 staged 权重预取）。
HotReplica 使用精确路由，与 `route_mode="bounded_device"` 互斥。

## 接口说明

`HotReplicaPlanner`、`BasePlanner`、`PlacementRequest`、`ExpertPlacement` 及 `MegaMoeTuningOptions` 均从 `hyper_multicore.experimental` 导入（实验接口）。

### HotReplicaPlanner

`HotReplicaPlanner(*, replica_slots_per_rank=None, receive_capacity_percent="auto", cross_node_cost=None)`

| 参数 | 默认值 | 含义与约束 |
| --- | --- | --- |
| `replica_slots_per_rank` | `None` | 每 rank 副本槽上限；默认等于每 rank 原属专家数 L，显式值须为 1..L 整数（上限而非每次实际副本数）。 |
| `receive_capacity_percent` | `"auto"` | `"auto"` / `None` 按成本自动决策；`>= 100` 整数作为每 rank 接收行数的硬上限 `ceil(T * p / (100 * P))`（按 Top-K 展开总行数 T 计，与 SHMEM 字节上限不同）。 |
| `cross_node_cost` | `None` | 跨节点副本传输相对成本倍率（`None` 等同 1.0，须为有限正数，非带宽限制）。 |

设置显式百分比后，若原属峰值超限，执行器必须找到并执行满足限制的布局（即使净收益非正），找不到可行布局则报错。

### 与 MegaMoE 配置的关系

| 配置 | 含义 |
| --- | --- |
| `MegaMoeTuningOptions.expert_placement` | `None`（默认）关闭，或传入 `HotReplicaPlanner` / 自定义 `BasePlanner`。 |
| `MegaMoeTuningOptions.replica_bank` | `"shared"`（默认）串行借用兼容副本缓冲区；`"dedicated"` 独占缓冲区（须同时设置 planner）。 |
| `MegaMoeTuningOptions.dispatch_mode` | `"push"` 源端写入或 `"pull"` 目标端读取；结果合并均使用 PUT。 |
| `MegaMoeNumericsOptions.partial_weight_grad_dtype` | `None` / `"native"` 使用 BF16 partial；`"float32"` 使用 FP32 partial，适用于所有被拆分专家。 |

其他数值与调度选项见 [MegaMoE 接口](mega_moe.md#接口说明)。融合副本步使用逐专家任务，不使用同阶段专家批处理以保留独立投影就绪依赖。

### 自定义放置策略

继承 `BasePlanner` 实现 `plan(request)`，带参策略须覆写 `configuration_key()` 返回 EP 组一致的稳定字符串（不含 rank 局部或可变状态）。所有 rank 对同次请求须返回相同 `ExpertPlacement` 或同返 `None`。

- `PlacementRequest`（只读 Host 数据）：`counts_by_source`（P×E 逻辑计数）、`maximum_received`、`total_rows`、`rank`、`hidden_size`、`intermediate_size`、`cube_cores`、`training`、`checkpointing`（checkpoint 首次无梯度前向按训练合同处理）、`ordinary_receive_capacity`（已提交普通 Push workspace 行数或 `None`，非硬上限）、`apply_probs_before_fc2`、`rank_nodes`（空 tuple 表示未提供拓扑）、`dispatch_mode`、`transport_engine`。
- `ExpertPlacement`：`copies_by_rank`（P×G 副本槽到全局逻辑专家 ID，`-1` 为空槽，宽度一致）与 `dispatch_counts`（P×`P*(L+G)` 逐 source 配额，空槽须为 0）。例（EP=2, E=4, rank 1 放专家 0 副本将 12:2 调为 7:7）：

```python
ExpertPlacement(copies_by_rank=((-1,), (0,)), dispatch_counts=((3, 0, 0, 1, 0, 3), (4, 0, 0, 1, 0, 2)))
```

执行器校验逐 source 守恒、槽映射与 EP 全组一致性，并完成 token 映射；自定义 planner 不分配设备资源或执行通信。

## 训练与资源管理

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
