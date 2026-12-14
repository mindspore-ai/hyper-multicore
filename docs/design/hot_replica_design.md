# HotReplica 设计

HotReplica 将动态专家放置与计算后端分离：Host Planner 根据逻辑路由计数输出配额，MegaMoE 将其物化为物理执行槽，并把副本权重搬运、token 通信与梯度归并纳入同一执行流水。公开接口与支持范围见 [HotReplica](../hot_replica.md)。

## 设计目标与整体结构

核心目标：降低最繁忙 EP rank 的计算与接收负载；将复制与梯度归回开销纳入成本决策（自动模式允许保持原属）；保持逻辑专家、源 token、概率及参数归属语义不变；以投影级就绪和分块 dW 通知实现通算重叠。当前成本模型为启发式估计，不作全形状不退化的数学保证。

| 层次 | 输入 | 输出与职责 |
| --- | --- | --- |
| 路由统计 | 各 source 有序 Top-K 路由 | EP 组逻辑计数、接收峰值与拓扑约束。 |
| Host Planner | 逻辑计数、形状、拓扑、成本与容量策略 | 不可变逻辑配额或保持原属（不持有设备资源）。 |
| 放置物化 | 逻辑配额、实际路由 | 物理槽映射、逐 source 配额、虚拟专家 ID 与通信元数据。 |
| MegaMoE 执行 | 物理路由、原属参数、资源约束 | 准入校验、绑定 workspace 与副本 bank、完成前反向与梯度归并。 |

```mermaid
flowchart TD
    A[EP 逻辑路由统计] --> B[Host Planner]
    B --> C{选择原属布局?}
    C -->|是| H[普通 MegaMoE]
    C -->|否| D[物化并验证物理路由]
    D --> E{资源与协议校验通过?}
    E -->|是| F[绑定副本并执行 MegaMoE]
    E -->|否| G{布局可选且原属布局满足硬约束?}
    G -->|是| H
    G -->|否| I[报告错误]
    F --> J[结果还原与梯度归并]
    H --> J
```

可选布局在副本缓冲或 workspace 分配超出堆预算，或训练所选 partial dW 缺少融合回传协议时，可以回到原属布局。
回退后重新验证并准备原属 workspace。强制布局遇到上述失败时直接报错。无效输入、EP 配额不一致或不支持的设备也直接报错。

## 放置模型与成本决策

- **逻辑与物理映射**：设 EP=P、总专家 E、每 rank 原属 L=E/P。每个逻辑专家有唯一 owner；guest 槽仅为临时物理执行位。对每个 source 与逻辑专家，分配到 owner 及 guest 槽的行数之和须等于 `C[s, e]`。槽上限、空槽零行、逐位置逻辑身份守恒与全组一致均为硬约束。
- **成本模型**：内置 BF16 planner 将计算（训练按 18·H·I、前向按 6·H·I 换算）、固定启用开销与副本传输换算为等效 GEMM 行数：

```text
delta = (candidate_peak_rows - home_peak_rows) * compute_cost + setup_cost + transfer_cost
transfer_cost = sum(max(owner_price * peak_sent, guest_price * peak_received) for each phase)
```

其中 `peak_sent`/`peak_received` 为乘以跨节点倍率后的副本边权峰值，系数来自既定 BF16 校准。自动策略先判断理想均衡能否偿付启用开销，再比较原属、单槽与多槽候选；显式 `receive_capacity_percent` 超限时优先满足硬上限，必要时触发容量修复搜索。

- **搜索与物化**：内置策略依据原属峰值与拓扑边权构造离散水填目标及均值/硬上限候选，执行前缀搜索比较全组峰值与传输开销，代价相近时依次比较物理槽宽度、边权、移动数与峰值。配额依源本地性与固定顺序逐 source 生成；Native Host（C++）与 Python 保持一致规划语义。

## MegaMoE 执行适配

- **前向通算重叠**：原属与 guest 槽进入同一物理计划，原属权重立即可用，guest 的 W13 / W2 按消费顺序分别做投影级权重就绪等待，避免全局前置屏障。Push/Pull 仅改变分发方向，不改变权重与归属合同。

```mermaid
flowchart LR
    D[Token 分发] --> H1[原属 FC1] --> HA[原属激活] --> H2[原属 FC2] --> C[结果回传]
    D --> G1[副本 FC1] --> GA[副本激活] --> G2[副本 FC2] --> C
    W1[复制 W13] --> G1
    W1 --> W2[复制 W2] --> G2
```

- **反向投影与梯度归并**：反向按 W2、W13 顺序准备权重（可复用已确认驻留或快照）。各物理槽对本槽 token 完成完整归约后按 band（输出矩阵分段，非未归约 split-K）写出 BF16 或 FP32 partial；owner 待所有 partial 就绪后以 FP32 固定顺序归并并写回参数梯度，再发 ACK 释放 guest 存储。训练态（含 checkpoint 首次无梯度前向）要求融合 dW band 协议，普通无梯度可执行 staged 预取。
- **A3 compact 反向调度**：Cube 按完整投影阶段执行。为 owner 预留梯度归并核后，按剩余 Vector 工作核数和每核可扫描深度检查队列覆盖范围。若无法覆盖全部任务，Vector 工作队列先排派发任务，避免对端等待的派发被依赖同一投影的激活或回传任务挡住。能覆盖时保留交错顺序。

## 资源、重算与诊断

- **资源与生命周期**：提交前独立校验接收行数、物理堆预算与梯度协议；原属与副本共享 workspace，副本 bank 支持 shared/dedicated；执行租约维护 stream 顺序、代际计数与 SHMEM 堆重建重绑（通用机制见 [MegaMoE 设计](mega_moe_design.md#状态与资源生命周期)）。
- **激活重算**：每次 checkpoint 持有独立记录，校验参数逻辑版本、有序路由与 EP 一致性；非重入须确认原布局，重入未命中可重规划。布局重放、权重复用与激活复用分层校验。
- **诊断统计（`PlacementResources.statistics`，内部维护用）**：`invocations`（进入选择）、`placement_candidates`（进入绑定校验）、`heap_rejections` / `protocol_rejections`（堆/协议拒绝）、`placements` / `*_bindings`（实际提交前向及按模式计数）、`route_replays` / `route_replay_misses`、`skipped_recomputes`。Profiler 关注权重等待、梯度归并及 ACK；Dump 差异见 [分布式采集](../diagnostics.md#分布式采集)。

## 后端实现说明与源码索引

当前交付 Atlas A3系列产品的 BF16 MTE Push/Pull。产品范围与功能限制见 [HotReplica 支持范围](../hot_replica.md#支持范围)。bank 以 BF16 专家记录为容量单位：BF16 partial 分配 `2L`、FP32 partial 分配 `3L` 量级（必要时补齐对齐），两种协议 guest 上限均为 `L`。副本 Pull 按实际有效行数切分 GET（空分片亦发完成事件，连续分片达 4 MiB 用 32 KiB 块）；上游版本见 [依赖锁](../../hyper_multicore/_build/dependencies.lock.json)。

| 职责 | 当前入口 |
| --- | --- |
| 实验接口 / Planner 合同 | [experimental](../../hyper_multicore/experimental/__init__.py)、[planner/api.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/api.py) |
| 内置策略与 Native 搜索 | [planner/hot_replica.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/hot_replica.py)、[planner/receive.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/receive.py) |
| 物化校验与资源准入 | [placement.py](../../hyper_multicore/modules/mega_moe/hot_replica/placement.py)、[bf16/resources.py](../../hyper_multicore/modules/mega_moe/hot_replica/bf16/resources.py) |
| 投影就绪与梯度回传 | [bf16/pipeline.py](../../hyper_multicore/modules/mega_moe/hot_replica/bf16/pipeline.py)、[replica_gradient_bands.h](../../hyper_multicore/ops/common/mega_moe/replica_gradient_bands.h) |
| 重算记录 | [checkpoint.py](../../hyper_multicore/modules/mega_moe/hot_replica/checkpoint.py) |
