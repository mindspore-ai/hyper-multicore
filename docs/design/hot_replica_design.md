# HotReplica 设计

HotReplica 根据逻辑路由计数在 Host 或设备上规划执行配额。MegaMoE 将其物化为物理执行槽，并把副本权重搬运、token 通信与梯度归并纳入同一执行流水。公开接口与支持范围见 [HotReplica](../hot_replica.md)。

## 设计目标与整体结构

规划器估计最繁忙 rank 的计算与接收负载，并计入权重复制和梯度归并的成本。自动模式可以保留原属布局。执行器保持逻辑专家、源 token、概率和参数归属不变，利用投影级就绪事件和分块 dW 通知掩盖通信。成本估计依赖形状和实际路由，部分负载仍可能变慢。

新旧入口先在构造阶段解析成同一份执行配置。这里确定通信精度、归约顺序和调度方式，再按 EP 拓扑计算槽位与接收上界。保留是否显式要求融合的标记，用于区分工作空间不足时应报错还是改用独立设备规划。首次调用按输入所在设备绑定权重布局和梯度协议，所有成员确认成功后才发布共享资源。

| 层次 | 输入 | 输出与职责 |
| --- | --- | --- |
| 路由统计 | 各 source 有序 Top-K 路由 | EP 组逻辑计数、接收峰值与拓扑约束。 |
| Host Planner | 逻辑计数、形状、拓扑、成本与容量策略 | 不可变逻辑配额或保持原属（不持有设备资源）。 |
| 设备规划器 | 设备端逻辑计数、借入槽预算、可达性与接收倍率 | 选择 K64 切点和副本边，生成物理计数与映射。 |
| 放置物化 | 逻辑配额、实际路由 | 物理槽映射、逐 source 配额、虚拟专家 ID 与通信元数据。 |
| MegaMoE 执行 | 物理路由、原属参数、资源约束 | 准入校验、绑定 workspace 与副本 bank、完成前反向与梯度归并。 |

```mermaid
flowchart TD
    A[EP 逻辑路由统计] -->|A3 BF16 旧入口或自定义策略| B[Host Planner]
    A -->|A3 和 950 的 BF16 或 950 的 MXFP8| K[设备规划与物理计数校验]
    K -->|有界| F
    K -->|精确| L[按物理计数摘要准备空间] --> F
    K -->|失败| I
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

Host 规划的可选布局在副本缓冲或 workspace 分配超出堆预算，或训练所选 partial dW 缺少融合回传协议时，可以回到原属布局。
回退后重新验证并准备原属 workspace。强制布局遇到上述失败时直接报错。无效输入、EP 配额不一致或不支持的设备也直接报错。

## 设备规划

`MegaMoeRoutingOptions` 只描述策略、路由上界和传输格式。构造阶段将它与执行预设解析成资源规格，全组核对策略标识、槽数、倍率、精度和传输模式。首次绑定还需核对制品能力和可达性。Host 自定义策略的对象与设备规划输入分离。

`DevicePlacement` 管理一次逻辑计数交换、设备落位、精确或有界的空间决策和物理元数据。每次前向生成一份物理计划，反向可直接使用它。设备规划器只长期持有拓扑与约束。权重发布和梯度归并使用按需租用的对称缓冲区，已经释放的租约不能充当重算快照。MXFP8 融合路径在核内执行同样的规划规则，独立缓存拓扑输入。

内置 HotReplicaPlanner 按全组逻辑计数规划，每卡先尝试借入一个专家，同一原属卡可借出多个。整段 Push 可按来源交换和分段接收。容量不足时按来源顺序用多槽切分，内部切点按 64 行对齐。两条路径共享固定宽度执行图，空槽只占空间。传输前校验行数守恒、映射区间和各卡接收量。

多槽修复先按相同分块分配。若最后一个槽位只能装下同一专家的一段，规划器可将相邻的段合并，再按接收卡的实际余量放置。多卡同时超限时还会尝试只迁移超出目标的后缀，保留 K64 对齐的原属前缀。每次重试都从原始计数重建，保留先前已成功的方案及归约顺序。

当每卡可用槽数不足以给出与输入大小无关的对齐余量时，用本轮行数计算备用上限。设目标为 C，槽数为 S，接收百分数为 P，取每块 `ceil(100 × C / (S × P)) + 63` 行，按 S + 1 块计算并截断到未填充的接收硬限。只有本轮目标内的修复失败后才使用这部分余量。例如 EP4、每卡 1 个专家、Top1、每卡上界 64、倍率 1.25 时，硬限为 80 行。每卡实际 32 个 token 全部路由到同一专家，目标仅 40 行，装不下一个 K64 块。使用备用空间可得到 64、64、0、0。硬限不足 64 行则本例无解。修复采用启发式搜索，未找到落位时会报错。

`preserve_token_order=True` 仍执行原有匹配、配额调整和借入卡交换。生成物理区间时，用各来源的连续前缀与已选区间求交，跳过跨来源的分组重排。分批 Push 仍按同一行切点划分前后两段，保留原属槽的前缀和借入槽两批的完成信号。一个来源可以跨越切点，第二段直接接在第一段之后。槽内的来源顺序与是否分批无关，反向 TN 仍按完整物理槽归约。

精确模式读回落位后的物理计数摘要，按全组最大输入长度准备源端，按本卡实际接收量分配计算缓冲区。Push 的共享接收区按全组物理峰值扩容。首次 Push 规划若使用了来源前缀且实际输入超过分段长度，全组会用分段布局重新规划并刷新摘要。有界模式沿用预留容量。

### BF16 权重与重放

BF16 设备路径使用同一份物理配额生成每个 rank 的借入和借出表。结合本地专家的行数前缀，记录空原属专家、各投影的就绪信号和归并次序。每个 rank 至多有 64 个原属专家，两段掩码分别覆盖 0–31 和 32–63，包含两个端点。角色表需要 `8 + 4 × EP × S + L + S` 个 32 位字，向上对齐到 8 个字后不得超过 8192，其中 L 为每卡原属专家数，S 为借入槽数。构造时由桥接层检查。

| 协议 | TN 部分和 | 原属输出 | 使用场景 |
| --- | --- | --- | --- |
| 2 | FP32 | BF16 | A3 在有借出边时用 FP32 临时区，最后一条边归并后转回 BF16 |
| 3 | BF16 | BF16 | A3 使用 BF16 部分和，归并时按 FP32 执行 |
| 4 | FP32 | FP32 | Ascend 950、FP32 根张量，以及需要独立 FP32 归并空间的 A3 双角色路径 |

梯度表显式记录精度协议。没有借出边的卡可没有临时区，仍需按正确的输出步长写本地梯度。A3 允许借入和借出互斥的设备角色复用接收区。MoonEP 可同时具备两种角色，使用 FP32 部分和时保留独立 FP32 目标，随后由 autograd 按参数类型转换。Ascend 950 只接受协议 4。对于空原属专家，先清零该协议的实际累加区。

BF16 的输入重放和激活重算只从原物理图抽取相应任务，沿用工作核分配和事件依赖，不执行 FC1 或 FC2 矩阵乘。重放 Dispatch 的完成条件覆盖每个本地专家，包括无出边卡。保存的映射随各自的前向上下文存活，多次前向、反序反传和跨流复用不能覆盖该映射。

### MXFP8 执行

Token Wave 使用独立的设备规划结果。前向已接收 MXFP8 行表示且需要保存输入时，每个行块以收到的数据和 scale 生成反向需要的列表示。无梯度前向和重放输入的前向均跳过此任务。反向重传 MXFP8 X 的索引 Pull 直接复用重放区的源张量和映射，尾部只保留打包的消息与量化 scale。启动前校验重放区、共享专家和通信尾部的边界。Python、原生适配器与核内任务描述必须来自配套制品。

融合共享专家时，控制表仍以原属和借入槽为界。启动描述符的 `replica_operands` 标出本地 Dense 操作数的起点，零表示沿用原有布局。共享专家使用本地实际 token 数和独立的事件区间。共享矩阵乘由 Cube 执行，向量任务分配到预取和回传辅助核以外的数学核。允许提前的共享任务按 FIFO 填充路由任务的等待时间。只有路由专家 TN 事件可以触发副本梯度回传。

Pull 在扩容后将逻辑排列写入共享源区，持有该区直到前向调用结束。Dispatch 按当前物理槽的 Combine 偏移反向读取，反向重新发布 dY。Combine 始终使用 PUT。

选择性重算沿用前向的物理槽、接收硬限和排列映射。输入重放恢复 X 列轴，复用已有落位和概率。索引 Dispatch 可按前向量化格式重放，或从 BF16 输入重新生成列表示。以下描述整专家分段路径。

- Push 在反向图内重放。各通信核按原队列先发 dY，再发 X，最后回送 dX。X 用独立的发送和接收区，避免 dX 提前写入或 dY 尚未读完时覆盖数据。原属槽按完整范围发送，借入槽保留两段不同偏移。每个物理槽收齐全部来源和分片后才能量化 X。数学核在发出本槽 dU 完成信号后恢复 X 列轴。dW1 同时等待 dU 和 X，dA、dW2 和 dX 保留原有依赖。使用双段 FIFO 流水时，原属槽先执行两段 dX，让 X 列量化和 dX 并行。借入槽仍先执行 dW1，以便尽早回传。FP32 梯度回传仍等待各自的完整 TN 事件。
- Pull 在反向图前独立执行路由输入重放，复用原有事件区布局。共享专家的重算和梯度仍由原反向路径处理。

激活重算在反向两段 dY 就绪后按完整专家恢复列轴和未加权激活，dW2 与两段 dA 都等待该专家的完成事件。反向工作空间仍按接收容量准备，跨层保存量随启用的重算项减少。

权重按投影预取，前向和重算使用当前列轴，反向使用当前行轴。每槽有独立授权和完成信号，同一原属专家的 FP32 梯度按接收卡和槽号归并，读完确认后才可复用。

### 设备槽位预算

令每卡原属专家数为 H，借入槽数为 S，a = S × `receive_factor`。自动预算要求 `a > S+1` 且 `4Ha ≥ (H+S+1)²`。本轮目标 C 内多槽修复仍失败时，若分母为正，可在预留硬限内提高到 `ceil(64(S+1)a/(a−S−1))` 行。
在两两可达且满足上述两式时，令 D = floor(C/(S+1))，则 `D−63 ≥ C/a` 为充分条件。每卡原属行数除以 C 记为 x。冷卡至少可接收 S−ax 个不超过 D 的片段。超限卡从最大专家迁出后缀，每次至少移走 D−63 行，直到达标或可以迁整专家。迁整专家至多需要 `ceil(H(1−1/x))` 个，由 `ax + H/x ≥ H+S+1` 知总需求不超过 ax−S。全组平均 x 不超过 S/a，可用槽足够。

### MoonEP 均衡策略

[MoonEPPlanner](../hot_replica.md#moonepplanner) 与 HotReplicaPlanner 共享一次逻辑计数交换、专家计数前缀、源端排列、Dispatch、计算、预取及 FP32 梯度回传。MoonEP 的均衡规则决定专家、配额及槽号。

有界 MXFP8 索引 Push 和 Pull 的融合路径在拓扑表末尾追加 MoonEP 策略标识，调用与独立规划相同的设备算法。规划临时空间包含额外的区间游标。渲染时，先计算所有借出段，再按早于原属卡的目标卡已取走的行数调整原属段起点。前向输出与反向 dX 复用原始 Top-K 映射，归约时保留单个连续的 FP32 累加段，每个 token 按选择顺序累加。

1. 按总行数均分，余数每卡一行分给编号靠前的 rank。每次选超额最多的原属卡，填满缺口最大的卡，同值取小卡号。每卡平均行数达到 `3 × 原属专家数 × 64` 时，两端都在 `原属专家数 × 64` 的容差内即可停止。
2. 每个目标最多只有一个借出方。按剩余配额从大到小选择目标，从该借出方余量最大的原属专家分配，同值取小编号。每个专家按目标卡号依次划分区间，原属卡也参与排序。容差模式下内部切点向下对齐到 64，最后一个非空目标保留尾块。
3. 对每个目标按借入行数降序放置借槽，同行数取较大专家号。各源卡用计数前缀与区间相交计算物理偏移。借入卡号小时相应前移借入区间，原属区间的起点跳过这些行。禁用来源交换，保持同一专家按来源卡、源 token 和选择位置排序。
4. 前乘输出与 dX 按 Top-K 选择顺序做 FP32 累加。独立归约可按列分块，每个块保留完整的选择顺序。超过 8 个选择时逐批累加，最后只做一次 BF16 舍入。索引执行器使用单段归约。

有界模式的自动预留按每卡输入上界乘以 Top-K 得到 M，每卡原属专家数为 H。记本轮平均展开行数向上取整为 A，故 A 不超过 M。平均行数不足 `192H` 时按精确配额切分，峰值不超过 A。达到阈值后，每个连续区间两端向下对齐，区间最多增长 63 行。按是否获得借入配额分两种情况。

- 获得配额的卡在匹配时已补齐到目标，不再参与后续匹配。原属和借入共至多 2H 个区间，峰值不超过 `A + 126H`。
- 未获得配额的卡允许保留 `64H` 行超额，至多 H 个原属区间，峰值不超过 `A + 127H`。

因此当 M 达到阈值时预留 `M + 127H` 即可，否则预留 M。设备对本轮实际平均行数的两倍校验仍然成立，因为启用取整时平均行数至少为 `192H`。显式倍率只覆盖预留硬限，不参与匹配和切分，变长输入仍使用相同的落位规则。

## A3 BF16 Host 放置模型与成本决策

- **逻辑与物理映射**：设 EP=P、总专家 E、每 rank 原属 L=E/P。每个逻辑专家有唯一 owner；guest 槽仅为临时物理执行位。对每个 source 与逻辑专家，分配到 owner 及 guest 槽的行数之和须等于 `C[s, e]`。槽上限、空槽零行、逐位置逻辑身份守恒与全组一致均为硬约束。
- **成本模型**：内置 BF16 planner 将计算（训练按 18·H·I、前向按 6·H·I 换算）、固定启用开销与副本传输换算为等效 GEMM 行数：

```text
delta = (candidate_peak_rows - home_peak_rows) * compute_cost + setup_cost + transfer_cost
transfer_cost = sum(max(owner_price * peak_sent, guest_price * peak_received) for each phase)
```

其中 `peak_sent`/`peak_received` 为乘以跨节点倍率后的副本边权峰值，系数来自既定 BF16 校准。自动策略先判断理想均衡能否偿付启用开销，再比较原属、单槽与多槽候选；显式 `device_route_receive_factor` 超限时优先满足硬上限，必要时触发容量修复搜索。

- **搜索与物化**：内置策略依据原属峰值与拓扑边权构造离散水填目标及均值/硬上限候选，执行前缀搜索比较全组峰值与传输开销，代价相近时依次比较物理槽宽度、边权、移动数与峰值。配额依源本地性与固定顺序逐 source 生成；Native Host（C++）与 Python 保持一致规划语义。

## A3 BF16 执行适配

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

## A3 BF16 Host 资源、重算与诊断

- **资源与生命周期**：提交前独立校验接收行数、物理堆预算与梯度协议；原属与副本共享 workspace，副本 bank 支持 shared/dedicated；执行租约维护 stream 顺序、代际计数与 SHMEM 堆重建重绑（通用机制见 [MegaMoE 设计](mega_moe_design.md#状态与资源生命周期)）。
- **激活重算**：每次 checkpoint 持有独立记录，校验参数逻辑版本、有序路由与 EP 一致性；非重入须确认原布局，重入未命中可重规划。布局重放、权重复用与激活复用分层校验。
- **诊断统计（`PlacementResources.statistics`，内部维护用）**：`invocations`（进入选择）、`placement_candidates`（进入绑定校验）、`heap_rejections` / `protocol_rejections`（堆/协议拒绝）、`placements` / `*_bindings`（实际提交前向及按模式计数）、`route_replays` / `route_replay_misses`、`skipped_recomputes`。Profiler 关注权重等待、梯度归并及 ACK；Dump 差异见 [分布式采集](../diagnostics.md#分布式采集)。

## 后端实现说明与源码索引

A3 BF16 MTE Push/Pull 的 bank 以 BF16 专家记录为容量单位。BF16 partial 分配约 `2L`，FP32 partial 分配约 `3L`，两种协议的 guest 上限均为 `L`。副本 Pull 按有效行数切分 GET。A5 MXFP8 Push / Pull 在设备上选择 K64 区间，按投影预取权重，FP32 梯度回传使用独立的 UDMA helper 队列。 [依赖锁](../../hyper_multicore/_build/dependencies.lock.json)

| 职责 | 当前入口 |
| --- | --- |
| 入口与执行配置 | [routing.py](../../hyper_multicore/modules/mega_moe/routing.py)、[configuration.py](../../hyper_multicore/modules/mega_moe/configuration.py) |
| 放置策略与接收预算 | [config.py](../../hyper_multicore/modules/mega_moe/hot_replica/config.py) |
| 跨精度设备落位与缓冲区 | [device_route.py](../../hyper_multicore/modules/mega_moe/hot_replica/device_route.py)、[pool.py](../../hyper_multicore/modules/mega_moe/hot_replica/pool.py) |
| BF16 角色与重放 | [bf16_device.cpp](../../hyper_multicore/modules/mega_moe/hot_replica/csrc/bf16_device.cpp)、[replay.py](../../hyper_multicore/modules/mega_moe/backends/bf16/replay.py) |
| 自定义策略 | [experimental](../../hyper_multicore/experimental/__init__.py)、[planner/api.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/api.py) |
| 内置策略与 Native 搜索 | [planner/hot_replica.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/hot_replica.py)、[planner/receive.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/receive.py) |
| 物化校验与资源准入 | [placement.py](../../hyper_multicore/modules/mega_moe/hot_replica/placement.py)、[bf16/resources.py](../../hyper_multicore/modules/mega_moe/hot_replica/bf16/resources.py) |
| 投影就绪与梯度回传 | [bf16/pipeline.py](../../hyper_multicore/modules/mega_moe/hot_replica/bf16/pipeline.py)、[replica_gradient_bands.h](../../hyper_multicore/ops/common/mega_moe/replica_gradient_bands.h) |
| 重算记录 | [checkpoint.py](../../hyper_multicore/modules/mega_moe/hot_replica/checkpoint.py) |
