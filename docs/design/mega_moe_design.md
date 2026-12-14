# MegaMoE 设计

本文面向需要修改或扩展 MegaMoE 的开发者，解释分布式计算、精度后端、任务调度和资源管理如何协作。
接口、数值选项和调用方责任见[MegaMoE 特性指南](../mega_moe.md)；task、执行配置和设备 runtime 的公共模型见
[系统架构](../architecture.md)。

## 设计目标与整体结构

MegaMoE 将专家分发、计算和结果恢复结合起来，使不同专家或数据块的工作可以在依赖满足后并行执行。
路由和通信资源由公共前端管理，精度后端解释具体计算；这样两种精度可以共用分布式调用流程，
同时保留各自的量化、参数布局和反向保存方式。

| 部分 | 负责的内容 | 与其他部分的关系 |
| --- | --- | --- |
| 公共前端与调用准备 | 检查输入、解释 EP 归属、准备路由并收敛跨 rank 错误 | 将路由结果和当前权重交给所选后端 |
| BF16 / MXFP8 后端 | 数学图、参数绑定、plan 与自动微分 | 使用共享通信资源，保存各自反向需要的状态 |
| 共享资源管理 | 容量、workspace 绑定、共享、扩容与关闭 | 管理存储使用期，不持有模型专家参数 |
| 任务编译与设备执行 | 将计算展开为任务，并按队列与依赖执行 | 消费后端生成的描述，与组件通信协议协作 |

当前实现可从[组件入口](../../hyper_multicore/modules/mega_moe/module.py)、
[调用准备](../../hyper_multicore/modules/mega_moe/invocation.py)和
[共享资源管理](../../hyper_multicore/modules/mega_moe/resources.py)沿调用链阅读。

## 分布式计算与数据流

EP 子组内部交换各自的 CANN bootstrap ID，建立对应的通信域，不使用共享 WORLD rendezvous 端口。
这使 PP/DP 下的独立 EP 子组能够分别初始化；同一进程的活动 SHMEM 成员仍受特性指南中的 EP 绑定约定约束。

Router 在源 rank 上为每个 token 选择全局专家编号。分发把输入行交给专家所在的 owner rank，
owner 使用本地专家权重执行 FC1、SwiGLU 和 FC2，再把结果送回源 rank 恢复 token 输出。
路由准备得到实际接收计数与映射，使源 token 数、owner 接收行数和返回顺序能够分别处理。

Push 由源 rank 发起 PUT，Pull 由 owner 发起 GET；两者的 combine 都使用 PUT。
因此改变分发方向也会改变源数据何时可以复用，调用结束必须覆盖相应的通信完成协议。
数值选择独立于传输方向，裁剪和概率加权的精确定义由[数值配置](../mega_moe.md#数值配置)维护。

AIV 执行传输及激活任务，AIC 执行 grouped matmul。不同专家或数据块在依赖允许时可以重叠执行，
从而减少串行 kernel 发射和计算、通信相互等待的边界。

### BF16 反向

以下沿用[前向计算关系](../mega_moe.md#用途与计算关系)中的符号和 EIO 权重表达，记专家输出梯度为 dY。
下面以不在 SwiGLU 内额外施加概率的链式求导为骨架：

| 阶段 | 数学关系 | 主要依赖 |
| --- | --- | --- |
| act_grad | dA = dY · W2ᵀ | 分发后的 dY 与当前 W2 |
| w2_grad | dW2 = Aᵀ · dY | 保存的 A 与分发后的 dY |
| swiglu_grad | dU = SwiGLUBackward(dA, U) | dA 与保存的激活输入 |
| gate_grad | dX = dU · W1ᵀ | dU 与当前 W1 |
| w1_grad | dW1 = Xᵀ · dU | 保存或恢复的 X 与 dU |
| combine | 返回 dX，恢复输入梯度的 token 顺序 | gate_grad 的输出 |

act_grad 与 w2_grad 有共同的 dY 来源，但不存在彼此的数学依赖。
gate_grad 与 w1_grad 都消费 dU；w1_grad 并不以 gate_grad 的计算结果作为输入。
combine 需要 dX。实际并行度还取决于任务填充、任务依赖事件（下文简称依赖事件）和核放置。

反向图的任务填充使用不同计数推进方式，将激活梯度、权重梯度与返回传输纳入相应依赖事件和终止条件。
具体输入布局及依赖计数增量由 [BF16 backward graph](../../hyper_multicore/modules/mega_moe/backends/bf16/backward/graph.py)
与任务 filler 共同确定。

## 精度后端与计算适配

公开 `activation` 在构造时确定，内部以不可变 `activation_parameters` 经资源配置传入 spec 和 plan。
[BF16 激活模块](../../hyper_multicore/modules/mega_moe/backends/bf16/activation.py) 负责前后向节点构建和在线 tiling，现有 DAG 继续连接相同的张量端口。
BF16 worker 使用对应的上游激活内核。SiTUGLU 前反向任务通过各自的激活 tiling 读取两个 FP32 参数，动态尾块只调整任务内的实际行数。
任务描述符保持 576 字节；普通计划的 push/pull 协议号为 0/1，包含 SiTUGLU 的计划为 2/3。EP 配置一致性检查比较激活参数，反向保留对应前向的 plan。

BF16 的 plan 将实际 H/I 传给 GMM 与 SwiGLU tiling 准备逻辑。
当前[前向 tiling](../../hyper_multicore/modules/mega_moe/backends/bf16/forward/tiling_tables.py)和
[反向 tiling](../../hyper_multicore/modules/mega_moe/backends/bf16/backward/tiling_tables.py)
按任务分块选择模板并填入尺寸；A5 还通过计算适配器解释实际 GMM 问题与 SwiGLUGrad 参数，具体支持的尺寸范围因架构而异。

两种精度共用公开调用入口、外部参数持有方式、路由准备、资源生命周期及传输机制，
数学图、物理参数与保存方式仍各自实现。

| 内部状态 | BF16 | MXFP8 |
| --- | --- | --- |
| 梯度存储 | 按 counts 处理冷专家 dW；已消费的 dispatch 暂存可以用于 dX | partial dW 由 TN 任务完整覆盖，空专家在设备内清零；dX 单独分配 |
| 反向保存 | 保存对应调用的激活、映射和 plan | 保存反向所需结果及原始权重 root，反向重新解析物理存储 |

BF16 前向的任务图由组件生成。FC2 前概率加权的反向需要恢复未加权激活，数值关系见
[FC2 前加权的反向计算](../mega_moe.md#fc2-前加权的反向计算)。
这些计算在激活及其反向 task 内使用局部存储和局部同步信号，不为每个 task 单独发射概率算子。
实现见[概率数学 helper](../../hyper_multicore/ops/common/mega_moe/routing_probabilities.h)。

### MXFP8 计算与保存

MXFP8 在分发后的专家输入及中间激活上准备量化数据，GMM 使用相应数据与 scale 描述符。
模型提供当前权重 root 的前向列布局和反向行布局；反向重新解析当前物理存储，不能依赖之前的临时权重 view。
后端单独管理量化张量、计算中间结果、partial dW 与反向需要的状态。
Ascend950 的动态双轴量化和 SwiGLU GroupQuant 前反向使用锁定的 CANN 9.2 源码。
SwiGLU 任务从描述符读取 SiLU 前裁剪阈值，并按专家起点写入行向、列向数据及 scale。

这一后端仍使用公共的路由、传输与结果恢复机制；量化步骤、task 划分和 native 算子 buffer-list 由
[MXFP8 graph](../../hyper_multicore/modules/mega_moe/backends/mxfp8/graph.py)、
[execution](../../hyper_multicore/modules/mega_moe/backends/mxfp8/execution.py)及
[权重绑定](../../hyper_multicore/modules/mega_moe/backends/mxfp8/weights.py)独立维护。

共享专家用独立的单组 group list 绑定量化任务。启用 `shared_single_axis` 时，前向 BMM1 只依赖 X 行量化。
需要保存 X 列表示时，单独的 AIV0 任务等待共享 SwiGLU，遇到共享 BMM2 的 Stream-K 则等待归并完成。
前向优先调度终点为 `down` 时，列量化和其他共享阶段一起进入候选队列，否则留在 AIV0 队尾。
NT、NN、TN 矩阵乘使用 Dense BMM
任务，描述表保存 CANN tiling key 和原始记录，按实际本地 token 数缓存。
Eager Dense tiling 首次通过 TBE 注册当前 OPP 的 tiling 库，后续新 shape 复用进程内的 CANN 注册入口，
继续按实际矩阵形状生成描述符。图编译上下文和 tuning bank 沿用 TBE 入口。
共享专家从首个缓存 miss 开始复用同一个 CANN 编译平台上下文，贯穿当次各阶段的 tiling 生成。
进程内的 Dense tiling LRU 保存最多 1024 份描述符。
每个共享矩阵乘在每条 Cube 队列上各放一个任务。普通 BMM 由 Blaze 按逻辑 Cube 数划分
M/N 输出块。Stream-K 保留 CANN 决定的 K 分片与归并顺序，把原生工作映射到 MegaMoE 的
Cube 和偶数 AIV。所有 Cube 任务发布完成事件后，偶数 AIV 使用 FP32 scratch 做归并。
同一方向的 Stream-K BMM 依赖有序，共用该方向最大的一块 scratch。

反向的普通 Cube 权重梯度可以和对应输入梯度的 Stream-K 归并一起等待 partial 完成事件。
共享图仅在两阶段都属于同一候选前缀或尾部，并且权重梯度无需使用 scratch 时分叉，
其余情况顺序执行。逻辑阶段的候选配置同时应用于它的 partial 和归并。
每个路由专家的最后一个 GEMM 发布本专家事件，供奇数 AIV 的 Combine 队列独立推进。
整专家调度的前向和反向在默认窗口及窗口 `0/1` 下，尾部 Vector 任务都排在本核路由任务之后并等待共享前序。
每条 Cube 队列在本核路由任务后直接发布完成通知，首个尾部共享 BMM 同时等待这些通知和共享前序。
所有阶段都是候选时，共享计算链没有路由完成汇合点。窗口 `8` 的尾部共享阶段等待本 rank 的
路由计算汇合。默认反向等待逐专家 dX。启用 `prioritize_routed` 时，反向 Cube 汇合还需要 Cube 发布的
dW1、dW2 完成通知，逐专家 dX 完成通知由 AIV0 转发。Combine 继续使用逐专家 dX 事件。
启用[共享专家调度](../mega_moe.md#共享专家调度)后，候选范围按每方向入口的连续前缀确定，
路由完成汇合点按尾部阶段的执行约束确定。
任务描述符按拓扑序编号。同一时刻有多个节点满足图依赖时，优先取先登记的节点，
使路由描述符在共享描述符之前，调度和诊断共用这一编号。构图、workspace 预算和恢复
使用同一套事件容量规则。
事件由现有任务描述符表达。主队列包含路由主路径、汇合任务和尾部共享任务。Cube 和偶数 AIV
依次检查主窗口、候选窗口和共享候选队首。三个区间各自推进。编排根据任务事件识别能为候选 AIV0
任务供数的共享 Cube 任务，将它们排在 Cube 候选窗口的路由权重梯度之前。任务启动仍需满足事件依赖。
候选窗口最多覆盖 `256` 个槽，超出当前窗口的任务随本段队首完成进入扫描范围。
融合反向收尾直接写 FP32 权重梯度、启用路由优先且共享 `dX` 可提前调度时，共享 `dX` 的 BMM 或
Stream-K partial 进入 Cube 候选窗口，排在路由权重梯度前。Stream-K 的归并继续在 AIV0 等待 partial 完成。
布局 3 在 worker 描述表后记录主队列分界，布局 4 增加候选窗口长度。两类候选同时存在的计划使用
布局 5，再附加每个 worker 的候选 FIFO 起点。各段共用原有任务索引表。全部完成后，worker
退出队列处理，随后按现有协议发布完成。
共享数据和权重使用现有 native buffer-list 的后续槽位。没有新的对称 payload。
前向保存共享激活和原始权重根。反向在权重重新物化后用本地 `dY` 计算共享梯度，
将两个输入梯度以 BF16 相加，对路由与共享权重分别返回各自梯度。

### 辅助计算与诊断

| 功能 | 执行边界 |
| --- | --- |
| 冷专家梯度清零 | 独立辅助 kernel，按 counts 选择需要清零的专家；不同精度的 partial dW 准备方式不同 |
| 路由 metadata | 独立辅助 kernel 生成 row/element 描述符，并有标准张量操作 fallback |
| saved mapping 搬运 | 独立辅助 kernel 复用前向映射，展开 token 并重排概率 |
| BF16 概率数学 | 在对应激活 task 内执行 |
| BF16 SwiGLU 裁剪 | 适配锁定计算源码及相应 fusion、clamp 补丁 |

辅助 kernel 由 Host 调用，不属于融合 kernel 内的 task；其实现入口见
[MoE utilities](../../hyper_multicore/ops/common/mega_moe/utilities.asc)。依赖 revision、补丁与目标架构由
[构建指南](../build.md)及依赖锁维护。

BF16 与 MXFP8 均接入任务 profiler，MXFP8 当前拒绝 tensor dump 捕获；
BF16 dump 的支持范围由其端口与视图适配决定，具体采集方法和限制见[诊断指南](../diagnostics.md)。

MXFP8 训练集成层通过内部标签接口 `mx_profile_scope(layer=..., phase=...)` 标记层及
`forward`、`recompute`、`backward` 阶段。重计算仍执行正向算子，因此需要这些标签补充调用方向信息。
该接口由 [MXFP8 后端诊断实现](../../hyper_multicore/modules/mega_moe/backends/mxfp8/diagnostics.py)提供，
不属于公共采集入口；普通用户通过 Profiler context 采集，step、micro 和采样 rank 的选择由训练集成层负责。

## 任务生成与设备调度

BF16 后端先建立由算子和张量依赖组成的数学图。算子的 `SplitSpec` 描述从哪些输入取得分块信息、
如何切分输出以及如何计算任务数量。选择 compact 时，lowering 先将相应算子的任务数量改为持久 lane 的数量；
随后图按依赖顺序传播分块信息，让每个算子得到本次需要处理的分块与任务数。

前向和反向图各自把选定的激活节点登记为 `activation`。计划和队列按此名称定位节点，
节点本身保留具体算子名、任务类型和诊断名称。

分块信息确定后，任务填充器把每个算子展开为 task，写入参数位置、数据偏移及等待和发布的依赖事件。
组件生成路径补齐终止与通信协议信息，队列编排再安排各 worker 负责的任务及其候选顺序。
这些描述形成执行配置，设备 runtime 按队列和就绪条件消费；MXFP8 后端生成自己的计算任务与量化描述，
再接入共享的专家队列策略。下面说明各步骤中必须保持的关系。

### 从组件图到任务

公共的图、task 与执行配置关系见[任务与执行配置](../architecture.md#任务与执行配置)。
BF16 的图传播根据 `SplitSpec` 和上游张量的分块信息决定任务数量；
若消费者的切分条件依赖上游结果，需要引用图内真实生产的张量，而不是未获得切分信息的外部叶子输入。
例如权重梯度同时读取保存的输入与本轮梯度时，不能仅因两者形状相近就交换切分传播来源。

`TaskSplitValue` 在这条路径中承担专家拓扑与填充计数，任务数量随架构、形状、lowering 和批处理方式变化。

分发可以按专家建立下游依赖，权重梯度和返回传输还需纳入本次 megakernel 执行的完成条件。
专家批处理改变任务集合或粒度时，依赖事件的计数增量也必须调整；空专家、尾块和终止任务需要一并计入。

### 队列与通信进展

worker 的队列选择、依赖等待和完成发布见[运行时模型](../architecture.md#运行时模型)。
normal、profile 和支持 Task dump 的路径复用队列执行逻辑；采集开销仍可能改变运行中实际观察到的就绪顺序。

共享专家的 `prioritize_shared` 在构造时校验，EP 配置一致性检查使用前后向两个终点。
MXFP8 任务图按实际阶段顺序选择从入口到终点的候选范围，供 worker 队列编排使用。
MXFP8 逐专家反向在 Pull 或索引 MXFP8 Push 下启用输入重算且主窗口为 `8` 时，默认启用路由候选。`prioritize_routed=False` 可关闭，
EP 配置一致性检查使用按执行条件解析后的有效值。
整专家模式提升共享候选时，沿事件依赖追溯已获准提前执行的生产者。
例如最终 token 梯度恢复依赖共享 dX 时，共享 dW1 也进入就绪候选窗口，以解除 dX 的前置 FIFO 等待。
共享 dA 的前置 dW2 使用同一规则。
Token Wave 的 Dense 共享反向允许已获准提前的 dA、dX 与同组的权重梯度依赖同一次量化。
共享全量优先时，dA 和 dX 可以填补路由行 Wave 的等待窗口，Dense dW2 和 dW1 留在本核路由工作之后。
显式配置 `shared_compute_split` 时，共享 Dense 的行任务使用 Tile 依赖，继续复用同一套量化和 BMM provider。
单轴 X 列量化及共享权重梯度保留整段。共享 dW1 汇合各 Tile 的 SwiGLU 梯度量化，
融合 dX 恢复汇合各共享 dX Tile 和路由 Combine。共享候选在有限窗口内查找已就绪任务。

A2、A3 的 BF16 路径支持三项任务粒度优化，前两项在队列编排前生效：

- Compact 将通信与激活的固定分片任务改为持久 lane，lane 数受 worker 数和分片容量约束，
  在设备端按实际有效行遍历分片。非 Nominal 路径需要预计描述符至少压缩四倍。
- Nominal 进一步以名义均分行数对应的分片数限制 lane，并跳过压缩倍率判定；
  该估计仅影响执行并行度，不改变实际路由或有效工作范围。
- 专家批处理在队列编排时合并同一 GMM 阶段的逐专家 Cube 任务，保留每个 Cube lane 的批处理任务，
  重映射消费者依赖并调整完成事件的生产者计数。该模式不使用逐专家流水重排，
  但与 Compact 的 Vector 就绪扫描兼容。

实现见[任务压缩与批处理](../../hyper_multicore/modules/mega_moe/schedule_policy.py)。
副本 Pull 的实际行数处理与融合任务约束见 [HotReplica 设计](hot_replica_design.md#megamoe-执行适配)。

A5 的 BF16 与 MXFP8 将各自数学阶段映射到共享专家调度策略，通信采用固定 owner 和 FIFO 队列，
数学队列可以进行独立就绪选择。

MXFP8 Token Wave 复用专家任务描述符作为数学模板，设备根据每次调用的专家实际行数生成 Tile。
Pull 的缓存计划按 AIV1 和专家保存 Dispatch 路由，通信核按原 RATR 顺序执行有效 GET 并沿用原 task ID。
索引 Push 保留发送任务与 QP 的归属，MetaData 生成目标专家的行起点和 Tile 起点供发送端计算信用位置。
数据写完后，Pull 在本地发布 Tile 行数，Push 给目标 rank 对应的 Tile 发布行数。Combine PUT 等待覆盖的 Tile 写回，
空 Combine 也发布完成信号。
AIC0 按就绪情况发布 Wave，执行最后一批之前发布终止包。AIV0 和 AIV1 通过各自的 FIX ring 观察 GMM 写回，
最后一个块完成后才发布 Tile 的后继就绪。AIV0 通过位图获取收到数据或写回后的就绪 Tile，优先执行激活量化。
源端已量化的前向 Tile 直接解锁 Up。使用 Pull 时，各 AIV 排空配对的 ring 后发布读完成信用。
反向 AIC 在 `dW1`、`dW2` 结束后才关闭 ring，权重梯度仍进入整次 kernel 的完成条件。

开启 `recompute_options.permute` 时，Token Wave 复用整专家的 Dispatch 和列量化任务。索引路径在主反向图内恢复输入。
普通 Pull 按路由优先策略选择主反向内恢复或单独提交。恢复产出的列量化数据由 `dW1` 消费。
开启 `recompute_options.activation` 时，AIV0 优先执行已就绪的行量化任务，再从已有的 FC1 输出恢复整专家的激活列量化。
`dW2` 同时等待本专家的激活恢复和全部 dY 量化信用。

使用共享专家尾部调度时，偶数 AIV 完成本核路由量化后接续共享入口量化，再排空 FIX ring、发布路由读完成信用，
随后执行剩余共享任务。每个 AIC 完成本核路由工作后接续共享队列，首个共享 BMM 等待共享入口量化的数据就绪事件。
奇数 AIV 独立推进路由 Combine。

连续 Wave 的 M 块均完整时，每个 AIC 保留同一个本地 pipe 和 Blaze batch。同一阶段续用当前 tiling，
切换行 GMM 阶段时先排空本核流水，再在同一个 batch 上重绑 tiling。遇到含短尾的 Wave、整专家权重梯度
或路由 Wave 结束时，AIC 释放驻留资源。含短尾的整个 Wave 仍走通用 GMM。
行 Wave 按实际 M、N 块分配到物理 AIC，每个逻辑块发出一次 FIX 完成信用。Task trace 在事件参数中保留
逻辑 N 列块 `n_block`，复用模板的详细任务名在 `_tile_` 前附加 `_n_` 标签。
`explain_schedule()` 的 Token Wave 输出列出静态 AIV1 队列、启用时的共享尾部队列、数学模板范围和计算分片配置。每次调用的
有效 GET 由当前路由长度决定，可通过 Trace 查看。

BF16 离线生成路径还使用 RATR（Rank-Aware Tile Reordering），按目标 rank 交错排列 dispatch/combine
传输任务，并按本地 rank 错开目标顺序。它调整队列索引，不改变数学计算，用于缓解多源并发写入同一 peer 造成的拥塞；当前实现见
[revise_task_queue](../../hyper_multicore/scheduler/scheduler.py)。

MoE 跨 rank 的 source-ready/read-complete 协议由
[组件调用协议](../../hyper_multicore/ops/common/mega_moe/invocation_protocol.h)持有；
设备 runtime 通过协议 hook 处理本地 task、依赖事件及队列执行结束后的通信协议。
通信方向由 `dispatch_mode` 选择，引擎选择独立于分发方向。
有效调优入口见[调度选项](../mega_moe.md#调度选项)，
队列导出和比较见[独立回放与队列诊断](../build.md#独立回放与队列诊断)。

计算与通信重叠依靠不同核上的任务在依赖满足后并行执行。单边通信通过对称存储地址直接发起远端读写，
并通过通知与完成协议保证数据可见性和存储复用。

### 离线工具

以下工具用于离线生成 BF16 MoE 的二进制调度与 tiling 数据（在线执行由组件自动准备 plan）。

在已准备依赖的仓库根目录执行，核数和形状须按目标配置选择；下面保留一组显式示例参数：

```bash
python -m hyper_multicore.modules.mega_moe.backends.bf16.forward.gen_runtime_data \
    --tp 4 --ep 4 --seq_size 8192 --all_expert_num 32 --top_k 8 \
    --hidden_size 7168 --intermediate_size 2048 --num_cube_cores 24 \
    --output_dir /tmp/mega-moe-forward

python -m hyper_multicore.modules.mega_moe.backends.bf16.backward.gen_runtime_data \
    --tp 4 --ep 4 --seq_size 8192 --all_expert_num 32 --top_k 8 \
    --hidden_size 7168 --intermediate_size 2048 --num_cube_cores 24 \
    --output_dir /tmp/mega-moe-backward
```

这里的 `tp` 属于离线工具的拓扑参数，不是 `MegaMoeExperts` 的公共构造选项。
每个 rank 有独立的 `runtime_config_input_rank_<i>.bin`；前向输出 up_proj、SwiGLU、down_proj tiling，
反向输出 act_grad、gate_grad、w1_grad、w2_grad、SwiGLUGrad tiling，同时写出依赖计数和 GMM workspace 文件。

需要在 Python 内复用时，从
[前向生成器](../../hyper_multicore/modules/mega_moe/backends/bf16/forward/gen_runtime_data.py)或
[反向生成器](../../hyper_multicore/modules/mega_moe/backends/bf16/backward/gen_runtime_data.py)
核对图传播、`build_config_for_rank` 和序列化顺序；这些函数按具体 MoE 节点补齐终止、队列和通信握手配置。

## 参数绑定与执行接口

### 概率数据与任务绑定

BF16 的 FC2 前加权路径在逻辑图中声明概率读写，再进行 lowering、任务填充和队列编排。
`ProbabilityTaskBinding` 关联辅助 operand、激活/传输选项与数据完成条件；
`ProbabilityFillConfig` 在既有任务基础上增加概率 operand，诊断也从同一声明取得语义。
定义见[概率图绑定](../../hyper_multicore/modules/mega_moe/probability.py)。

`source_p`、`received_p`、`received_dp`、`returned_dp` 四个逻辑区域共用 FP32 对称存储，
其布局由 [ProbabilityLayout](../../hyper_multicore/modules/mega_moe/probability_abi.py)描述。
Push 在发布 token 通信通知之前完成概率 PUT，Pull 在更新本地 dispatch 依赖计数之前完成 token 与概率 GET。
消费者等待条件涵盖 token 与概率数据可消费，不能只以其中一种传输的完成作为依据。

### 任务选项与参数校验

数学、遍历、传输内容和通信引擎分别表达；依赖轮询间隔由执行配置的独立字段承载。
数值选项不能借通信引擎或轮询字段传递。

| 定义入口 | 表达的选择 |
| --- | --- |
| [GMM task](../../hyper_multicore/tasks/gmm.py) | GMM 工作覆盖方式 |
| [激活 task](../../hyper_multicore/tasks/activation.py) | 激活类型、裁剪位置及 tile 遍历方式 |
| [传输 task](../../hyper_multicore/tasks/alltoall.py) | 传输分块及引擎选择 |
| [MoE task options](../../hyper_multicore/modules/mega_moe/task_options.py) | 概率应用位置、token 与概率或概率梯度的传输组合 |
| [Device MoE options](../../hyper_multicore/ops/common/mega_moe/task_options.h) | 设备对组件选项的解释 |

物理 bit、端口及 descriptor 数量由对应定义维护。Host 与 Device 分别在其边界校验编码和存储，
未知或冲突选项、缺失 operand、错误单位与方向不能被默认值掩盖。
概率存储与传输要求属于这条 BF16 数值路径，MXFP8 当前使用 FC2 后加权。

### 精度后端的 native 算子接入

任务、队列、依赖事件和序列化的公共关系见[任务与执行配置](../architecture.md#任务与执行配置)，
调用绑定及完成边界见[运行时模型](../architecture.md#运行时模型)。

BF16 使用组件的张量参数布局，MXFP8 还使用量化/GMM 描述符和展开后的 buffer-list。
两种路径分别将当前权重、激活、通信存储和数学参数绑定到自身 CANN 算子入口；共享执行配置格式并不统一这些参数位置。
完整调用签名见[PyTorch 接口](../../hyper_multicore/torch/ops.py)与
[MXFP8 launch](../../hyper_multicore/modules/mega_moe/backends/mxfp8/launch.py)。

## 状态与资源生命周期

执行描述可以复用，但通信存储仍会被每次调用读写。资源管理需要同时保证描述适用、
本地执行结束和远端访问结束，并保留待反向图仍需使用的状态。以下机制共同维护这些条件。

### 计划与存储使用期

构造时不分配通信 workspace，首次绑定从128行的最小 source token 容量开始，按实际需求增长并保留高水位。
调度计划按几何桶缓存，待反向图保留原计划；桶大小不改变真实 token 激活形状。
进入尚未缓存的新桶时需要准备相应计划。

source 容量、调度行数与实际 owner 接收量分别维护：source/返回区按预留容量，
默认按实际接收量分配计算中间张量及待反向激活，空 owner 保留一行 ABI 占位。
开启[设备路由](../mega_moe.md#设备路由)时，接收空间按对齐后的平均接收量分配。
多 rank 的设备路由在源缓冲容量足够时，在调用流上打包计数并提交异步 AllGather，再准备输入源区。
普通 Dispatch 写入重排后的输入，BF16 索引 Dispatch 写入原始 token。调用流等待 HCCL 通信完成后生成和校验路由元数据。
首次分配或需要扩容时，准备流先生成元数据并完成校验，调用流再准备工作区和发布输入。
索引 Dispatch 在准备流上临时保存排序结果，工作区重新绑定后将供 Dispatch 使用的索引记录和目录复制到对称存储。

MXFP8 前向索引 Dispatch 由 AIV1 在 kernel 内先按本地 token 做行量化，将数据和 scale 写入对称源区。
本地量化完成后沿用 Pull 的跨 rank 就绪握手。每个 AIV1 预取其负责的全部远端索引，
完成一片的数据、scale 和概率后发布同一个 Dispatch 信用，供 GMM1 消费。
反向从保存的原始 BF16 输入重算列量化数据，前向只分配 GMM1 所需的行量化接收区。

共享资源管理协调通信容量、分配、绑定、扩容和清理。一次调用准备路由后，由所选精度后端取得匹配 plan，
借用所需通信存储并组织数学计算。Pull 的源发布与消费处于同一租约内，自动扩容发生在占用租约之前。
各后端独立管理 plan 缓存；反向保留原调用需要的 plan 和状态，不使用模块后来一次调用的“最新结果”。

BF16 缓存按 token 桶和 partial dW 精度组织；MXFP8 按覆盖范围与接收容量组织，Pull 按容量上界复用 plan。

通信存储中的依赖事件计数与跨调用握手状态具有不同生命周期。每次 kernel 执行前清理依赖计数不能破坏仍用于
跨 rank 协调的 generation；源存储复用还要等待远端读取完成。
租约由 workspace 协调：`claim()` 取得逻辑占用，`release()` 在执行流（stream）上记录 stream event 后归还占用。
同一 stream 的后续使用依靠顺序关系，其他 stream 使用前等待该 stream event；归还租约不表示设备已经完成，也不释放存储。
关闭时资源管理检查活跃调用与仍需存储的反向图，并完成设备同步、跨 rank 协调和物理回收。
这些机制由[组件 workspace](../../hyper_multicore/modules/mega_moe/workspace.py)维护，SHMEM 不解释专家容量公式。
兼容的串行层须在首次执行前显式调用 `MegaMoeExperts.share_execution_resources(...)` 才会归入同一执行资源组；
否则各层独立持有 workspace。资源共享、显式关闭和自动清理的用户约定见[资源共享与关闭](../mega_moe.md#资源共享与关闭)，
物理重建见 [SHMEM restart](../shmem.md#runtime-restart)。

### 专家放置适配

MegaMoE 接收专家放置策略给出的逻辑配额，校验逻辑专家身份与 EP 全组一致性，再生成物理专家路由。
执行器将原属及副本槽组织到同一执行计划，并管理投影权重就绪、梯度归并、通信完成和资源生命周期。
普通路径与副本路径共用通信 workspace。

放置策略、成本模型、回退条件、训练协议及重算见 [HotReplica 设计](hot_replica_design.md)。

### 自动回收与清理接入

自动清理适配在首次绑定时安装：拦截 Torch `ProcessGroup.shutdown`（旧版本使用
`distributed_c10d._shutdown_backend`），在 WORLD 或 SHMEM Root 被关闭前先回收资源。
另注册先于 torch_npu 退出钩子的 `atexit` 清理，不从 signal handler 中执行 collective。

模块 GC 仅登记使用权释放，不执行 collective；下一个资源组
首次 forward 时，所有 SHMEM Root rank 一起核对资源表，只复用各 rank 都无成员且无待反向图的兼容
workspace，其余可回收的孤儿 workspace 当场释放。此协调不在已绑定模型的每步 forward 中执行。

### 通信 runtime 的持有与重建

SHMEM Python 层通过进程级引用计数管理通信 runtime 的生命周期。MegaMoE 通过进程内的 Heap Manager
持有一份 `shmem.acquire()` 引用，各执行资源组只提交 workspace 预留，不分别增减 runtime 引用。
单个资源组关闭时释放自己的 workspace，资源池完成全部集体清理后再调用一次 `shmem.release()`。

因此，替换不同配置的孤儿 workspace 不会触发通信 runtime 反复关闭和初始化。
更大模型首次绑定时，Heap Manager 先核对布局能否满足显式堆上限，再在需要时使用独占引用重启 runtime。
未设置堆上限时，目标堆大小按实际布局增长。
其他组件直接使用 SHMEM 时持有各自的引用；存在其他使用者时，MegaMoE 不能独占并重启 runtime。

## 扩展与验证

新增精度后端时，后端负责自己的权重表示、计算参数与反向状态，继续通过公共前端取得路由及通信资源。
改变任务粒度时，要同时核对有效行覆盖、空专家、尾块、生产者计数和终止条件；仅调整队列顺序则保持任务集合及数据依赖。
资源生命周期修改还需覆盖连续调用、共享层、跨 stream、待反向图与关闭失败后的状态。

构建和制品准备见[构建指南](../build.md)，用例选择与设备执行见[测试指南](../../tests/README.md)。

### 问题定位

| 现象 | 优先核对 |
| --- | --- |
| 消费者持续等待 | 生产者是否存在、依赖计数是否达到阈值、队列能否推进，通信数据是否完成 |
| 任务覆盖或输出异常 | 图中切分传播来源、lowering 后工作量、尾块与空专家处理、实际核放置 |
| scratch 或依赖计数越界 | 本次容量、物理分配字节数、每核存储及 Host/Device 对布局的解释 |
| native 算子加载或组装失败 | [构建与安装](../build.md)中的制品身份、依赖与日志 |
| 离线脚本导入失败 | 使用当前后端的完整模块路径，从正确的包环境通过 `python -m` 运行 |

### Pull 输入恢复与反向接收缓冲复用

BF16 Dispatch 下，MXFP8 Pull 的输入重算接收端复用本次反向的 BF16 dY 缓冲。
同一专家的全部 dY 双轴量化任务完成后，才允许恢复输入 GET 覆盖该专家的接收区；后续 dA 和 dW2 读取独立的量化存储。
MXFP8 Dispatch 直接写入独立的 dY 行量化存储，dA 和 `RequantizeDyCol` 都由 Dispatch 解锁。后者在 UB 内反量化并列量化。
每个通信 owner 按 dY GET、输入恢复 GET、Combine 的顺序执行。恢复 GET 为 dW1 提供输入。
路由优先关闭时，权重梯度等待全 rank 的路由 dX 与输入恢复量化。
路由优先生效时，Cube 先选窗口中就绪的 dA 或 dX，再从独立的候选区选择就绪的 dW1 或 dW2。
dW1 等本专家的输入列量化和 SwiGLU 梯度列量化，dW2 等本专家的激活列量化和 dY 列量化。
开启 `prioritize_routed` 时，每个专家的 Combine 同时等待 dX 和读取对应源区域的全部恢复 GET 完成，输入恢复量化继续使用接收端的本地副本。
此时输入恢复量化使用 AIV0 候选区，让就绪的路由 dY 量化与 SwiGLU 梯度量化先推进。
输入恢复量化使用独立于共享候选的 FIFO 顺序。恢复量化与共享候选同时就绪时，优先运行恢复量化。
整专家的 `input_replay_quant="first_expert"` 将首个本地专家的两份输入列量化从数学 Vector 候选区移入主队列，
位置紧随该专家在本 worker 的最后一个 SwiGLU 梯度量化任务。主队列扫描覆盖全部主任务，防止尚未就绪的输入恢复挡住梯度生产者。
该策略也允许已就绪的共享 SwiGLU 梯度量化优先于 AIV0 候选区里的其余输入恢复量化，以提前释放共享 dX。

整专家反向可显式设置 `gradient_borrow_experts=4`，将最后四个本地专家各 64 个既有梯度分区中的
上半部分从数学 Vector 组移到通信 Vector 组。两组 owner 从实际编译队列识别，传输仍由原 owner 执行。
借核任务进入通信 worker 的主队列，原有任务进入同一 FIFO 候选区；没有已就绪的借核任务时继续推进该 FIFO。
这只改变本地数学任务的放置和选择优先级，不改任务描述符、分区、事件阈值或完成信用，也不在任务中途抢占。
配置默认关闭，限定 arch35、32 Cube 核、EP32/EP64、至少四个本地专家及开启路由优先的输入重算；Token Wave 不支持。
该配置参与资源生命周期身份和 EP 配置一致性检查，在不可变 spec 建立后编译进反向计划。

BF16 反向 Push 将其余专家的输入列量化放入配对 AIV1 的候选区。dY Dispatch 和 X replay Dispatch 使用已满足的入口事件，
因此在 FIFO 中先于量化候选执行。Combine 就绪时继续优先执行，等待 dX 时允许消费已收到的 X。若通信 worker 的 Dispatch 有额外依赖，
该 worker 对应的量化任务留在 AIV0。输入列量化仍沿用恢复 Dispatch 的信用，任务描述符、事件计数和传输 owner 保持原有配置。

索引 Dispatch 在前向按接收行保存源 token 行号和 FP32 路由概率，每次调用独立持有。反向将 `dY` 的 BF16 数据或行量化结果写入 Pull
源缓冲区的首段，启用输入重算时将 `X` 写入下一段。低精 scale 在源端按路由槽位压紧后，由远端按片读取。
两个 GET 共用本地行号表，`dY` GET 同时把本地保存的路由概率写入 `received_p`，数据、scale 和概率到齐后才发布原有完成事件。
源区在远端读完前保持有效，Combine
继续写入其独立的结果区。

Token Wave 的索引传输在数据、scale 和概率到齐后发布接收行信用。BF16 Pull 的输入重算等待共用接收区的 QuantDy 读完。

前向走外部 Permute 时，反向也按原映射重排输入，并借用最终 Combine 的 routed 缓冲作为恢复 GET 的源。
输入重算复用保存的路由，沿用主反向 Dispatch 提供的概率。普通 Push 使用独立恢复调用。索引 MXFP8 Push 在主反向内先发送 dY，
再用独立的接收区恢复 X。Token Wave 的 Push 由发送端在一批数据、scale 和概率写完后给接收端对应 Tile 补行数，
前向 Up 直接消费已就绪的行量化结果，BF16 Dispatch 反向 QuantDy 消费完整 Tile。
激活重算使用保存的 FC1 输出。BF16 Dispatch 开启 `prioritize_routed` 时，dA 由 QuantDy 解锁。低精通信的 dA 可直接消费到达的行量化 dY。FC2 前加权的 SwiGLU 梯度还要等恢复未加权激活，以计算概率梯度。
FC2 前后概率加权继续由 `apply_probs_before_fc2` 决定。关闭前移时，概率到连续 FP32 的转换留在核心调用之后。
