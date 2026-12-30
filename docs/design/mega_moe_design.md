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

绑定实际 SHMEM runtime 后，[传输策略](../../hyper_multicore/modules/mega_moe/transport.py) 确定引擎、
索引传输和双队列选项。绑定前的 workspace 容量估算只用于预留。精确与有界路由共用真实计数和容量验证，
索引描述在本轮路由及资源准备完成后发布。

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
EP 配置一致性检查比较激活参数，反向保留对应前向的 plan。

BF16 的 plan 将实际 H/I 传给 GMM 与 SwiGLU tiling 准备逻辑。
当前[前向 tiling](../../hyper_multicore/modules/mega_moe/backends/bf16/forward/tiling_tables.py)和
[反向 tiling](../../hyper_multicore/modules/mega_moe/backends/bf16/backward/tiling_tables.py)
按任务分块选择模板并填入尺寸；在 `NPU_ARCH=3510` 上，计算适配器还会解释实际 GMM 问题与 SwiGLUGrad 参数，具体支持的尺寸范围因架构而异。

两种精度共用公开调用入口、外部参数持有方式、路由准备、资源生命周期及传输机制，
数学图、物理参数与保存方式仍各自实现。

| 内部状态 | BF16 | MXFP8 |
| --- | --- | --- |
| 梯度存储 | 按 counts 处理冷专家 dW；已消费的 dispatch 暂存可以用于 dX | 梯度可直接写入本轮的 FP32 目标，空专家的梯度遵循清零语义 |
| 反向保存 | 保存对应调用的激活、映射和 plan | 保存反向所需结果及原始权重 root，反向重新解析物理存储 |

BF16 前向的任务图由组件生成。FC2 前概率加权的反向需要恢复未加权激活，数值关系见
[FC2 前加权的反向计算](../mega_moe.md#fc2-前加权的反向计算)。
这些计算在激活及其反向 task 内使用局部存储和局部同步信号，不为每个 task 单独发射概率算子。
实现见[概率数学 helper](../../hyper_multicore/ops/common/mega_moe/routing_probabilities.h)。

### MXFP8 计算与保存

MXFP8 在专家计算前准备输入量化数据。显式选择低精度分发时，通信同时携带数据和 scale。GMM 通过相应描述符消费这些数据。
模型提供当前权重 root 的前向列布局和反向行布局；反向重新解析当前物理存储，不能依赖之前的临时权重 view。
后端单独管理量化张量、计算中间结果、partial dW 与反向需要的状态。
`NPU_ARCH=3510` 的动态双轴量化和 SwiGLU GroupQuant 前反向使用锁定的 CANN 9.2 源码。
SwiGLU 任务从描述符读取 SiLU 前裁剪阈值，并按专家起点写入行向、列向数据及 scale。

这一后端仍使用公共的路由、传输与结果恢复机制；量化步骤、task 划分和 native 算子 buffer-list 由
[MXFP8 graph](../../hyper_multicore/modules/mega_moe/backends/mxfp8/graph.py)、
[execution](../../hyper_multicore/modules/mega_moe/backends/mxfp8/execution.py)及
[权重绑定](../../hyper_multicore/modules/mega_moe/backends/mxfp8/weights.py)独立维护。
路由专家和共享专家在路由校验前解析本次前向所需的物理权重视图。自动微分将原始权重根作为显式输入，
仅保留根绑定，反向和共享 FC1 重算从当前根重新解析对应的物理轴，允许 FSDP 在两阶段之间重建存储。

普通 MXFP8 索引 Push 和 HotReplica 索引 Push 共用执行器。副本路径按调用绑定落位表，
在预取和梯度回传期间借用工作区，不在共享缓存中保留本次的参数存储。
反向可在同一份任务图中附带[精简队列](../../hyper_multicore/modules/mega_moe/backends/mxfp8/indexed_queues.py)。
设备按全组落位表判断是否全部未借槽，或仅用到每卡最后一个借槽。存在对应队列时，所有核一同切换任务列表和事件触发次数。
其他情况使用完整队列。各视图保留相同的物理槽位跨度和张量地址。

MXFP8 前向索引 Dispatch 按本地 token 做行量化。复用时数学和通信 AIV 共同分行，Push 的 Ready 发起核除外。
每个共享 Tile 在行数据和原始 scale 写完后独立发布本地事件，BMM1 同时等待调度规定的路由完成事件。
通信就绪另计，Pull 还需完成 scale 打包。

低精输入重算保留 BF16 X 和路由，不跨层保留行表示。共享全量重算可提供本次调用的行数据和 scale。
Push 独立量化时，只有 X 的发送等待 AIV0，dY 可先行。Pull 将 X 放入按计划行数偏移的对称源区，
dY 和 X 使用互不重叠的压紧区，通过一次入口握手发布。接收端用 `RequantizeXCol` 解码并列量化。
X 和 dY 都以 BF16 传输时，Pull 输入重算可在 dY 读取完成后复用接收区。

### 辅助计算与诊断

| 功能 | 执行边界 |
| --- | --- |
| 冷专家梯度清零 | BF16 可用辅助 kernel 按计数清零。MXFP8 的权重梯度 GMM 在 TN 分支直接为无输入行的专家写零。 |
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

在 Token Wave 路径，MegaMoE 管理专家分片、行进度及其信用，通用就绪队列继续以任务范围和事件推进。
Wave 记录及解释跟随组件状态，公共诊断负责采集窗口、时间戳、容量和调用关联。
需要与外层 Trace 对齐时按 rank 和可唯一识别的设备流处理，见[诊断指南](../diagnostics.md)。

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

Atlas A2/A3系列产品的 BF16 路径支持三项任务粒度优化，前两项在队列编排前生效：

- Compact 将通信与激活的固定分片任务改为持久 lane，lane 数受 worker 数和分片容量约束，
  在设备端按实际有效行遍历分片。非 Nominal 路径需要预计描述符至少压缩四倍。
- Nominal 进一步以名义均分行数对应的分片数限制 lane，并跳过压缩倍率判定；
  该估计仅影响执行并行度，不改变实际路由或有效工作范围。
- 专家批处理在队列编排时合并同一 GMM 阶段的逐专家 Cube 任务，保留每个 Cube lane 的批处理任务，
  重映射消费者依赖并调整完成事件的生产者计数。该模式不使用逐专家流水重排，
  但与 Compact 的 Vector 就绪扫描兼容。

实现见[任务压缩与批处理](../../hyper_multicore/modules/mega_moe/schedule_policy.py)。
副本 Pull 的实际行数处理与融合任务约束见 [HotReplica 设计](hot_replica_design.md#megamoe-执行适配)。

`NPU_ARCH=3510` 的 BF16 与 MXFP8 共用队列编排策略，各自生成数学任务。UDMA 传输为每个远端 peer 固定一个
通信 worker，并按 FIFO 提交。MTE Pull 可以让多个 worker 并行读取同一远端的不同分片。
数学队列独立进行就绪选择。整专家路径在正反向各自的任务图上生成 Cube 和 Vector 队列，两个方向继承同一个调度预设。
方向覆盖只替换对应资源的顺序或放置，设备仍根据同一份事件表检查跨资源依赖。

[执行预设](../mega_moe.md#执行预设)只在构造执行器时解析。显式选项优先于预设，未配置的项使用基础值。
资源共享和 EP 一致性检查比较解析后的配置。前反向均无需读取 YAML。

整专家 MXFP8 反向启用 `comm_aiv_work_sharing="swiglu_grad_quant"` 时，
后端选择后半组本地专家的 SwiGLU 梯度量化分片进行借核，保留原通信归属和顺序。
后半组的大小通常按本地专家总数除以二向下取整。[索引 Push 整专家排程](#索引-push-整专家排程)对 FP32 SwiGLU 单独调整范围。
配对依据最终任务图和物理核拓扑。每个专家有两倍于 Cube 核数的梯度分片，计算 AIV0 将后半组专家的
上半区分片交给同核 AIV1。AIV1 保留入口就绪的 dY 和 X Dispatch 前缀，主窗口设为 1。
候选队列按任务索引排列借入梯度，随后保留已分配给 AIV1 的延迟 X 列量化。窗口覆盖全部候选。
Combine 等其余任务保持 FIFO 顺序。若任一配对不满足上述条件或窗口超过 256，整份计划保留原队列。
分片放置在计划编译时确定，调度配置参与资源兼容与 EP 一致性校验。

`scheduler.priority` 在构造时解析为共享专家各方向的可提前执行阶段，以及适用时的路由专家输入重放优先策略。
两项可独立配置，普通整专家与 Token Wave 按各自的就绪规则组织候选任务。

整专家 MXFP8 反向启用路由优先时，`early_replay_quant_experts` 指定提前调度的本地路由专家数。
对选中的专家，每个计算 AIV 在本队列该专家的最后一个 SwiGLU 梯度量化分片后插入 X 列量化，
其余专家的列量化保留在候选队列。主队列按任务数扩展就绪查看范围，最大为 256。
X 列量化仍需等待输入就绪，dW1 仍需等待列量化完成。

同一路径开启反向尾处理融合且直接写入 FP32 权重梯度时，dX 恢复任务按 token 行分给 AIV0 和 AIV1。
每行由一个 worker 按 `token_reduction` 配置的顺序归并 Top-K。`"default"` 对应 `BackwardRestoreDx`，
按专家顺序归并时为 `BackwardRestoreDxExpertOrder`。两者均等待 Combine 和已融合的共享专家 dX 完成。
其他反向尾处理配置继续由 AIV0 恢复 dX。

BF16 离线生成路径还使用 RATR（Rank-Aware Tile Reordering），按目标 rank 交错排列 dispatch/combine
传输任务，并按本地 rank 错开目标顺序。它调整队列索引，不改变数学计算，用于缓解多源并发写入同一 peer 造成的拥塞；当前实现见
[revise_task_queue](../../hyper_multicore/scheduler/scheduler.py)。

MoE 跨 rank 的 source-ready/read-complete 协议由
[组件调用协议](../../hyper_multicore/ops/common/mega_moe/invocation_protocol.h)持有；
设备 runtime 通过协议 hook 处理本地 task、依赖事件及队列执行结束后的通信协议。
通信方向由 `dispatch_mode` 选择，引擎选择独立于分发方向。
有效调优入口见[调度选项](../mega_moe.md#调度选项)，
队列检查见下节，离线生成二进制见[离线工具](#离线工具)。

计算与通信重叠依靠不同核上的任务在依赖满足后并行执行。单边通信通过对称存储地址直接发起远端读写，
并通过通知与完成协议保证数据可见性和存储复用。

### 索引 Push 整专家排程

在 Ascend 950PR&950DT系列产品上，Indexed Push 从逻辑专家数和 EP 大小算出每卡的本地专家数，
再加上每卡预留的副本槽位得到物理跨度。精简队列只删除未使用的工作，保留物理跨度和任务编号。
队列投影同步扣除被删除的 Combine 及 Cube 汇合任务的触发数。无副本、只用最后一个副本槽位和完整队列共用描述符。

**通信与排序**。前向 Dispatch 先检查队首是否包含同一对端的所有槽位及各自的完整分片。
Combine 独立检查发送段。本卡拷贝只能接到同槽位、同依赖和同触发事件的完整远端段后面。
配对发送、跨对端交错或分片不完整时保留原队列。设备用 16 位掩码记录可排序槽位，
超出位宽时仍按普通队列执行。副本权重按栈上位图的容量分批传输，每个对端在自己的 QP 上
完成数据和 scale 后才发布就绪信号。

**反向均衡排程**。当每个 Cube 的通信 AIV 可以独占一个对端时，`aiv_bound` 可对偶数 EP
采用半环配对。要求 Cube 数等于 EP，至少有两组各四个计算 AIV，启用融合路由、8 个 UDMA QP、
双 QP 和对端配对。前向 X、反向 dY 和重放 X 都使用 MXFP8。还需输入和激活重算、融合反向尾处理、
全部 AIV 参与按专家顺序归并、FP32 局部权重梯度、窗口大于 1、路由优先和反向梯度借核。
显式指定提前列量化数量或分阶段顺序时保留用户配置。槽位轮转、前向分波和本地打包分别检查自身条件。

均衡排程提前处理全部本地专家的 X 列量化。未对本地专家分波时，每个通信 AIV 在 Dispatch 后
最多分担一个槽位的工作量，从末尾本地专家的 SwiGLU 上半分片开始。BF16 SwiGLU 在反向分担后半组专家，
FP32 SwiGLU 根据重放队列中提前执行的激活数量确定借核范围。偶数槽位的 dY、奇数槽位的重放 X
由相距半个 EP 的通信 AIV 发送。原发送者使用 QP 0、1，副本返回使用 QP 2 至 5，配对发送者使用 QP 6、7。
各自完成发送后再发布原任务的就绪信号。

保留共享专家激活且提前量化所有本地专家的 X 时，FP32 SwiGLU 至少保留前半组本地梯度在计算 AIV 上，
让通信 AIV 先发送 dY 和 X。每个槽位内反向排列 dX 的 Cube 分区，偶数槽位的 dW2 分区交换前后两半，
避免尾块集中在相同的 Cube。任务描述符和事件计数保持不变。
反向 FP32 SwiGLU 使用均衡 Indexed Push 的 Split Push 排程时，队列投影完成后将 Cube 的依赖轮询间隔设为 30 µs。
无借入、仅末槽借入和完整队列均采用该值，覆盖这三种视图中 Cube 的通用轮询配置。AIV 保持原间隔。

**RestoreDx**。权重梯度返回的每个读者组有四条逻辑通道，第一组使用偶数 AIV，后续组从奇数 AIV 3 开始。
Host 按可同时工作的最大组数预留读者，其余 AIV 各处理一段完整 token。若同一 AIV 分到多份描述符，
`extra_value_1` 保存该组的分片数，`task_split_num` 保存组数与分片数的乘积，
`task_index` 编码组号和组内序号。设备按实际行数先分组再分片，最后才展开 Top-K，短批和空分片沿用相同事件。
单片组仍使用 1。该契约要求配套的 Python、原生扩展和设备算子，入口会拒绝旧版扩展。

### MXFP8 前向分波与副本填充

Dispatch 先处理空槽信号，再按行数从小到大启动本地专家，累计到一个非空槽的平均工作量。
最大的本地槽留给后续大块发送，其余本地槽和副本槽各按行数降序发送。Combine 优先返回已经就绪的大槽。
同一槽的发送分片保持原顺序。超过就绪掩码容量或无法验证完整分片时，沿用原有队列。

前向可将专家的行划分为多波，让已就绪行进入 SwiGLU 和下投影。Combine 按波等待对应的下投影事件。
通信 AIV 只能借用未分波槽位的 SwiGLU 分片。仅副本分波时仍可分担本地专家，全部槽位分波时，
后续波的 SwiGLU 均交由计算 AIV 执行，防止通信 AIV 在 Combine 内等待自己尚未执行的任务。
启用激活重算时，前向只生成行量化结果，反向重放时再生成列量化结果。FP32 SwiGLU 保留加权前的
FP32 激活用于路由概率梯度计算，权重梯度沿用原来的累加精度和归并顺序。

[默认预设 `aiv_bound`](../../hyper_multicore/modules/mega_moe/presets/aiv_bound.yaml) 适用于整专家 MXFP8 索引 Dispatch。
其中的 `indexed_push` 与其他预设项使用同一选择逻辑，无需指定 EP 规模、专家数、隐藏维度、token 上界或 SwiGLU 精度。

- 融合共享专家时默认保留共享激活供反向使用。显式设置 `shared="activation"` 可仅保留 FC1 输出，在反向重算激活。未融合共享专家时不启用共享重算。
- 支持分波的索引 Push 对本地和副本槽位使用两波，工作区按相同波数预留事件。规划器默认使用填充级别 3。
- `preset=None` 或未选择该预设时，基础配置关闭分波、使用填充级别 2 并保留共享激活。

诊断时可在构造执行器前对所有 rank 设置相同的环境变量覆盖预设。修改后需重新构建资源。

- `HYPER_MULTICORE_MX_FWD_GUEST_WAVES` 可指定 `0`、`2`、`4` 或 `8`，其中 `0` 关闭分波。
  `auto` 用本地 token 数乘 Top-K 估算路由行数，按本地专家数均分。根据 Up 和 Down 中较窄的输出、
  GMM 分块和 Cube 数，判断两波各自是否有足够的输出块覆盖全部 Cube。满足时对全部槽位启用两波。
  实际执行按每个物理槽的行数切分，波间边界对齐 256 行。若行块数不超过本次启动的 Cube 数，
  或无法为每波分配至少一个完整行块，只有第一波计算，
  其余波仍结算事件。Combine 只等待与发送区间相交的后续波，每个发送任务只发布一次完成信号。
- `HYPER_MULTICORE_MX_FWD_WAVE_SCOPE` 可选 `guest`（仅副本槽位）或 `all`（全部槽位）。
- `HYPER_MULTICORE_MX_PLANNER_TIGHT_FILL` 控制融合副本规划器在原匹配前尝试的接收上限。
  `0` 关闭额外尝试，`1` 增加 108%，`2` 再增加 105%，`3` 再增加 103%。
  在容量约束允许时先尝试较小的上限，未找到匹配则回到原有匹配过程。

副本配额编码按来源数预留固定组计数字段，并将剩余位分给可移动的 K64 组数及其后缀计数。
任一来源的前缀无效或整列计数超出位宽时，整列沿用规划器原切点。该处理保留共享量化组和专家归属。
本卡 MXFP8 打包按数据行、对齐后的 scale 和索引及概率暂存区计算双缓冲行数，放不下一行时使用逐行传输。

### 索引 Push 的计算与回传

`aiv_bound` 对有界设备路由的 HotReplica 整专家索引 Push 分别选择下列排程。
[Host 分派](../../hyper_multicore/modules/mega_moe/backends/mxfp8/projection_schedule.py)
检查实际 GMM 描述符、波数和每个槽位的参与核，再从每次调用清零的事件区中划出计数器。
它排除所有任务、组合事件、路由屏障及原子写入可能触及的位置。
空间不足时只跳过依赖该计数器的排程，事件区和工作区容量不变。

**矩阵分块**。前向所有槽位分波时，同一槽位、同一波的 Up 由空闲 Cube 领取完整输出块。
反向在 dA 和 dX 之间接续分配起始核，在相邻行交替遍历列。两种权重梯度分别在原投影内领取输出块。
每个块只有一个写者，仍由原 GMM 执行完整 K 维累加和尾块处理。空专家沿用原来的清零及完成事件。

**行组回传**。Down 的 M、N 基块均为 256、输出宽度可被 256 整除时，
每个 Cube 等待 FIX 写回完成再给所在行组计数。发送端等该组所有列就绪后才可读取。
[发送队列](../../hyper_multicore/ops/common/mega_moe/mx_ready_send.h)
把实际对端区间与各波求交，允许分片从组内开始或在组内结束。
该路径要求双 QP、唯一的对端队列所有者、启用 Combine 排序且物理槽位不超过 16 个。
发送前统一检查整段队列和区间，不能完整表示时沿用逐波传输。

Dispatch 期间只尝试发送已经就绪的行。该队列发完全部 Dispatch 后才等待剩余行组。
一次最多提交四个同对端请求，暂存空间彼此独立。全部已使用的 QP 完成后才能复用暂存区。
本卡拷贝和远端发送分别累计原分片数，空分片也贡献完成信号。
合并共享专家输出时，有序归并可预读下一个分块，保留 FP32 专家顺序累加、
路由结果舍入到 BF16 以及加共享输出后再次舍入的顺序。

**激活重算**。反向均衡排程下，FC2 前加权的 FP32 SwiGLU 可在前向成对处理量化行。
这要求启用激活重算、激活前截断，且中间维度为 128 的倍数并能容纳在 8192 元素的分块中。
[反向融合](../../hyper_multicore/modules/mega_moe/backends/mxfp8/replay_gradient.py)
只处理已有梯度借核的完整槽位。重算任务等待 dA，在同一遍计算中生成加权激活的列量化、
SwiGLU 梯度和路由概率梯度的乘积项。乘积项复用原激活暂存区，保留整行归约顺序。
输入、量化描述或生产者依赖不匹配时保持原有任务。

**共享专家**。启用共享激活重算且反向 Dispatch 已生成相同的 MXFP8 dY 行数据与 scale 时，
共享 dA 直接读取本次调用的行数据。共享 dW2 仍等待列量化与激活重算完成。
[共享任务分片](../../hyper_multicore/modules/mega_moe/backends/mxfp8/shared_first.py)
按实际行数和量化块对齐，并检查全部备用队列的执行顺序。输入长度与计划不一致时跳过该项。

非索引的副本队列在分两段时使用固定的 256 行对齐切点。Dispatch、GMM、量化和 Combine 共用同一切点。
例如，一个槽位有 681 行时，第一段处理前 512 行，第二段处理剩余 169 行。
只有索引队列能按参与核数合并小槽位的分波。普通路径恢复 dX 时，标量读取路由索引前必须等索引搬运完成。

**版本约束**。MXFP8 适配器 ABI 38 扩展了 GMM 描述符和任务选项。
`MxGmmDescriptor.flags` 低 10 位保留组与波信息，位 10 至 12 标记排程，高 19 位存放参数。
Combine 的 `extra_value_0` 位 30 表示 Down 支持按行组发布。
量化任务的 `extra_value_1` 位 24 标记反向融合，位 25 标记前向成对处理。
升级时同步替换 Python、框架适配器和算子包。

### 队列诊断

```bash
python -m hyper_multicore.modules.mega_moe.schedule list
python -m hyper_multicore.modules.mega_moe.schedule describe two_expert_pipeline
python -m hyper_multicore.modules.mega_moe.schedule compare plan-left.json plan-right.json
```

对已有 host runtime config 调用 `explain_schedule(cfg)` 并保存 JSON，可用 `compare`
检查任务、依赖、每核队列和指纹。`candidate_tasks` 列出窗口候选，可能包含路由任务和共享任务。
`fifo_candidate_tasks` 列出候选 FIFO。任务同时等待两个事件时，`dependent_events` 列出两个事件编号，
两者均参与 `plan_sha256` 的计算。计划导出不读取设备张量。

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

MXFP8 单卡独立对照与分布式验收见[测试指南](../../tests/README.md#mxfp8-概率及选择性重算验收)。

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

MXFP8 的 FC2 前加权路径在 `SwigluGradQuant` 内计算概率梯度。
[反向适配器](../../hyper_multicore/ops/common/mega_moe/adapters/arch35/quantization/dual_axis_mxfp8_worker.h)
复用[单独锁定的 ops-nn 内核](../../hyper_multicore/_build/dependencies.lock.json)，按行执行 FP32 AR 规约。
默认使用 BF16 原值。开启 `SwiGLUParameters(fp32=True)` 时，原值由[前加权适配器](../../hyper_multicore/ops/common/mega_moe/adapters/arch35/quantization/weighted_swiglu_fp32.h)
在乘概率前以 FP32 保存，激活重算也使用同一适配器。加权后的 FP32 激活只在 UB 中用于生成 MXFP8 数据和缩放因子。
dP 复用原 gate/up 双宽队列存放 FP32 原值，另一队列存放 BF16 梯度。整行所需 UB 还包括 FP32 乘积和双缓冲输出队列。
能复用量化输入队列时按多行成批处理。超过队列容量时，由 CANN 内核等待向量计算和输出搬运完成，
再重新划分 UB，每次处理一行。只有整行所需空间超过 UB 容量时才沿特征维分块，
按块累加部分和。提前分块会改变 FP32 加法顺序。

在[非索引 MoonEP 确定性对照](../mega_moe.md#moonep-的确定性路由概率梯度)中，
融合核仍计算并传回 dP，以保留原任务依赖。反向执行器用实际接收行数重新计算最终返回的 dP。
归约维度相同但总行数不同，可能触发不同的 ReduceSum 分块，因此不能把填充行一起送入归约后再截取结果。

执行器在融合核启动前异步读回本次放置的收发长度，在提交归约前等待长度就绪。
按 Combine 元数据将 dP 的 FP32 位模式和原卡行号打包成两个 int32，经 EP 组交换后按行号写回。
每条路由对应唯一行号，无需跨路由累加。最后复用原有逆映射恢复 Top8 顺序。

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
上文的四个概率区域描述 BF16 前加权路径。MXFP8 也支持 FC2 前后加权，前加权在激活量化前应用概率。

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

构造时不分配通信 workspace。绑定时按输入所需的容量桶、显式容量设置及执行路径确定初始分配。
最小 source token 容量桶为 128 行，资源增加后保留高水位供后续调用使用。
调度计划按几何桶缓存，待反向图保留原计划；桶大小不改变真实 token 激活形状。
进入尚未缓存的新桶时需要准备相应计划。

source 容量、实际接收行数和用于分配的专家容量分别维护。精确路由以实际接收量准备元数据，有界路由按配置
预算分配，并在设备侧检查实际接收量。BF16 和 MXFP8 Pull 用路由元数据中的专家容量准备专家缓冲，
MXFP8 Push 使用 workspace 的专家容量。空专家及尾部分片的有效工作量仍由实际计数决定。

共享资源管理协调通信容量、分配、绑定、扩容和清理。一次调用准备路由后，由所选精度后端取得匹配 plan，
借用所需通信存储并组织数学计算。Pull 的源发布与消费处于同一租约内，自动扩容发生在占用租约之前。
各后端独立管理 plan 缓存；反向保留原调用需要的 plan 和状态，不使用模块后来一次调用的“最新结果”。

BF16 缓存按 token 桶和 partial dW 精度组织。MXFP8 按覆盖范围、接收容量和共享 Dense 描述绑定计划。
共享专家的 CANN tiling 还取决于设备、实际矩阵形状及生效的编译配置。兼容队列可为当次共享 Dense 重新绑定描述符。
MXFP8 共享专家在缓存未命中时优先使用 CANN typed tiler，编译图、调优上下文以及不兼容的描述符沿用 CANN 编译侧入口。
typed tiler 与运行时从同一个安装目录或源码构建产物目录加载动态库，缺少桥接库时保留编译侧回退路径。
每轮使用当前权重、梯度目标和动态路由。跨流复用前等待上一次使用的完成事件。

MXFP8 普通执行与内部采集共用 launch 描述符缓存。缓存按设备、buffer 字节边界、几何尺寸、正反向和有效协议区分，
内容不含本次调用的张量地址。跨流复用时等待已有描述符上传完成。

MXFP8 前向在路由校验阶段解析本次调用的权重视图，路由专家使用列表示，共享专家使用行表示。
反向从当时的权重根张量重新解析所需视图，允许分片训练在两次调用间更新物理存储。

MXFP8 Push 在工作区内复用接收区的量化数据和 scale 视图，堆重绑或释放时清除视图。
索引 Push 设置 `forward_dispatch_dtype="mxfp8"` 时，路由专家前向通过一次原生调用分配各自独立的临时张量。源区按计划行数分隔数据和 scale，
融合 Unpermute 的输出按本次实际行数分配。接收计数按需从行单位的 `combine_size` 查看。
整专家调度下，MXFP8 前向 Dispatch 未开启输入重算时，`Up` 和 `RequantizeXCol` 只依赖各自专家的 Dispatch。
AIV0 先安排主路径任务，再按专家顺序执行列量化，与 AIV1 的 Combine 重叠。列表示及 scale 按调用独立保存到反向，
不依赖下一层可能覆盖的接收区。无梯度前向与需要反向的执行计划分别缓存，整层重算时按实际梯度状态选用。

多卡设备路由在当前设备上沿调用流执行且无需扩容时，索引 Push 将本次调用流传给工作区的申请与归还。
Push 反向在申请工作区时获取本次反向的执行流，用于下发描述符和归还工作区。
正反向各自获取执行流，跨流复用仍等待上一次归还记录的完成事件。

[按专家顺序归并](../mega_moe.md#按专家顺序归并)时，独立 Metadata 与融合路由在打包 Dispatch 记录时，
同时写出本次正反向共用的 INT32 行号表，额外占用 `4 × T × K` 字节。每个槽位只读本 token 的逻辑专家 ID，
以较小 ID 数加上此前相同 ID 数确定目标位置，写入最终 Combine 行号。跨核写入无冲突，原始映射仍用于输入重算、通信和概率梯度恢复。
排名比较量为 `O(T × K²)`，大 K 需一并评估路由打包成本。

正反向描述符中的 `reduction_span` 为零时沿用原有归并。否则以当前 rank 的实际源槽位数除以设备 AIV 数向上取整，
与确定性 ScatterAdd 和 IndexAdd 仅沿行分核时的分段一致。宽 H、小 token 数下，Native 可能沿列分核，
此时 MegaMoE 仍沿用上述公式。跨段 token 在 UB 内按段序合并 FP32 部分和。分块只切 H，保留完整 K 维。
分段与工作区容量和调度并行度无关。前向按 AIV、反向按 RestoreDx 逻辑任务分配连续 token 行，各自向 FullLoad
传入全局首行和本任务行数，避免动态调度时用物理核编号计算读写位置。

前向索引表位于可选的路由操作数和原有映射、输出对之前，索引 Dispatch 与 Wave 参数位置相对尾部保持不变。
训练时由 autograd 保存每次调用的行号表，反向仅替换 RestoreDx 的索引操作数。该任务沿用 Combine 完成事件和
可选的 SharedDx 依赖，不使用前向归并事件。两种策略的队列和完成计数相同。

开启[前向路由准备融合](../mega_moe.md#前向路由准备融合)时，Host 按共同上界准备工作区。
本次调用独立持有 mapping、行与元素偏移及 Push 索引记录。Pull 将索引记录写入对称工作区，
反向按本次调用保存的 mapping 重新发布。不同来源的有效长度可以不同，目录跨度在同一调用中保持一致。
独立和融合路径按相同的输入上界、接收系数和专家分布计算对齐后的接收行数上界。
描述符缓存区分输入上界、接收行数上界与参与位。工作区扩容或复用不会放宽本轮接收限制。

多卡时，前向 AIV1 的 Ready leader 执行原握手，其余 AIV1 在可选的 X 行量化之后按连续区间统计直方图。
EP1 不分配握手代次和远端信号，直接使用本地计数。
在 48 KiB UB 内，每个计数核根据桶宽选择 32、16、8 或 4 个子区间。超过 2048 个专家时按 256 桶分块，
覆盖直方图前先保存每个 slot 的核内序号，跨块累加前缀。始终按专家、区间和原始 slot 顺序生成记录。

每个远端目标沿用 Dispatch 的队列所有者，
通过 UDMA QP0 写入本源计数。Push 写入完成即可发信号，随后生成本地记录。
Pull 先生成本地记录，若 X 使用 MXFP8，还需等待源行量化完成并按记录打包 scale。
全部发布者汇合后再发信号，使远端 GET 能安全读取数据与目录。接收端按本地专家范围准备索引暂存区。
计数表和逐源信号放在前向事件区末尾，跨调用保留。下一轮 Ready 结合工作区租约保证旧表已读完。
来源信号到齐后，各核在本地汇合。根据来源行、目标列和输出区的实际对齐跨度选择元数据分组。
空间不足时逐级缩组，最小组仍超出 UB 时由 SIMT 线程直接遍历全局计数表。
两条路径均检查来源总量、参与位和每个目标的接收上界。Dispatch 等待偏移和源行，独立的共享计算仍可先行。
若某个 rank 在路由准备时发现无效权重或共享 tiling，错误入口参加同一轮握手，发布拒绝标记，
让同组设备都能退出。设备错误不可在原进程中重试。

索引 Pull 在任一方向使用 MXFP8 时均预留打包 scale 的空间。反向源端 dY 量化使用独立事件，
即使不重放 X 也不与 dX 归并事件共享计数器。

索引 Push 设置 `backward_dispatch_dtype="mxfp8"` 时，反向 dY 复用工作区中前向 X 的接收区视图。
正反向均使用 MXFP8 时，按物理接收容量和隐藏维度之积 N 分配 N 字节数据和紧随其后的 N/32 字节 scale。
任一方向使用 BF16 时，按 2N 字节分配。输入重算可与 dY 并行，启用时按重传精度单独预留同样行数的接收区。
视图只保存数据与 scale 的地址和布局，缓冲区重绑后重新建立。前向 X 的内容不需要保留在接收区。
在共享 FC1 重算（如有）下发后，框架通过一次原生调用为本次反向分配独立的临时张量。
路由专家按本次前向的接收容量分配，共享专家按实际 token 数分配，源端数据与 scale 按计划行数分隔。
路由和共享专家分别按各自的激活重算选项决定是否分配激活列表示及 scale。
保存的激活和调用方提供的 FP32 权重梯度目标仍独立绑定。

显式共享工作区的设备路由 Push 训练开启 `shared="full"` 时，租约内可复用最近一次共享专家前向的临时存储。
仅在执行流、实际行数和 BMM 临时空间大小均相同时复用。每次调用独立绑定输入和权重，
相加后的输出及待反向保存的张量不引用该临时区。进入反向时释放这份缓存，避免继续占用反向临时空间。
未开启共享全量重算时，保留的激活仍按调用独立分配。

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
解释器退出时各 rank 未必能同时参与，`atexit` 仅设置进程终止标记，不再调用清理回调。
框架确认进程无法继续时，应在销毁组之前调用 `mark_process_terminating()`。
标记后保留资源所有权，跳过模块与后端钩子的集体释放，仍转发 Torch 原始 shutdown。
不得从 signal handler 中执行 collective。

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

新增计算或通信能力需检验其数值、路由和资源契约。用相同输入比对前向结果、输入与权重梯度、概率梯度，
并覆盖空输入、负载不均、动态尺寸、重算和兼容层资源复用。对计划或缓冲区的改动分别验证首次使用、
热缓存、形状交替及容量变化后的执行，区分准备、下发和设备运行耗时。

### 问题定位

| 现象 | 优先核对 |
| --- | --- |
| 消费者持续等待 | 生产者是否存在、依赖计数是否达到阈值、队列能否推进，通信数据是否完成 |
| 任务覆盖或输出异常 | 图中切分传播来源、lowering 后工作量、尾块与空专家处理、实际核放置 |
| scratch 或依赖计数越界 | 本次容量、物理分配字节数、每核存储及 Host/Device 对布局的解释 |
| native 算子加载或组装失败 | [构建与安装](../build.md)中的制品身份、依赖与日志 |
| 离线脚本导入失败 | 使用当前后端的完整模块路径，从正确的包环境通过 `python -m` 运行 |
