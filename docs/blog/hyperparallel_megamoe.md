# HyperParallel-MegaMoE：面向昇腾的MoE训练通算融合

<!-- markdownlint-configure-file {"MD033":{"allowed_elements":["a","strong","sup"]}} -->

> HyperMulticore 的当前接口与接入方式见 [MegaMoE 使用指南](../mega_moe.md)。

## 前言

随着大模型向更大的参数规模、长上下文和原生多模态演进，模型结构也在持续调整计算与存储的分配方式。其中，混合专家架构（Mixture of Experts，MoE）通过仅激活部分专家，在扩大模型容量的同时控制每个token的计算量，已成为大模型扩展的主流技术路线之一。但稀疏激活也使执行过程更加复杂：token需要根据路由结果跨卡交换，不同专家的接收量动态变化，矩阵计算、激活计算与通信之间又存在连续的数据依赖。随着单项算子的性能逐步提高，**跨算子的等待、核资源的交替空闲和热点专家的执行长尾，越来越直接地影响MoE训练效率。**

昇腾 AI Core 提供了分工明确的 Cube 与 Vector 资源。Cube 擅长矩阵乘加，Vector 承担向量计算，并配合数据搬运完成设备侧通信。这为通信、矩阵计算和向量计算的并行执行提供了硬件基础。**MegaMoE** 源于 HyperParallel 的 Multicore 实现，现由独立的 HyperMulticore 包提供。它将不同专家组的通信与计算组织成流水。同一框架还提供 MegaGate 与 MegaMHC，分别面向专家路由和多流残差连接。

MegaMoE 支持在昇腾 **910B、910C 和 950** 上接入 PyTorch MoE 专家并行训练，覆盖专家前向及输入、专家权重和路由概率的反向梯度。910B（`ascend910b`）和 910C（`ascend910_93`）使用 `arch22` 的 BF16 后端。950（`ascend950`）使用 `arch35`，支持 BF16 和 MXFP8。<sup>[\[7\]](#ref7)</sup>

在 910C 的 BF16 路由专家训练对照中，MegaMoE 的 Push 与 Pull 均与仓库的原生 MoE 实现达到 **bitwise 对齐**。对照在相同输入、路由、初始权重和数值配置下，以 EP8 分别运行 4 步。每步在所有 rank 上逐字节比较前向输出、输入梯度、路由概率梯度、两组专家权重梯度，以及 AdamW 更新后的 BF16 参数、FP32 主权重和优化器状态。<sup>[\[11\]](#ref11)</sup>

![Multicore多核并行框架与MegaMoE总览](assets/hyperparallel_megamoe/multicore_overview.png)

图1　Multicore 统一编排矩阵、向量与通信任务。右侧以 BF16 前向为例，示意专家组间的通算流水。

## 01 MoE基本机制

MoE将Transformer中的前馈网络扩展为多个专家，由Router为每个token选择少量专家，并生成对应的加权系数。在专家并行（Expert Parallel，EP）下，不同设备持有不同专家的参数。来源设备先根据路由结果整理 token，再通过 Dispatch 把输入发送到专家所在设备。各专家完成前馈计算后，Combine 将结果送回来源设备，随后恢复 token 顺序。默认在 FC2 后按路由概率加权。以常用的SwiGLU专家为例，计算包含gate/up投影、SwiGLU激活和down投影，多个专家的矩阵乘通过Grouped MatMul（GMM）组织。由此，专家执行形成了**Dispatch、GMM1、SwiGLU、GMM2、Combine**这条核心流程，其中两次GMM主要使用Cube，激活和通信任务使用Vector侧资源。<sup>[\[2\]](#ref2)</sup>

![MoE基本机制与专家并行](assets/hyperparallel_megamoe/moe_expert_parallelism.png)

图2　以一个 token 选择两个专家为例，展示跨设备分发、专家计算与结果返回。图中使用默认的 FC2 后加权。

这条流程的性能难点，在于各阶段的工作量、使用资源和就绪时间并不一致。在按完整算子同步的执行方式下，即使某组专家的输入已经到齐，也可能要等待其他专家的通信结束后再统一启动计算；矩阵乘期间Vector没有充分参与后续工作，激活计算期间Cube又可能空闲。路由不均衡会进一步放大这种等待：少数热点专家决定一个阶段的尾部耗时，其他专家却已经完成了自己的工作。因此，我们需要同时处理两个层次的衔接，一是不同设备之间的通信与本地计算重叠，二是同一设备内Cube与Vector的工作重叠。MoE拥有多组相对独立的专家任务，可以为这些资源提供交错执行的空间。为利用这种并行性，我们需要在保持数据依赖的同时，将不同阶段的任务统一编排到Cube与Vector上。

## 02 Multicore：面向昇腾的多核协同执行框架

针对上述跨算子等待与核资源利用不足的问题，我们设计了Multicore多核协同执行框架，将一段计算表达为包含矩阵、向量和通信任务的计算图。框架将算子数值实现与执行编排分开：底层继续调用已有GMM、SwiGLU等高性能实现，上层则描述各项任务的数据范围、目标核类型及上下游依赖。同一阶段可以按数据块拆为多个任务，并依据实际计算结构建立阶段间的数据依赖，使输入已经就绪的部分先推进。<strong>这种设计把优化重点从单个算子延伸到跨算子的资源分工与执行顺序。</strong>不同计算结构可以复用同一套任务表达，再针对各自的数据流安排流水。<sup>[\[1\]](#ref1)</sup>

执行过程分为 Host 侧规划与设备侧运行。Host 根据任务图和切分配置生成任务描述、Cube/Vector 队列及事件阈值，并结合具体场景重排任务顺序。设备上的 Worker 按队列及其就绪策略选取任务，在完成计数达到依赖阈值后执行，结束时更新下游事件。由此，不同数据块可以按依赖衔接后续阶段，其他就绪任务则在另一类核资源上推进。任务队列、依赖同步和诊断能力由框架统一提供，新增MegaKernel可以复用这些机制，再围绕自己的计算结构设计流水。在这一框架下，MegaMoE围绕专家前反向的数据流设计通算与CV流水，MegaMHC则利用多流残差连接中的独立分支组织CV重叠。<sup>[\[1\]](#ref1)</sup>

## 03 MegaMoE技术方案

### 3.1 前向：通信与计算、Cube与Vector协同流水

以 BF16 的 SwiGLU 路径为例，MegaMoE 将 Dispatch 到 Combine 的五个核心阶段组织进一次 megakernel 执行。GMM1 合并计算专家的 gate 和 up 投影，Vector 上的 SwiGLU 消费投影结果，GMM2 再将激活映射回隐藏维度。通信任务把来源 token 送到专家，并将专家输出写回。对同一组专家，任务仍按数据依赖推进。对不同专家组，分发、激活或回传可以与另一组的矩阵计算重叠。完整调用还包含路由整理和输出恢复。MXFP8 沿用路由与通信流程，并对专家输入和中间激活进行量化，为 GMM 提供量化数据及其 scale。<sup>[\[2\]](#ref2)</sup>

![MegaMoE前向通算与Cube/Vector流水](assets/hyperparallel_megamoe/forward_pipeline.png)

图3　相同阶段工作量假设下的执行排布。专家组A的矩阵计算可与组B的分发重叠，A的激活可与B的矩阵计算重叠，A的结果回传也可与B的后续计算重叠。两条结束虚线标出各自完成位置，间隔表示流水带来的执行时间缩短，仅为机制示意。

例如，专家组 A 的输入就绪后，Cube 开始其 gate/up 投影，Vector 继续处理组 B 的 Dispatch。A 的投影完成后，Vector 执行 A 的 SwiGLU，此时 Cube 转去计算 B 的投影。随后 A 的 down 投影可与 B 的激活重叠，A 的 Combine 也可与 B 的 down 投影重叠。更细的通信分片可以让部分数据更早到达，也会增加任务与信号开销。通信与激活都使用 Vector，通信排队过多还可能推迟 SwiGLU。后续 GMM 由执行计划中对应数据块的依赖计数决定何时就绪。<sup>[\[2\]](#ref2)</sup>

### 3.2 单边通信与Rank感知调度

为了让跨卡数据传输参与核内流水，MegaMoE 通过 SHMEM 对称内存发起单边读写。路由元数据给出位置和长度，完成协议保证数据可见并允许后续任务消费或复用对应存储。Dispatch 默认用 Push，由来源 rank 发起 PUT。切换到 Pull 后，由专家所在 rank 发起 GET。两种模式下 Combine 均通过 PUT 返回结果。分发方向决定来源区和接收区的使用方式，可按负载和显存需求选择。<sup>[\[3\]](#ref3)</sup>

![RATR通信顺序与热点接收示意](assets/hyperparallel_megamoe/rank_aware_reordering.png)

图4　以 EP4 Push 为例，示意 RATR 如何按来源 rank 循环错开目标 peer。图中的轮次表示一种排队方式，实际传输时序取决于队列分配、数据依赖、负载和互联。

多个来源在同一时段访问同一个目标 rank 时，流量集中可能使接收和后续计算形成长尾。生成基础通信队列时，Rank 感知任务重排（Rank-Aware Tile Reordering，RATR）按本地 rank 对目标 peer 顺序作循环偏移，按专家和通信分片交错排列 Dispatch 和 Combine 各自的传输任务。`arch35` 的 BF16 与 MXFP8 路径还会给每个远端 peer 分配固定的通信 Worker，并按 FIFO 执行其队列。任务重排只调整传输顺序。热点专家接收的 token 数由路由决定，仍可通过专家放置优化计算负载。<sup>[\[3\]](#ref3)</sup>

### 3.3 反向：将通算融合扩展到完整训练流程

MoE 训练的反向要计算输入梯度、gate/up 与 down 权重梯度，以及路由概率梯度。以 BF16 为例，独立的反向任务图统一调度梯度分发（DispatchGrad）、四类 GMM、SwiGLUGrad 和输入梯度回传（CombineGrad）。四类 GMM 分别处理 down 权重梯度、中间激活梯度、专家输入梯度和 gate/up 权重梯度。激活与输入梯度位于继续向前一层传播的依赖链上，权重梯度交给外层训练框架用于参数更新。<sup>[\[4\]](#ref4)</sup>

![MegaMoE反向计算图与Cube队列](assets/hyperparallel_megamoe/backward_schedule.png)

图5　BF16 反向任务依赖及一种 Cube 队列排布。GateGrad 到 W1Grad 的箭头表示任务调度依赖，W1Grad 的数学输入是专家输入和投影梯度。四类 GMM 共享 Cube。

在反向前半段，down 权重梯度和中间激活梯度都使用已经分发到专家侧的输出梯度。按专家交错排列这两类 GMM，可以让 Vector 更早获得可执行的 SwiGLUGrad 任务。在后半段，SwiGLUGrad 产生的投影梯度供输入梯度与 gate/up 权重梯度计算使用。专家输入梯度就绪后，CombineGrad 可以与后续的 gate/up 权重梯度计算重叠。实际队列由架构、精度后端和调度配置决定，反向所需的前向状态由相应后端保存或重算。<sup>[\[4\]](#ref4)</sup>

默认在 FC2 后加权时，来源 token 的输出梯度按各条路由概率分配给专家，概率梯度由返回的专家结果和来源输出梯度得到。BF16 也可按模型语义在 FC2 前加权，此时概率梯度由专家侧的未加权激活与 FC2 输入梯度计算，再沿路由返回。两种方式都按原路由映射汇总输入梯度，并通过自动微分把输入、专家权重与路由概率的梯度接回模型。梯度归约和优化器更新由外层训练框架负责。<sup>[\[4\]](#ref4)</sup>

### 3.4 模型接入

模型通过 `MegaMoeExperts` 执行 Router 选中的专家。执行器用隐藏维度、专家中间维度、全局专家数和 TopK 固定配置，由 `ep_group` 推导专家并行组大小。外层模型仍持有专家参数、Router、辅助 loss 和共享专家。以下 BF16 片段在 eager 模式下使用已初始化的 HCCL EP 组，输入和本 rank 专家权重位于同一 NPU。Router 的专家编号与概率按展平后的 token 顺序排列，形状为 `[T, K]`。<sup>[\[5\]](#ref5)</sup>

```python
from hyper_multicore import MegaMoeExperts

experts = MegaMoeExperts(
    hidden_size=hidden_size,
    intermediate_size=intermediate_size,
    num_experts=num_experts,  # 全局路由专家数
    top_k=top_k,
    ep_group=ep_group,
    precision="bf16",
)

# topk_ids 和 topk_weights 由原模型的 Router 产生。
routed_output = experts(
    hidden_states,
    topk_ids=topk_ids,
    topk_weights=topk_weights,
    expert_weights=(gate_up_weight, down_weight),
)
output = routed_output + shared_expert(hidden_states)
```

原模型权重满足布局约定时，可以保留原参数和 checkpoint 键。BF16 的 gate/up 与 down 权重由模型组织为 EIO 或 EOI 布局。FSDP 场景下，在参数 unshard 后传入本 rank 的有效权重。需要对齐模型的 SwiGLU 裁剪和概率位置时，可在构造执行器时配置 `activation` 与 `numerics_options`。950 上的 MXFP8 路径使用同一接口，模型传入 EIO 布局的原始权重张量，并提供前向使用的列向量化数据与 scale、反向使用的行向量化数据与 scale。<sup>[\[5\]](#ref5)</sup>

实际训练中的输入长度与专家负载会变化。执行器按实际输入维护 token 容量并复用缓存计划，计算中间数据按本 rank 接收量分配。Push 接收区容量不足时，运行时按约定协调扩容。使用相同配置、串行执行的 MoE 层可在首次调用前共享 workspace，各层仍保有自己的参数、梯度和待反向激活。接入时应核对输出、输入梯度、路由梯度、权重梯度及单步更新，再比较执行效率。<sup>[\[5\]](#ref5)</sup>

## 04 MegaGate与MegaMHC

### 4.1 MegaGate：路由计算融合

MoE 在专家执行前通过 Router 完成评分与选择。MegaGate 的线性投影由 Torch 执行。当评分函数为 `sqrtsoftplus` 且 NPU 输入非空时，native Route 融合后续评分、偏置修正、TopK 和权重处理，并通过 RouteGrad 支持一阶反向。`softmax` 和 `sigmoid` 走 Torch 路径。选择阶段使用修正后的评分，路由权重取原始评分，仅在 TopK 大于 1 时做归一化，随后乘缩放系数。`MegaGate.from_module` 可以复用已有 Router 的投影权重和修正偏置，输出的专家编号与路由概率可直接交给 MegaMoE。<sup>[\[8\]](#ref8)</sup>

### 4.2 MegaMHC：多流残差连接的融合与CV流水

mHC将单条残差连接扩展为多条残差流，通过可学习映射完成输入混合、子层输出回写与残差流之间的信息传递。这一结构在每个连接边界包含残差更新、归一化、映射投影与映射生成等操作，矩阵计算和向量计算交替出现，也存在可以独立推进的分支。我们面向四流shifted mHC实现了MegaMHC，在保留跨层状态与数学定义的基础上，通过 Multicore 统一编排这些操作。残差更新与归一化转换完成后，Cube 执行映射投影，Vector 推进输入混合与 RMSNorm。投影结果就绪后再完成映射生成及 Sinkhorn 处理。<strong>利用shifted布局中的分支独立性，映射投影可以与输入混合、RMSNorm形成CV重叠。</strong>我们进一步按token分块组织任务，以事件协调数据就绪和中间缓冲复用，减少按完整阶段串行执行产生的等待。MegaMHC同时提供前向和反向路径，已有四流 shifted mHC 模块可通过 `MegaMhc.from_module` 绑定原参数和配置，Attention、FFN等子层计算继续由原模型执行。<sup>[\[9\]](#ref9)</sup>

![MegaGate路由融合与MegaMHC的CV流水](assets/hyperparallel_megamoe/megagate_and_megamhc.png)

图6　MegaGate 以 NPU 上的 `sqrtsoftplus` 路径为例，线性投影独立执行，native Route 融合后续路由处理。MegaMHC 利用 shifted 布局，将映射投影与输入混合、RMSNorm 分支交错推进。图中展示前向依赖。

## 05 性能收益

### 5.1 算子级收益

MegaMoE主要通过减少核心执行链的launch边界、提高通算与CV重叠程度来缩短专家执行时间。核心流程的计时用于观察融合本身的效果。完整模块的计时还包括路由整理、元数据准备和输出恢复，更接近模型实际开销。芯片、精度、EP 布局、每卡 token 数、专家负载分布和通信模式都会改变可重叠的工作量，首次构建计划、进入新容量桶和扩容也会引入额外成本。因此，算子对照应在一致配置下进行，并区分初始化与稳定执行区间。下表列出待测的 MegaMoE 前向、反向和完整模块对照，以及 MegaGate 路由与 MegaMHC 连接边界的单项对照。

| **测试项目** | **常规实现** | **融合实现** | **加速比** |
| :--- | :---: | :---: | :---: |
| 前向核心流程 | TODO | TODO | TODO |
| 反向核心流程 | TODO | TODO | TODO |
| 完整MoE模块前向与反向 | TODO | TODO | TODO |
| MegaGate路由前向与反向 | TODO | TODO | TODO |
| MegaMHC边界前向与反向 | TODO | TODO | TODO |

### 5.2 Profiler精细收益分析

外层 Profiler 记录大内核的总耗时。HyperMulticore 的内部 Profiler 为 BF16 和 MXFP8 的前反向收集 Worker 任务时间线，包括执行、依赖等待与运行时发布完成事件的区间。导出的 Chrome Trace 可以与同一采集窗口的外层轨迹联合分析，定位通信等待、Vector 竞争和热点专家长尾。判断重叠时应按核对齐实际区间。<sup>[\[6\]](#ref6)</sup>

<strong>TODO：</strong>补充算子级实测数据、前反向内部Profiler时间线，以及整网训练的单步时间、吞吐和显存对照。

### 5.3 整网训练收益

整网训练还受到Attention、参数通信、共享专家及优化器等阶段影响。我们将在相同模型配置、精度与并行策略下，关闭诊断后测量稳定区间的单步时间和吞吐，同时检查输出、梯度及单步更新的一致性。对于不同token规模与专家负载，应分别记录对应的EP布局和通信模式，再结合算子与内部Profiler结果解释整网变化，并比较仅启用MegaMoE与三组件同时启用的结果，评估各项融合在完整训练中的综合效果。

| **模型、并行与融合配置** | **常规实现单步时间** | **融合实现单步时间** | **训练吞吐** | **整网加速比** |
| :--- | :---: | :---: | :---: | :---: |
| 仅MegaMoE（配置TODO） | TODO | TODO | TODO | TODO |
| 三组件同时开启（配置TODO） | TODO | TODO | TODO | TODO |

## 06 总结与展望

MegaMoE 将专家前反向的通信、矩阵计算和向量计算组织成按依赖推进的任务。专家组间流水使分发、回传与专家计算有机会重叠。模型可用同一个执行接口接入 BF16 与 MXFP8 后端，并复用已有的 Router 和参数管理。MegaGate 与 MegaMHC 分别将同一执行框架用于路由处理与多流残差连接。

针对热点专家造成的负载长尾，`ascend910_93` 上的多 rank EP 可以在 BF16 Push 路径显式启用 HotReplica，并使用匹配的 native 制品。规划器根据各 rank 的接收负载、搬运权重与回传梯度的成本选择专家放置，预留容量模式也会考虑热点导致的扩容。副本承接部分 token 后，梯度回传给参数所属的原 rank。默认按原专家归属执行。<sup>[\[10\]](#ref10)</sup>

## 参考资料

接口、平台与执行机制按 HyperMulticore `master` 的 `d1149472` 核对。配图沿用 HyperParallel 原稿，图中的时间线为机制示意。

1. <a name="ref1"></a>[HyperMulticore 系统架构](../architecture.md)、[Python 接口与稳定性](../../hyper_multicore/README.md)。
2. <a name="ref2"></a>[专家数据流与精度后端](../design/mega_moe_design.md)、[BF16 前向执行图](../../hyper_multicore/modules/mega_moe/backends/bf16/forward/graph.py)、[MXFP8 执行图](../../hyper_multicore/modules/mega_moe/backends/mxfp8/graph.py)。
3. <a name="ref3"></a>[通信与队列调度](../design/mega_moe_design.md#队列与通信进展)、[RATR 任务重排](../../hyper_multicore/scheduler/scheduler.py)、[通信 Worker 队列](../../hyper_multicore/modules/mega_moe/transport.py)。
4. <a name="ref4"></a>[BF16 反向设计](../design/mega_moe_design.md#bf16-反向)、[FC2 前加权的反向计算](../mega_moe.md#fc2-前加权的反向计算)。
5. <a name="ref5"></a>[训练接入与权重迁移](../../examples/README.md#moe只替换路由专家执行)、[双卡前反向示例](../../examples/mega_moe_minimal.py)、[MXFP8 权重约定](../mega_moe.md#mxfp8-权重约定)。
6. <a name="ref6"></a>[内部 Profiler 与外层 Trace 融合](../diagnostics.md#与外层-trace-融合)。
7. <a name="ref7"></a>[MegaMoE 精度支持](../mega_moe.md#精度支持)、[SoC 构建目标](../build.md#soc-选择)、[CANN 芯片标识示例](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/ascendc_operator_development/04_matmul_basic/04.04_chapter_test.ipynb)。
8. <a name="ref8"></a>[MegaGate 路由语义与训练路径](../mega_gate.md)。
9. <a name="ref9"></a>[MegaMHC 四流状态与训练接口](../mega_mhc.md)、[前向任务图](../../hyper_multicore/modules/mega_mhc/graph.py)。
10. <a name="ref10"></a>[HotReplica 设备与制品要求](../../hyper_multicore/modules/hot_replica/capability.py)、[专家放置规划器](../../hyper_multicore/modules/hot_replica/planner.py)。
11. <a name="ref11"></a>[BF16 专家训练 bitwise 对照用例](../../tests/README.md#npu-入口与设备数)。

相关技术阅读：[Hazy Research：Look Ma, No Bubbles!](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)、[Cohere：Inside the megakernel serving engine for North Mini Code](https://cohere.com/blog/megakernels)、[Mirage作者博客：Compiling LLMs into a MegaKernel](https://zhihaojia.medium.com/compiling-llms-into-a-megakernel-a-path-to-low-latency-inference-cf7840913c17)、[Triton-distributed：EP All-to-All Fused Megakernel](https://triton-distributed.readthedocs.io/en/latest/kernels/nvidia/ep_all2all_fused.html)。
