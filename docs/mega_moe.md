# MegaMoE

`MegaMoeExperts` 接收 Router 选出的专家编号和概率，使用调用方持有的专家权重完成分发、专家计算与结果恢复。
MegaMoE 通过 megakernel 组织专家计算与通信，在任务依赖允许时重叠执行分发、计算和结果返回。
本文说明计算行为、调用方式、数值选择及资源使用。Router 评分和 TopK 选择由外部模型或 [MegaGate](mega_gate.md) 完成；
专家参数、优化器与参数分片也由模型管理。

| 阅读需求 | 位置 |
| --- | --- |
| 完成第一次调用 | [基本用法](#基本用法) |
| 检查输入、权重与返回值 | [接口说明](#接口说明) |
| 选择 BF16 或 MXFP8 | [精度支持](#精度支持) |
| 对齐模型数学与梯度 | [数值配置](#数值配置) |
| 管理容量、共享与关闭 | [训练与资源管理](#训练与资源管理) |
| 调整通信与任务执行 | [执行调优](#执行调优) |
| 修改任务、后端或资源实现 | [MegaMoE 设计](design/mega_moe_design.md) |

## 用途与计算关系

一次专家调用包含以下步骤：

```text
dispatch → up_proj → SwiGLU → down_proj → combine
```

在 EIO 权重语义下，单个专家的输入记为 X，两层权重为 W1、W2：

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

Torch 模型通过 `MegaMoeExperts` 执行 Router 选出的专家。`precision="bf16"` 为默认后端，
支持 A2、A3 和 A5。`precision="mxfp8"` 支持 A5。产品系列、芯片型号及 SoC 构建目标见
[SoC 选择](build.md#soc-选择)。两种后端
使用相同的 forward 参数。先按[构建与交付](build.md)激活 CANN 和 native payload。

以下是两卡 EP 的调用片段。业务进程需先选定当前 NPU、初始化 HCCL 进程组，
并准备本 rank 的 `hidden_states` 及 Router 输出 `topk_ids`、`topk_weights`。
所有 EP rank 须按相同顺序参与调用，不能只在持有非空输入的 rank 上执行。
完整的初始化、前反向及退出流程见[独立运行示例](../examples/mega_moe_minimal.py)。

```python
import torch
import torch.distributed as dist
from hyper_multicore import MegaMoeExperts

experts = MegaMoeExperts(
    hidden_size=512,
    intermediate_size=128,
    num_experts=4,
    top_k=2,
    ep_group=dist.group.WORLD,
)

# 当前 EP rank 的模型参数，FSDP 场景需在专家模块的 unshard 后取得。
gate_up_weight = torch.nn.Parameter(torch.empty(2, 512, 256, device="npu", dtype=torch.bfloat16))
down_weight = torch.nn.Parameter(torch.empty(2, 128, 512, device="npu", dtype=torch.bfloat16))
torch.nn.init.normal_(gate_up_weight, std=0.02)
torch.nn.init.normal_(down_weight, std=0.02)
output = experts(hidden_states, topk_ids, topk_weights, expert_weights=(gate_up_weight, down_weight))
```

`ep_group` 也可以是 PP/DP 内的 EP 子组，本地专家数量及归属由该组的大小和组内 rank 顺序确定。
EP 大小从 `ep_group` 推导。独立单 rank 可省略 `ep_group`，
已初始化的多 rank 作业必须显式传入，包括使用单成员 EP 子组的情况。
MegaMoE 不接受 TP 大小参数。

**多层模型接入时，请在兼容的串行 MoE 层首次 forward 前显式调用 `MegaMoeExperts.share_execution_resources(...)`。**
单层示例不需要共享；整网接入见[资源共享与关闭](#资源共享与关闭)。
跨节点网卡选择及组内关闭要求见 [SHMEM 生命周期](shmem.md)。

## 接口说明

模型执行和数值配置从 `hyper_multicore` 导入，执行调优配置从 `hyper_multicore.experimental` 导入：

| 公开接口 | 用途 | 使用约定 |
| --- | --- | --- |
| `MegaMoeExperts` | 配置模型尺寸和 EP 组，执行专家前反向并管理执行资源 | 公开稳定 API；专家参数由调用方持有，每次 forward 传入。 |
| `MegaMoeRecomputeOptions` | MXFP8 重排、激活与共享专家重算 | 通过 `recompute_options=` 传入，默认全部关闭。 |
| `MegaMoeNumericsOptions` | 配置路由概率的应用位置及 partial dW 精度 | 公开稳定 API；通过 `numerics_options=` 传入，按来源模型选择数值语义。 |
| `MegaMoeTuningOptions` | 配置通信模式、容量、分片、专家放置和可选调度 | 公开实验 API；通过 `tuning_options=` 传入，字段与默认策略可能随版本调整。 |
| `MegaMoeSchedulerOptions` | 配置数学任务顺序、就绪扫描和 lowering | 公开实验 API；作为 `MegaMoeTuningOptions(scheduler=...)` 传入。 |

构造 `MegaMoeExperts` 时指定模型尺寸和执行选项；构造本身不创建专家参数或分配通信 workspace。

| 构造参数 | 必填 / 默认值 | 含义 |
| --- | --- | --- |
| `hidden_size` | 必填 | 输入与输出的隐藏维度 H |
| `intermediate_size` | 必填 | 每个专家的 SwiGLU 中间维度 I |
| `num_experts` | 必填 | 全局路由专家数 E，须能被 EP 大小整除 |
| `top_k` | 必填 | 每个 token 选择的专家数 K |
| `ep_group` | `None` | 独立单 rank 可省略；分布式作业显式指定 EP 组 |
| `precision` | `"bf16"` | 可选 `"bf16"` 或 `"mxfp8"`，硬件与权重要求见精度支持 |
| `numerics_options` | `None` | FC2 后加权，原生 partial dW 精度，路由输出在共享加法左侧 |
| `shared_intermediate_size` | `None` | 一个本地 MXFP8 共享专家的 SwiGLU 中间维度，启用时取 64 的正整数倍 |
| `recompute_options` | `None` | 选择性重算；区别于外层整模块 checkpoint |
| `tuning_options` | `None` | 使用默认执行策略，公开实验配置见执行调优 |

本地专家数为 E/EP，专家归属按组内 rank 顺序确定。同一进程的 SHMEM 同时只能绑定一组有序的 EP 成员。

### 输入与权重

下文用 `E` 表示全局专家数、`EP` 表示专家并行组大小、`H` 表示隐藏维度、`I` 表示专家中间维度，
`K` 为每个 token 选择的专家数（`top_k`）。

设 `S` 为一个或多个 token 维度，`T=prod(S)`。本次输入、路由张量和本地专家权重位于同一 NPU。

| 参数或返回值 | 形状 | 类型与用途 |
| --- | --- | --- |
| `hidden_states` | `[*S, H]` | BF16；本 rank 的输入 token |
| `topk_ids` | `[T, K]` | INT32/INT64 专家编号；范围为 `[0, E)`，每行不重复 |
| `topk_weights` | `[T, K]` | 浮点路由概率；参与专家结果加权，可回传梯度 |
| `expert_weights` | 两个本地权重组成的 tuple | 每次调用必填；BF16 布局见下文，MXFP8 物理权重见精度支持 |
| `tokens_per_expert` | `[E]` | 可选的 INT32/INT64 精确本 rank histogram |
| `shared_expert_weights` | `([2I_s,H], [H,I_s])` | 启用共享专家时每次传入当前的 Dense MXFP8 权重根 |
| `routed_up_offload` | MXFP8 可选回调 | 接收本次保存的路由专家 GMM1 输出，返回无参恢复回调或 `None` |
| 返回的 `output` | 与 `hidden_states` 相同 | 保持输入 shape 和 BF16 dtype，恢复到原 token 顺序 |

两种精度均按实际输入管理 token，各 rank 可不等长或为空。所有 EP rank 必须按相同顺序进入正反向，
并使用一致的梯度参与策略。

`routed_up_offload` 由训练框架负责搬运。搬出流需等待前向 kernel 消费完该张量，
恢复回调须在反向读取前返回内容一致、同形状、同设备的 BF16 张量。该回调面向路由专家。

省略 `tokens_per_expert` 时内部统计；传入时由调用方保证与当前 ID 一致，不会重新统计来验证其内容。
连续 INT32 可直接使用，INT64 或非连续输入会转换。

BF16 的两个本地权重须采用相同布局：EIO 为 `([E/EP, H, 2I], [E/EP, I, H])`，
EOI 为 `([E/EP, 2I, H], [E/EP, H, I])`。首次使用时依据两组形状自动识别并绑定布局；
同一资源组和对应 EP rank 后续须保持相同布局。gate/up 顺序、权重布局及数值选项需与来源模型对齐。
EIO 非连续权重每次执行时转换为连续存储，梯度回到原参数；EOI 须连续，native 直接读取。
执行器不拥有参数或优化器状态；FSDP 应在参数所属模块的 forward 内传入当前 unshard 权重。

Router 已有精确计数时，可直接传入：

```python
output = experts(
    hidden_states,
    topk_ids,
    topk_weights,
    expert_weights=(gate_up_weight, down_weight),
    tokens_per_expert=tokens_per_expert,
)
```

### 自适应专家放置

通过 `MegaMoeTuningOptions(expert_placement=HotReplicaPlanner())`，MegaMoE 可在受支持的 EP 环境中启用热点专家副本。
HotReplica 根据本次路由负载决定是否将部分专家 token 行交给其他 rank。模型继续持有原属参数和优化器状态，副本梯度归回原属专家。

默认不启用专家放置。接入示例、支持范围、Planner 参数、资源配置及激活重算见 [HotReplica](hot_replica.md)。

## 精度支持

| 配置 | BF16 | MXFP8 |
|---|---|---|
| `precision` | `"bf16"`，默认 | `"mxfp8"`，A5 |
| `hidden_states` | BF16 | BF16；dispatch 后量化 |
| token 规格 | 按调用自动管理 | 按调用自动管理 |
| 权重 | 模型持有，每次 forward 传入 `expert_weights`；EIO/EOI | 模型持有的外部 MX root；EIO |
| H / I | 正整数；尺寸支持范围见下文 | 均须为 64 的正整数倍 |
| 激活与概率位置 | 支持 SiLU 前后裁剪、FC2 前或后加权 | 支持 SiLU 前裁剪、FC2 前或后加权 |
| 调度选择 | A2、A3 支持 compact、nominal 和专家批处理；A5 使用逐专家 dense | A5 逐专家 dense；拒绝 compact、nominal 和 batching |
| 诊断 | task profiler 与适配范围内的 tensor dump | task profiler；不支持 tensor dump |
| `dispatch_mode` | `push` / `pull` | `push` / `pull` |

BF16 要求 H、I 为正整数，实际可执行范围还受目标架构的 GMM、SwiGLU tiling 约束；
基本示例使用 H=512、I=128，接入其他尺寸时需在目标硬件上验证。
计算适配见[精度后端与计算适配](design/mega_moe_design.md#精度后端与计算适配)，
设备验证见[测试指南](../tests/README.md#npu-用例执行)。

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
不保存临时 view 来替代当前权重。权重准备的完整回放入口见
[A5 独立回放](build.md#独立回放与队列诊断)。

### MXFP8 共享专家

在 `ascend950` 上设置 `shared_intermediate_size=I_s`，并在每次调用时传入
`shared_expert_weights=(gate_up_weight, down_weight)`。共享专家对本 rank 的全部原始 token
执行 SwiGLU FFN，独立于 `num_experts`、TopK 和路由权重。共享权重使用上述 MXFP8 root
约定中的物理 dtype，按 Dense EOI 布局解释。前向需要 `row_data/row_scale`，反向需要
当次 gather 后的 `col_data/col_scale`。共享专家沿用执行器的激活参数与 partial dW 精度。
无 bias 的当前接口由调用方持有权重和相应的 FSDP 分组。

共享专家的矩阵乘使用 CANN Dense `QuantBatchMatmulV3` 的无 batch Blaze 路径。
使用已安装的 CANN OPP tiler 按实际本地 token 数生成 tiling。普通和 L0C ping-pong 分支由
Cube 单独执行。前向或反向选中 Stream-K 时，Cube 计算 partial，AIV0 等全部 partial 就绪后
按原生顺序归并 FP32 分片，再转换为输出 dtype。同一个共享阶段的计算和归并使用同一调度配置。
运行环境需要提供 `tbe.common.utils.op_tiling` 和与 worker 兼容的 tiling。
训练包可通过 `HYPER_MULTICORE_MXFP8_TYPED_TILING=1` 启用可选的 CANN C++ tiler。
使用目标 CANN SDK 执行 `bash scripts/build_qbmm_tiling.sh`，将生成的库放在
`hyper_multicore/tasks/`。该路径按实际 M/N/K 取同一算子的描述符，继续使用现有描述符校验。
库不可用、CANN 图或调优上下文启用、当前描述符无法生成或校验失败时，沿用 CANN 编译路径。

推理校验前向各阶段，带梯度的调用在路由前一并校验反向。若 tiling 失败，出错 rank 的异常
包含共享专家阶段、布局和矩阵形状。多卡运行时，EP 组各 rank 都会收到失败类别和出错 rank。
共享专家反向量化沿用 PanGu Native 的 CANN `SwigluBackwardGroupQuantWithDualAxis`
运算顺序，按本地 token 执行无分组索引的特化。启用 clamp 时使用该算子的 clamp 特化。

默认在同一个 kernel 内，每个 AIV0 完成本核路由任务后接着执行共享 QuantX。
共享 BMM1 等待所有 QuantX 任务和本地路由 GEMM 完成，AIV1 并行发送剩余 Combine。
可通过[共享专家调度](#共享专家调度)允许指定阶段提前使用本地计算队列的空档。
执行器恢复路由输出的 token 顺序并加权，随后与共享结果相加，返回一个 BF16 输出。
`MegaMoeNumericsOptions(shared_expert_add_order="routed_first")` 沿用路由加共享的顺序。
`"shared_first"` 将共享输出放在最后一次加法的左侧。
调用者在整个 EP 组内使用一致的共享配置和梯度参与方式。

#### MXFP8 反向梯度输出

在 Ascend950 上，可以通过 `MegaMoeTuningOptions(fuse_backward_epilogue=True)`
将输入梯度恢复到 token 顺序，并在启用共享专家时将两路输入梯度相加。输入梯度恢复由计算 AIV 执行。
整专家和 Token Wave 都可与选择性重算一起启用。Token Wave 在全部 Combine 传输和所需的共享 dX 完成后恢复输入梯度。

训练框架可额外传入 `weight_grad_buffers` 回调。每次反向时，回调接收当次的权重 root，
依次为路由专家 gate/up、down，再加启用时的共享专家 gate/up、down。回调返回
`(destinations, accumulate_mask, commit)`。每个目标 Tensor 应与其 root 同形、同设备且连续，
使用 FP32 且无需梯度。默认 BF16 partial dW 保留原有舍入，由 AIV 转换后写入目标，
位掩码逐项指定覆盖或累加，最低位对应第一个目标。启用 `partial_weight_grad_dtype="float32"`
时，GMM/BMM 直接覆盖写入当前 FP32 目标，位掩码须为零。该模式保留 FP32 写出精度。
反向提交后调用 `commit()` 将结果交给训练框架。框架负责在当前设备流上消费并管理目标缓冲的生命周期。

#### 单卡逐 bit 回放

在 Ascend950 上使用兼容的 CANN 9.2、PyTorch、TorchNPU 环境和 `cann_ops_nn` Torch 扩展，
在源码根目录构建并激活该版本的 native payload。该扩展提供 grouped dual-axis 量化和
SwiGLU 前后向双轴量化算子。4K SwiGLU 专项还使用 SwiGLU 行向量化。

```bash
source /path/to/cann/set_env.sh
bash hyper_multicore/build.sh --soc-list ascend950 --jobs 16
source build/native/payload/hyper_multicore/lib/set_env.bash
python -m tests.torch._test_mega_moe_pangu_mxfp8_bitwise --output shared-bitwise.json
python -m tests.torch._test_mega_moe_pangu_mxfp8_bitwise --case shared-swiglu --output shared-swiglu.json
python -m tests.torch._test_mega_moe_pangu_mxfp8_bitwise --case shared-streamk --output shared-streamk.json
```

- 默认 `pangu` 使用 4096 token、hidden 3584、中间维度 1280 和 FP32 partial dW，
  对照融合共享与全 Native 的训练输出和梯度。可通过 `--tokens` 和
  `--partial-weight-grad-dtype` 调整 token 数与梯度精度。
- `shared-swiglu` 使用 4096 token、hidden 7168、中间维度 2560 和 FP32 partial dW，
  逐 bit 检查无梯度前向、训练前向和各项梯度。以融合共享对比 MegaMoE 路由加 Native 共享的
  结果判定通过，同时输出与全 Native 的对照供定位。
- `shared-streamk` 使用 255 token、hidden 11008、路由中间维度 1280、共享中间维度 2048
  和 FP32 partial dW。以融合对拆分的逐 bit 一致性和 `up`、`da` 的 partial/归并任务为验收条件。

三个场景都支持 `--schedule` 和 `--lookahead`。这些回放覆盖单卡专家计算与梯度。

### 通信与诊断支持

A5 的 SHMEM 默认启用 `mte_udma`，BF16 和 MXFP8 的专家通信随之使用 UDMA。
如需强制使用 MTE，在各 rank 启动前设置 `HYPER_MULTICORE_SHMEM_DATA_ENGINE=mte`。
A2、A3 默认使用 MTE，显式请求 UDMA 时会在设备绑定时报错。
`push` / `pull` 独立选择分发方向。堆预算和日志也沿用
[SHMEM 配置](shmem.md#6-配置与日志)。

调度可选项见 [MegaMoeSchedulerOptions](#调度选项)。完整构建、回放及免编译部署见
[A5 构建指南](build.md#ascend950-megamoe-源码构建)。

两种后端均支持无梯度执行及输入、权重和路由概率的梯度计算；具体诊断能力与采集方式见[诊断指南](diagnostics.md)。

## 数值配置

### 模型数学与数值语义

激活算法及其私有参数通过 `MegaMoeExperts(activation=...)` 指定。`None` 默认选择
`SwiGLUParameters()`；参数对象不可变，算法由对象类型决定，不另设算法字符串。
两个参数类型均从 `hyper_multicore` 导入，定义位于 `modules/mega_moe/numerics.py`。

| 参数类型 / 字段 | 默认值 | 语义 |
| --- | --- | --- |
| `SwiGLUParameters.clamp_limit` | `None` | 不进行 clamp；提供时须为正、有限且转换为 FP32 后仍为有限正数。gate 分支只截上界，up 分支截到 `[-limit, limit]`。 |
| `SwiGLUParameters.clamp_after_silu` | `False` | 在 SiLU 前截 gate；`True` 在 SiLU 后、乘 up 前截 gate。仅在提供 clamp limit 时生效，必须为布尔值。 |
| `SiTUGLUParameters.beta` | 必填 | 有限正数，转换为 FP32 后仍为有限正数。 |
| `SiTUGLUParameters.linear_beta` | `0.0` | 有限数值；非正值关闭 up 分支 tanh，正值需转换为有效 FP32 正数。 |

SiTUGLU 使用 BF16，专家中间维度须为 16 的倍数。启用的 beta 及其倒数须落在 FP32 正常数范围内。

MXFP8 使用 CANN 9.2 SwiGLU GroupQuant 前反向。通过
`SwiGLUParameters(clamp_limit=7.0)` 启用 SiLU 前裁剪；SiLU 后裁剪限于 BF16，FC2 前概率加权两种精度均支持。

`MegaMoeNumericsOptions` 通过 `numerics_options=` 配置通用数值选项：

| 字段 | 默认值 | 语义 |
| --- | --- | --- |
| `partial_weight_grad_dtype` | `None` | `None` 和 `"native"` 使用 BF16 partial dW；`"float32"` 使用 FP32 partial dW。最终梯度按权重及梯度归并合同处理。 |
| `apply_probs_before_fc2` | `False` | 在 FC2 后加权；`True` 对 BF16 激活加权后送入 FC2，必须为布尔值。 |

```python
from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, SwiGLUParameters

experts = MegaMoeExperts(
    hidden_size=512, intermediate_size=128, num_experts=4, top_k=2,
    ep_group=ep_group,
    activation=SwiGLUParameters(clamp_limit=7.0, clamp_after_silu=True),
    numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
)
```

执行器通过只读 `activation` 属性返回激活参数，通过 `apply_probs_before_fc2` 查询概率位置。
改变语义应创建新的配置和执行器。clamp 已从 `MegaMoeNumericsOptions` 移至 `SwiGLUParameters`；
原 `swiglu_limit` / `clamp_after_silu` 模块属性改为读取 `activation.clamp_limit` / `activation.clamp_after_silu`。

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

`apply_probs_before_fc2=True` 保留两处 BF16 舍入：先将 SwiGLU 激活写为 BF16，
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

## 训练与资源管理

### 动态 token 与通信容量

执行器从实际 forward 输入维护容量，无需 token 上限或动态/静态模式开关。
初次绑定、生成新计划及扩容有额外成本；稳定容量和已缓存计划可复用。

默认使用 push 分发，接收容量初始及增长倍数均为 `1.25`，内部自动扩容，路由不丢 token。
通信模式、容量倍数和切分大小通过[公开实验性调优配置](#公开实验性调优配置)设置；省略 `tuning_options`
或传入默认的 `MegaMoeTuningOptions()` 使用相同的有效配置。

即使 token 数固定，热点也可能触发 push 接收区扩容。扩容可能集体重启同一 SHMEM root 的 runtime，
再恢复受管 workspace；外部专家参数不移动。
`HYPER_MULTICORE_SHMEM_HEAP_SIZE` 为每 rank 的 SHMEM 堆大小上限（字节数，须为 2 MiB 的整数倍）。
设置后 MegaMoE 按该大小建立固定堆。路由和新增资源仍可在堆内调整布局。若本次布局的最小容量超过上限，
执行器在申请或重建前报错，并报告所需字节数与配置值。未设置时，MegaMoE 根据实际布局选择堆大小并按需增长。
堆分配失败或无法安全重启时同样会报错。
容量策略和失败恢复见 [SHMEM runtime restart](shmem.md#runtime-restart)。

### 设备路由

能保证每次调用的各 EP rank 路由负载均衡时，可启用设备路由来避免稳态计数读回。
在构造 `MegaMoeExperts` 前设置：

```bash
export HYPER_MULTICORE_MEGAMOE_DEVICE_ROUTE=1
```

各 EP rank 须使用相同的设置，并在同一次调用中提供相同数量的输入 token。
接收空间按每 rank 的平均路由行数 `输入 token 数 × top_k` 向上对齐到 128 行分配，
最少 128 行。每个 rank 的实际接收量均须放入该空间，并受原生 INT32 元素偏移范围约束。
等长模式下，固定路由也需要满足这些条件。

MXFP8 索引 Push 可设置 `MegaMoeTuningOptions(device_route_token_bound=...)` 启用变长设备路由。
各 EP rank 配置同一个最大输入行数。接收空间按 `token bound × top_k` 向上对齐到 128 行预留，
每个目标 rank 的实际接收行数必须在这一空间内。设备使用现有 AllGather 的头部校验各源的实际行数和计数，
实际行数继续用于索引、量化、传输和恢复输出。例如 16K、CP4、Top-K 8 的均衡固定路由可配置 4096，
每个目标 rank 预留 32768 路由行。

该选项适用于 BF16 Pull、MXFP8 Pull 和 MXFP8 低精索引 Push。HotReplica 不支持设备路由。
不满足相应模式的行数约束、计数非法或接收量超出可用空间时，设备执行会报错并终止作业。
元数据超过设备可用空间时，调用会报错。
启用 MXFP8 共享专家时，有界 metadata 算子检查各 rank 的参与状态及权重和 tiling 错误标记，
正常路径不回读路由头。任一 rank 的准备失败会使本次设备执行报错并终止作业。
专家计数和偏移留在设备上，接收空间沿用上述固定上界。

环境开关为 `0` 且未配置 token 上限时，按实际接收量分配，也支持各 EP rank 输入长度不同的场景。

### 资源共享与关闭

**多层模型接入时，兼容且串行执行的 MoE 层需要在任意一层首次 forward 前显式调用
`MegaMoeExperts.share_execution_resources(...)`，以复用执行 workspace。** 资源共享不会自动按层合并；
未调用时各层独立持有执行资源，通信缓冲等 workspace 可能随层数累积。共享不改变各层参数、梯度和待反向激活的独立性。

下面是模型逐层替换完成后、首次 forward 前的共享调用片段，假设 `model` 中各层均为兼容的 MoE 层：

```python
MegaMoeExperts.share_execution_resources(layer.mlp.experts.executor for layer in model.layers)
```

单层独立执行无需调用此接口；混合 dense/MoE 层或配置不同的模型应只收集兼容的串行执行器，分组调用。
共享资源只允许串行提交；跨 stream 时调用方须建立输入 tensor 的依赖，不支持并发线程调用。
启用专家放置的资源共享与副本 bank 配置见 [HotReplica 内存与回退](hot_replica.md#内存与回退)。
共享组内的层必须具有相同的具体类型、规范化有效配置和权重布局；各 EP rank 对应层也须一致。
配置比较使用规范化后的字段值，不依赖 `MegaMoeNumericsOptions` 或 `MegaMoeTuningOptions`
的对象身份；省略配置与显式默认配置可以共享。
概率位置、clamp 位置和上限参与配置匹配，数值语义不同的层不能共享同一执行资源组。
支持 non-reentrant checkpoint 和 `retain_graph=True`。默认由运行时托管 workspace，无需显式
关闭。

GC 时机不一致或仍有反向图会延后回收；持续保持活模型/图引用仍会占用内存，heap 受显式预算或物理 HBM 容量约束。

#### 自动清理

调用 `dist.destroy_process_group()` 或所有 rank 正常退出时，会自动尝试回收资源（要求所有 rank 同序进入且无在途调用或待反向图）。
直接调用底层 HCCL/C++ 销毁接口前需先显式关闭。

#### 显式关闭与失败处理

需要提前释放时，可调用 `MegaMoeExperts.close()`，示例中的 `model.close()` 保持逐层关闭；
共享 workspace 在最后一个成员关闭时才释放，不释放普通模型参数。所有 SHMEM Root rank 须在无在途
调用及待反向图时同序关闭。关闭失败会保留句柄供安全条件下重试，部分关闭的模块不能再次执行。
只有所有 rank 均成功后才移除资源记录；对称内存部分释放状态不一致或原生 shutdown 失败须重启。
自动清理失败会阻止显式通信域销毁继续执行；进程退出时仅记录失败并继续框架退出流程，不能保证释放成功。

重新开启生命周期时，所有 rank 完成关闭后使用新的 `HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT`，
`HYPER_MULTICORE_SHMEM_HEAP_SIZE` 等堆配置在下一生命周期首次获取引用时重新生效。

## 执行调优

### 公开实验性调优配置

普通模型使用 `MegaMoeExperts` 的默认配置。需要调优时，从 `hyper_multicore.experimental`
显式导入 `MegaMoeTuningOptions`，仍使用同一个 `MegaMoeExperts` 入口。
配置对象是不可变的 frozen dataclass，包含以下字段：

| 参数 | 默认值 | 作用与约束 |
| --- | --- | --- |
| `dispatch_mode` | `"push"` | `"push"` 用 PUT 分发，`"pull"` 用 GET 分发；两者的 combine 均使用 PUT。 |
| `initial_capacity_factor` | `None`，Push 为 `1.25`，Pull 为 `1.0` | Push 的初始接收行数相对预留 source 路由行数的倍率，或 Pull 的初始 source token 预留倍率。 |
| `capacity_growth_factor` | `None`，实际为 `1.25` | 两种模式的 source token 及 Push 对称接收区的扩容倍率。`1.0` 按当次需求对齐扩容。 |
| `dispatch_split` | `128` | 正反向 dispatch 的通信分片行数，须为 `128` 的正整数倍。 |
| `combine_split` | `128` | 正反向 combine 的通信分片行数，须为 `128` 的正整数倍。 |
| `udma_dual_qp` | `None`（自动） | `ascend950` 且运行时为 UDMA、QP 数至少为 2 时开启；显式 `False` 关闭，显式 `True` 要求满足上述条件。MXFP8 双 QP 从原生适配器 ABI 7 开始支持。 |
| `pair_peer_puts` | `None`（跟随双 QP） | 对同一 FIFO owner 上就绪条件相同的两个 peer token PUT 先同时提交，再等待完成；可显式关闭，开启要求双 QP 生效。 |
| `compute_split` | `None` | `token_wave` 中的计算 Tile 行数。省略时用 256，显式值接受 256 或 512。其他调度要求 `None`。 |
| `shared_compute_split` | `None` | 共享专家的计算 Tile 行数。显式值为 64 的正整数倍，用于带共享专家的 `token_wave`。设置对应方向为共享全量优先时，使用受支持的 Dense 行块。 |
| `fuse_token_permute` | `False` | 显式开启 MXFP8 前向输入和反向输出梯度的索引 Dispatch。启用输入重算时，反向输入恢复也复用同一份索引。 |
| `fuse_token_unpermute` | `False` | 显式开启 MXFP8 前向输出在 MegaMoE kernel 内的 token 顺序还原。 |
| `forward_dispatch_dtype` | `"bf16"` | 前向输入 Dispatch 的载荷精度。`"mxfp8"` 要求 `ascend950` 的 MXFP8、UDMA、索引 Dispatch 和输入重算。支持 Pull 和 Push。 |
| `scheduler` | `None` | 可选 `MegaMoeSchedulerOptions`，保留硬件适用的默认调度。 |
| `expert_placement` | `None` | 可选 [HotReplicaPlanner](hot_replica.md#hotreplicaplanner) 或自定义 `BasePlanner`，省略时使用原属路由。 |
| `replica_bank` | `"shared"` | `"shared"` 串行共用兼容副本 bank；`"dedicated"` 预留独占 bank，须同时设置 `expert_placement`。 |

Push 初次绑定预留 128 个 source token，初始接收行数按
`ceil(min(initial_capacity_factor, EP) × 128 × top_k)` 向上对齐到 128 行，`EP` 为 `ep_group` 的成员数。
Pull 用 `initial_capacity_factor` 计算初始 source token 预留量，按 128 个 token 对齐并受描述符容量限制。
后续按 `capacity_growth_factor` 扩容。两种倍率均须为至少 1.0 的有限数。
显式 heap 预算不足时，运行时尝试满足本次最小需求，仍不足则报错。

```python
import torch.distributed as dist
from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import MegaMoeTuningOptions

experts = MegaMoeExperts(
    hidden_size=512, intermediate_size=128, num_experts=4, top_k=2,
    ep_group=dist.group.WORLD,
    tuning_options=MegaMoeTuningOptions(
        dispatch_mode="pull", dispatch_split=128, combine_split=128,
    ),
)
```

执行器在构造时绑定配置，改变执行策略应创建新的配置和执行器。
同一个 EP 组的对应层必须使用一致的有效配置，同一个 workspace 不能切换通信模式。
参数、checkpoint 与优化器状态由外层模型管理，接入方式见
[Checkpoint 与参数归属](../examples/README.md#checkpoint与参数归属)。

### 正反向 Permute 与索引 Dispatch

两个融合开关默认关闭，可在 `ascend950` 的 MXFP8 UDMA 路径上独立开启。两者都要求 FC2 前加权，并使用 Pull 或 `forward_dispatch_dtype="mxfp8"` 的索引 Push。
`fuse_token_permute=True` 还要求启用[设备路由](#设备路由)。缺少所需配置时构造会报错。
若实际后端或 SHMEM 引擎不支持已开启的融合，资源绑定会报错。整专家和 `token_wave` 均可组合两个开关。
Token Wave 沿用原通信分片。Pull 在接收端发布 Tile 就绪，索引 Push 的 MetaData 生成目标专家的行起点和 Tile 起点。
索引记录随路由容量分配。MetaData 将逻辑分组分配给已有 AIV，较大的路由表在核内分轮排序。
Dispatch 沿用配置的通信分片。索引 Dispatch 在 task 内按每批最多 128 条路由搬运，以满足 UDMA gather 的入口上限。
整专家在 task 的所有批次完成后触发完成事件。Token Wave 在每批数据写入完成后通知对应的 Tile。实际 token 数可以小于对齐的计算计划，
冷启动和扩容调用同样使用索引 Dispatch。设备路由的实际接收量须落在预留容量内。
元数据暂存须适配设备 UB，原生元素偏移须处于 INT32 范围。

Pull 需要反向且本轮前向使用索引 Dispatch 时，前向为每条接收行保存源端 token 行号（`int32`）和路由概率（FP32）。
反向按行号拉取输出梯度 `dY`，并在接收端恢复对应的路由概率。配置 `MegaMoeRecomputeOptions(permute=True)` 时，恢复原始输入 `X`
也使用同一份行号表。关闭输入重算时，反向使用前向保存的量化 `X`，`dY` 仍走索引 Dispatch。
前向走外部 Permute 时，反向 `dY` 和启用的 `X` 重算也沿用普通路径。

Pull 反向在同一对称源缓冲区的首段暂存 `dY`，需要重算时在次段暂存 `X`。段间距为本轮对齐后的计划行数，
每段只复制实际 token。输入重算开关只改变 `X` 的使用方式，两个配置采用相同的源区容量。
Top-K ≥ 2 复用已有的 `workspace token 容量 × top_k` 行。Top-1 预留 `2 × workspace token 容量` 行。
同一个执行资源组共用源区，每次待反向调用独立保留行号和概率。见[资源共享与关闭](#资源共享与关闭)。
显式设置 SHMEM Heap 上限时，预算须覆盖索引记录和 Top-1 源区预留。默认使用普通重排。

启用 Pull 索引 Dispatch 时，设备 MetaData 生成专家内稳定行序、逆映射和按 peer 划分的索引暂存布局。
每个 AIV1 在首个有效远端 Dispatch 前预取自己负责的全部非空 peer 的索引和路由权重，本轮前向继续复用。
同一批的索引 GET 先提交再逐 peer 等待，完成后按原队列执行 Dispatch，各分片沿用原有完成事件。
Profiler 在每个执行远端读取的 AIV1 上显示一次 `Dispatch_IndexPrefetch`，沿用触发该预取的 Dispatch 任务 ID。
`Dispatch_IndexPrefetch` 的耗时包含索引 GET 和之前的准备，准备耗时可在 `prefix_duration_us` 字段中查看。

### 共享专家单轴量化

在融合 MXFP8 共享专家中，可用 `MegaMoeTuningOptions(shared_single_axis=True)` 按消费者拆分行列量化，默认关闭。
此选项适用于 Push 和 Pull，复用现有 `shared_activation` 和 `shared_full` 的重算行为。

| 共享重计算 | 前向 X | 前向 SwiGLU | 反向 |
| --- | --- | --- | --- |
| 关闭 | 入口行量化，AIV0 单独做列量化并保存 | 双轴量化并保存列结果 | 直接消费保存的 X 和激活列结果 |
| 选择重计算 | 入口行量化，AIV0 单独做列量化并保存 | 行量化，保存 FC1 输出 | 从 FC1 输出恢复激活列表示 |
| 全量重计算 | 行量化，保存原始 X | 行量化 | X 双轴量化，行表示供 FC1 重算，列表示供 dW1。随后只恢复激活列表示 |

入口行表示就绪后，共享 BMM1 可以启动。共享 BMM2 等待共享 SwiGLU 的行表示。
需要保存 `X_col` 时，列量化等待共享 SwiGLU，若共享 BMM2 使用 Stream-K 则等待其 Vector 归并。
前向优先调度终点为 `down` 时，列量化进入共享候选队列。其他配置下列量化留在 AIV0 队尾。
前向推理只生成 X 和激活的行表示。共享梯度的 `dY` 和 `dU` 继续做双轴量化。

### MXFP8 Dispatch

在已启用设备路由的 `ascend950` UDMA 环境中，整专家和 Token Wave 均可配置 MXFP8 前向通信。
低精通信要求 FC2 前加权、输入重算和 Permute 融合。通过 `dispatch_mode` 选择 Pull 或 Push。

```python
numerics_options = MegaMoeNumericsOptions(apply_probs_before_fc2=True)
recompute_options = MegaMoeRecomputeOptions(permute=True)
tuning_options = MegaMoeTuningOptions(
    dispatch_mode="pull",
    fuse_token_permute=True,
    forward_dispatch_dtype="mxfp8",
    backward_dispatch_dtype="mxfp8",
)
```

源 rank 对原始输入做一次行量化，Dispatch 搬运 E4M3FN 数据及每 32 个元素对应的 E8M0 scale。
接收端 GMM1 直接消费这两份数据。Combine 和反向输入重算使用 BF16 载荷，
反向输入重算随后生成权重梯度所需的列量化数据。激活重算、前向 Unpermute 和反向 epilogue 可分别配置。
`MegaMoeTuningOptions.backward_dispatch_dtype` 默认为 `"bf16"`。设置 `"mxfp8"` 需要同时启用上述正向低精 Dispatch 和 FC2 前加权，
支持 Push 和 Pull。Dispatch 搬运行量化的 `dY`，路由 `dA` 直接读取行表示。
`RequantizeDyCol` 在 UB 中反量化并列量化，供路由 `dW2` 使用，因此 `dW2` 可能与 BF16 Dispatch 有数值差异。
共享专家继续读取原始 `dY`，输入重算和 `dX` Combine 沿用 BF16 通信。

使用 `dispatch_mode="push"` 时，跨 rank 的 Ready 由首个通信 AIV 发起，其余通信 AIV 并行执行
`QuantXRow`。索引 PUT 同时等待接收区 Ready 和本 rank 的行量化完成。设备 MetaData 生成稳定排序的行号与路由概率，
发送端直接读取这份本地记录，合并连续地址段，沿用 Dispatch 的双 QP 分流。每个分片在数据、scale 和概率写入完成后才通知接收端。
反向复用前向保留在发送端的记录，输入重算的 `X` 沿用 BF16 PUT。
独立的 `X` 对称接收区随工作区复用，容量为实际分配的接收行数 × `hidden_size` × 2 字节，
并和 `dY` 接收区同时存活。显式配置 SHMEM Heap 上限时须计入这段空间。

低精 Dispatch 在 Push 和 Pull 下都按片批量传输远端 scale。EP1 只执行本地搬运，无需打包。
Push 在原分片内由发送核按索引压紧 scale。
Pull 在源端量化时按稳定路由槽位保存 scale，由接收端直接读取该分片的连续区间。
Pull 的压紧区复用对称源缓冲区，位于两段 token-major 数据之后，
容量为计划 token 数 × `top_k` × `hidden_size / 32` 字节。源 rank 发布 Ready 时行量化和 scale 压紧都已完成。

### 前向 Unpermute

可用 `MegaMoeTuningOptions(dispatch_mode="pull", fuse_token_unpermute=True)` 启用前向还原。
它可使用普通路由或设备路由生成的逆映射，`top_k` 取值范围为 `1..512`。
写回本 rank 的 Combine 分片全部就绪后，AIV 在同一个 kernel 内运行 Ascend950 上
`aclnnMoeTokenPermuteGrad` 选用的 `MoeInitRoutingV2Grad` 完整计算阶段，
沿用其 tiling 选择、Top-K 累加顺序和 BF16 舍入。该阶段省去一次独立下发，且不占用任务队列。
MegaMoE profiler 将该阶段显示为 `TokenUnpermute`，CANN profiler 将耗时计入
`HyperMegaMoeMxfp8`。Token Wave 复用本 rank 的 Combine 完成事件，task 和 wave 两种粒度均可采集
`TokenUnpermute`。反向输入梯度的还原仍由 `fuse_backward_epilogue` 控制。

### UDMA 双 QP 与成对 PUT

在 `ascend950` 上，新构建的 SHMEM 默认使用 `mte_udma` 和 2 个 QP，MegaMoE 自动开启双 QP 与成对 PUT。
其他硬件、MTE 路径或显式配置单 QP 时，自动模式保持单 QP、独立 PUT。
按[构建指南](build.md)重建原生制品以使用当前默认值。
也可以在所有 rank 首次初始化 SHMEM 前显式设置：

```bash
export HYPER_MULTICORE_SHMEM_DATA_ENGINE=mte_udma
export HYPER_MULTICORE_SHMEM_UDMA_QP_NUM=2
```

```python
from hyper_multicore.experimental import MegaMoeTuningOptions

# 默认不需要传 tuning_options；对照实验可显式关闭两项优化。
tuning = MegaMoeTuningOptions(udma_dual_qp=False, pair_peer_puts=False)
# 构造 MegaMoeExperts 时传入 tuning_options=tuning。
```

双 QP 路径在前向、重计算和反向中对远端 token GET/PUT 使用 QP0、QP1，按约 3:1 分配字节，
分界向上对齐到 512 字节并截断到实际长度；短消息可能只使用 QP0。
索引 Dispatch 将这一分界对齐到最近的连续地址段边界。整个批次只有一个连续段时，直接用 QP0 读取。
成对 PUT 只合并同一个 FIFO owner 中、就绪条件相同且 tile 相同的两个不同 peer，
两份数据全部完成后，各原始任务仍在自己的位置发布原来的完成计数，包括空片和尾片。
它不会改变专家路由、计算任务或依赖阈值，也不会将多个 peer 交给不同 worker 共同操作。

携带概率或概率梯度的 PUT、运行时行分片以及无法配对的任务保留独立传输，
双 QP 开关仍作用于其 token 数据；附加标量在发布完成计数前按原路径完成。
自动模式以实际运行时配置为准；显式要求双 QP 但运行时不满足时会报错。
调整 QP 数需要重新初始化 SHMEM。此处默认值不改变 dispatch 模式、分块、设备侧路由或共享专家配置。
不同消息大小和拓扑的收益须实测，开启双 QP 不保证加速。

### 调度选项

`MegaMoeSchedulerOptions` 从 `hyper_multicore.experimental` 导入，通过
`MegaMoeTuningOptions(scheduler=...)` 为单个 `MegaMoeExperts` 实例配置。
省略 `scheduler` 或传入空对象都使用设备和精度对应的默认策略。
各 EP rank 上同一层的配置须一致。

| 参数 | 可选值 | BF16 · A2 / A3 | BF16 / MXFP8 · A5 |
| --- | --- | --- | --- |
| `policy` | `None`（默认）、`"two_expert_pipeline"`、`"builder_order"`、`"token_wave"` | 用 `None`，由 lowering 选择队列。指定策略名会报错。 | `None` 等同 `"two_expert_pipeline"`，交错相邻专家的数学阶段。`"builder_order"` 按 Host 计划的阶段顺序遍历数学任务。`"token_wave"` 启用 MXFP8 行块流水。 |
| `queue_ready_lookahead` | `None`（默认）、整数 `0`、`1`、`8` | compact 的窗口只作用于 Vector 队列，`None` 保留默认 `256`，Cube 始终 FIFO。dense 使用 FIFO，接受 `None` 或 `0`。 | 默认等同 `0`。窗口作用于 Cube 和数学 Vector 的主队列。MXFP8 插空候选独立于窗口，通信 Vector 始终 FIFO。 |
| `batch_experts` | `None`（默认）、`False`、`True` | `None` 等同 `False`。`True` 将每个 GMM 阶段的逐专家描述符合并为批处理，取消逐专家流水重排。dense 与 compact 均可用，compact 保留 Vector 就绪扫描。[融合副本](hot_replica.md#与-megamoe-配置的关系)使用逐专家任务，以便独立预取各投影的权重。 | 接受 `None` 或 `False`。`True` 会报错。 |
| `nominal_schedule` | `None`（默认）、`False`、`True` | `None` 等同 `False`。`True` 按名义均分行数限制 compact 的 lane 数，并跳过描述符压缩倍率门槛。要求 Push、`intermediate_size < 2048` 且 lowering 为 `"auto"` 或 `"compact"`。 | 接受 `None` 或 `False`。`True` 会报错。 |
| `lowering` | `"auto"`（默认）、`"dense"`、`"compact"` | `"dense"` 保留固定分片。`"auto"` 在 Push、`intermediate_size < 2048` 且预计描述符数至少压缩四倍时选 compact，否则用 dense。显式 `"compact"` 要求满足这些条件，`nominal_schedule=True` 时免于倍率判定。 | `"auto"` 与 `"dense"` 都使用逐专家 dense。`"compact"` 会报错。 |
| `prioritize_shared` | `None`（默认），或从 `"forward"` / `"backward"` 到阶段名的映射 | 使用默认值或空映射。 | 启用 MXFP8 共享专家时，可按[共享专家阶段](#共享专家调度)配置各方向的优先调度终点。 |
| `prioritize_routed` | `True`（默认）、`False` | 使用 `True`。 | [反向路由优化](#反向路由调度)用于 MXFP8 Pull 或低精索引 Push 的输入重算。整专家使用窗口 `8`，Token Wave 使用设备就绪窗口。配置 `False` 可关闭。 |
| `input_replay_quant` | `"deferred"`（默认）、`"first_expert"` | 使用默认值。 | `"first_expert"` 将首个本地专家的输入列量化插入其 SwiGLU 梯度量化之后，为 dW1 提前供数。要求整专家 MXFP8 输入重算、`prioritize_routed=True` 和窗口 `8`；Token Wave 不支持。 |
| `gradient_borrow_experts` | `0`（默认）、`4` | 先使用默认值，再按实际负载对照。 | `4` 将最后四个本地专家的一半既有 SwiGLU 梯度分区移到通信 Vector 组。要求 ascend950、32 Cube 核、EP32/EP64、至少四个本地专家、整专家 MXFP8 输入重算、路由优先和窗口 `8`。任务边界优先执行已就绪梯度；传输 owner、FIFO 顺序、数值及事件信用不变。 |

`0` 按队首顺序执行，`1` 通过就绪检查只看队首，`8` 在当前 worker 的前 8 个槽中取最靠前的就绪任务。
`input_replay_quant="first_expert"` 在数学 Vector 的主队列插入两个首专家列量化任务，并将该主队列的扫描范围扩大到完整队列，
避免等待输入恢复的任务挡住后续梯度生产者。反向使用 BF16 Push 时，其余专家的输入列量化可以在对应通信 worker 完成
`dY Dispatch` 和 `X replay Dispatch` 后插入 Combine 的空档。队首已就绪的通信任务始终优先，传输 owner 和 FIFO 顺序保持原配置。
该选项为每实例显式调优参数，不按池子自动选择；EP64 的性能收益需按实际输入与部署环境复核。

窗口按单个 worker 队列中的任务槽计数，参与执行的 AIV 核数由设备规格和任务放置决定。
A2、A3 的 Compact Vector 窗口内部默认值为 `256`，通过 `None` 选择。
Compact 使用持久 lane 遍历运行时有效分片，nominal_schedule 调整参与分片的 lane 数，所有有效行仍会处理。

三项任务粒度优化的作用如下：

- **Compact（紧凑调度）**：将通信和激活任务的固定分片描述符压缩为有限数量的持久 lane，
  由设备循环处理运行时有效分片。减少任务描述符、队列遍历和依赖管理开销，不减少有效计算量。
- **Nominal（标称负载调度）**：在 Compact 基础上按均分行数估计限制 lane 数，并免除四倍压缩倍率门槛。
  实际 token 数仍由路由决定，所有有效行仍会处理；负载不均时可能限制热点专家的并行度。
- **专家批处理（Expert Batching）**：同一 GMM 阶段只保留每个 Cube lane 的批处理任务，
  依次处理多个专家，并相应调整依赖事件计数。各专家权重不变，减少调度开销，
  但取消逐专家流水重排，可能降低通算和 Cube/Vector 重叠程度。可与 Compact、Nominal 组合使用。

三项配置仅适用于 A2、A3 的 BF16 路径，可结合实际负载测试选择；Compact 与 Nominal 还受上表所列 Push、
中间维度及 lowering 条件约束。

例如，在 A5 上为 BF16 或 MXFP8 使用同一个调度配置：

```python
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions

tuning = MegaMoeTuningOptions(
    dispatch_mode="pull",
    scheduler=MegaMoeSchedulerOptions(policy="builder_order", queue_ready_lookahead=8),
)
# 构造 MegaMoeExperts 时传入 tuning_options=tuning。
```

对于 Ascend 950 的路由专家 MXFP8 路径，可以显式开启正反向 Token Wave。
该策略使用当前构建的原生 MXFP8 适配器，支持 UDMA Pull 和索引 MXFP8 Push，按 EP 拓扑和设备可用 AIC 数建表。
`hidden_size` 和 `intermediate_size` 须按 64 对齐。GMM 的 N 向基本块为 256 列，
行块的逻辑 N 块多于物理 AIC 数时，由同一个 AIC 顺次执行多个 N 块。
通信分片沿用 MegaMoE 的通用规则。调度的 `lowering` 用 `"auto"`，
`queue_ready_lookahead` 用 `None`。同一 EP 组使用相同的有效策略和分片配置。
Token Wave 支持 FC2 前后路由概率加权，以及路由专家的 `recompute_options.permute` 和
`recompute_options.activation`。激活恢复以专家为单位，为 `dW2` 补充列量化数据。
FC2 前加权时，Dispatch 同时传输 token 和概率。反向激活恢复等待对应专家的概率到齐，
恢复的未加权激活供该专家的 SwiGLU 梯度使用。Combine 同步返回输入梯度和概率梯度。
开启融合 Permute 或 `prioritize_routed=True` 时，输入重算在反向主 kernel 内执行。BF16 Pull 在 dY Tile 量化后复用接收区取回输入，
使用复用源区时，Combine 还等待该专家的恢复 GET 完成。索引 Push 顺次发送 dY 和 X，X 使用独立接收区。
输入列量化以专家为单位，只为 `dW1` 供数。每个 AIV1 完成自己的发送或恢复读取后进入 Combine 队列。
该策略按单个 PUT 的 Tile 就绪情况提交，
默认关闭 `pair_peer_puts`，显式开启会被拒绝。双 QP 仍可使用。

共享专家可独立设置 `shared_compute_split=512`，并通过 `prioritize_shared={"forward": "down", "backward": "dx"}`
启用两方向的共享 Tile 编排。该选项可与 `shared_single_axis=True` 同时开启。共享单轴训练所需的 X 列表示仍做整段量化，
共享权重梯度沿用整段归约。若当前方向使用的 Dense 行块无法生成，或行块事件超出已分配容量，该方向使用整段共享任务。


```python
tuning = MegaMoeTuningOptions(
    dispatch_mode="pull",
    dispatch_split=128,
    combine_split=128,
    compute_split=256,
    scheduler=MegaMoeSchedulerOptions(policy="token_wave"),
)
```

使用索引 MXFP8 Push 时，将 `dispatch_mode` 设为 `"push"`，启用 `fuse_token_permute` 并将
`forward_dispatch_dtype` 设为 `"mxfp8"`。前向 Dispatch 发送 MXFP8 X 和 scale。
在 FC2 前加权时再将 `backward_dispatch_dtype` 设为 `"mxfp8"`，可发送行量化后的 dY 和 scale。
Tile 的 dY、scale 和概率到齐后即可启动 dA。dW2 等同一专家的 dY 列重量化和激活恢复完成，
输入重放继续发送 BF16 X。

512 行计算 Tile 由最多两个 256 行 Cube M 块执行。短尾按实际行数执行，
反向输入梯度按 Tile 回传，权重梯度仍按专家归约。稀疏采集见[诊断指南](diagnostics.md#采集配置)。
运行时用实际路由生成 Tile。默认路由允许同一 EP 组内输入长度不同，以及连续调用间的长度变化。
启用[设备路由](#设备路由)时，同次调用的各 rank 输入仍须等长。
多个远端 peer 可以复用同一个 AIV1 owner，并在该 owner 上按 FIFO 执行。
Token Wave 的 Combine 按单片的 Tile 就绪条件提交。
共享专家沿用 Dense BMM。省略 `prioritize_shared` 时，首个共享 Cube 阶段等待本 Cube 的路由工作和共享量化完成。
设置阶段终点后，AIV0 在等待路由量化时可以执行已就绪的共享候选。正向 AIC 先执行首个路由 Wave，
之后可在等待下一批路由数据时执行就绪的共享候选。反向终点为 `dx` 且共享反向全部使用普通 Dense BMM 时，
共享 `da` 和 `dx` 可以在路由行 Wave 未就绪时提前执行，共享 `dw2` 和 `dw1` 接在本核路由工作之后。AIV1 独立推进路由通信。

在 A2、A3 上明确要求 BF16 Push 使用 compact 批处理和 8 槽 Vector 扫描：

```python
tuning = MegaMoeTuningOptions(
    scheduler=MegaMoeSchedulerOptions(
        lowering="compact",
        nominal_schedule=True,
        batch_experts=True,
        queue_ready_lookahead=8,
    ),
)
```

构造阶段校验参数类型和值，并拒绝 MXFP8 的 compact、nominal 和 batching 请求。
设备绑定及构图阶段校验架构和实际分桶。显式请求 compact 或非零 Vector 窗口时，
若某个分桶只能使用 dense，会报错。A2、A3 使用策略名也会在构图时报错。
A5 的 `builder_order`、`two_expert_pipeline` 和数学窗口适用于 MTE 与 UDMA。

MXFP8 路由反向在相应 `dX` 写回后发起 Combine。`dW2`、`dW1` 按整专家归约并纳入反向完成条件。
`builder_order` 逐阶段遍历本 rank 的专家，`two_expert_pipeline` 交错下一专家的 `dA` 和上一专家的 `dX`。
逐专家调度默认将权重梯度排在本 rank 的路由 `dX` 之后。开启 `prioritize_routed` 后，Cube 在主窗口内没有就绪任务时可选择输入就绪的权重梯度。
`token_wave` 在设备就绪窗口里优先选择 `dA`、`dX` Wave。等待下一条 Wave 时，其他 Cube 核可执行已有完整输入的本核权重梯度。
发布的整专家任务补齐其余核，每核只执行对应切片一次。前向优先发布开头两条就绪的 `Up` Wave，
准备进入最后一个非空专家的 `Up` 时，优先发布已就绪的 `Down` 以尽早启动剩余 Combine。

在 `ascend950` 上，MegaMoE 的 Push 和 Pull 使用相同的默认依赖轮询间隔，Cube 为 10 微秒、Vector 为
30 微秒，适用于 EP 入口就绪等待及未指定任务级间隔的依赖等待。

#### 共享专家调度

在 `ascend950` 上，给启用 `shared_intermediate_size` 的 MXFP8 `MegaMoeExperts` 实例
传入 `prioritize_shared`，即可分别指定前向和反向最后一个允许提前调度的共享专家阶段。
相应方向从入口到指定阶段（含该阶段）的任务可参与提前调度。配置在构造时读取，各 EP rank 应使用一致的配置。

以下窗口和 rank 级尾部汇合规则适用于整专家策略。Token Wave 使用本核的路由工作进度和共享阶段自己的就绪事件。
启用共享前向 Tile 时，Cube 在等待首条路由 Wave 时也可执行已满足依赖的共享优先任务。

- 省略某个方向，该方向的所有阶段使用尾部调度。省略整个字段、传入 `None` 或空映射时，两个方向
  都使用尾部调度。默认窗口及显式窗口 `0/1` 下，尾部阶段排在本核路由任务及前序共享任务之后，
  并等待共享数据依赖。首个采用尾部调度的共享 Cube 阶段还要等待本 rank 全部路由 Cube 任务完成。
- worker 依次检查主窗口、候选窗口和共享候选队首。候选任务依然等待各自的数据依赖。
- 窗口 `8` 使用逐专家事件汇合。首个采用尾部调度的阶段同时等待共享数据依赖和本 rank 的路由
  完成事件。前向等待 `down`，反向默认等待 `dx`。开启 `prioritize_routed` 后，反向还要等待路由
  `dw1`、`dw2`。AIV1 独立推进 Combine。

阶段名沿用 MegaMoE 内部命名。表中顺序用于确定各方向的候选前缀。

| 方向 | 阶段名 | 计算 |
| --- | --- | --- |
| 前向 | `quant_x` | 量化本地输入 `X` |
| 前向 | `up` | Gate/Up 投影 |
| 前向 | `swiglu_quant` | SwiGLU 与激活量化 |
| 前向 | `down` | Down 投影 |
| 反向 | `quant_dy` | 量化本地输出梯度 `dY` |
| 反向 | `dw2` | 计算 Down 权重梯度 |
| 反向 | `da` | 计算 Down 的输入梯度 |
| 反向 | `swiglu_grad_quant` | SwiGLU 反向与量化 |
| 反向 | `dw1` | 计算 Gate/Up 权重梯度 |
| 反向 | `dx` | 计算共享专家的输入梯度 |

例如，允许前向前两阶段和反向前三阶段参与优先调度。

```python
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions

tuning = MegaMoeTuningOptions(
    scheduler=MegaMoeSchedulerOptions(
        prioritize_shared={"forward": "up", "backward": "da"},
    ),
)
# 构造 MXFP8 MegaMoeExperts 时传入 tuning_options=tuning 和 shared_intermediate_size。
```

上例的前向候选为 `quant_x`、`up`，反向候选为 `quant_dy`、`dw2`、`da`。其余阶段采用尾部调度。
默认窗口及 `0/1` 下，`swiglu_quant` 排在本核路由 Vector 队列之后并等待共享 `up`，
共享 `down` 等待 `swiglu_quant` 和本 rank 的路由 Cube 汇合。反向的 `swiglu_grad_quant`
排在本核路由 Vector 队列之后并等待共享 `da`。之后的首个尾部 Cube 任务等待该量化与本 rank 的
路由 Cube 汇合。指定 `{"forward": "down", "backward": "dx"}` 可让所有共享阶段成为候选。

反向的 `da` 或 `dx` 命中 Stream-K 时，如果对应的 `dw2` 或 `dw1` 是普通 Cube BMM，
且两阶段同属候选队列或同属尾部调度，Cube 先计算输入梯度的 partial。全部 partial 完成后，
Cube 的权重梯度和 AIV0 的归并可以并行。候选前缀切在这两个阶段之间，或权重梯度也命中
Stream-K 时，这一组仍先执行权重梯度。
在 Token Wave 中，同组的输入梯度与权重梯度都在优先范围且均使用普通 Dense BMM 时，
共享 `da` 和 `dw2` 分别等待 dY 量化，共享 `dx` 和 `dw1` 分别等待 SwiGLU 梯度量化。
共享 `da` 可以先为 SwiGLU 梯度量化供数，共享 `dx` 可以先为融合输出恢复供数。

整专家策略下，所有受支持的 `queue_ready_lookahead` 值都可以与 `prioritize_shared` 一起使用。
存在共享候选时，`None`、`0` 或 `1` 只检查主队列队首，`8` 检查当前前 8 个槽。路由优先级以
检查范围内的就绪任务为准。窄窗口下，即使后面的路由任务已经就绪，worker 也可能先选中共享候选。
**窗口只检查队首时，建议省略 `prioritize_shared`，尤其是需要保证路由任务及时为 Combine 供数的场景。**

同时启用 `prioritize_routed` 时，候选窗口可以包含为 AIV0 提前供数的共享 Cube 任务。两项配置可独立使用。
哪些共享任务可参与仍由 `prioritize_shared` 的阶段前缀决定。

共享任务一旦启动，会占用该计算核直至完成。此后就绪的路由任务仍需等待，即使使用较宽的窗口也会
出现这种情况。Dispatch 和 Combine 由 AIV1 按 FIFO 推进，路由计算延后可能推迟依赖其输出的 Combine
启动或收尾。窗口大小和候选阶段的收益取决于路由分布、共享计算耗时及通信进度。按实际负载比较整层耗时
和末条有效远端 Combine 的完成时刻，再选择配置。

整专家策略各段都未就绪时，计算 worker 每隔约 10 微秒重查，可能错过更短的空档。路由持续有就绪任务时，共享候选
可能等到路由段结束。非空映射要求启用共享专家。方向键错误或阶段名不属于该方向时，
构造 `MegaMoeExperts` 会报 `ValueError`。
实际生成共享候选的配置要求 native 产物支持相应的 worker 队列布局。两类候选同时存在时使用布局 5。

### 反向路由调度

在 `ascend950` 的 MXFP8 逐专家调度中，`prioritize_routed` 默认允许反向路由优化。
实际生效需要同时使用 Pull 或低精索引 Push、输入重算（`permute=True`）和窗口 `8`，覆盖仅输入重算与双项重算。
各 EP rank 使用相同配置。

```python
tuning = MegaMoeTuningOptions(
    dispatch_mode="pull",
    scheduler=MegaMoeSchedulerOptions(queue_ready_lookahead=8),
)
recompute = MegaMoeRecomputeOptions(permute=True)
```

其他组合按关闭路径编排。需要在符合生效条件的场景中关闭优化时，设置 `prioritize_routed=False`。
关闭时，窗口仍用于主队列扫描，路由权重梯度等待本 rank 的路由 `dX` 完成。
开启后，Cube 先检查主窗口内的 `dA/dX`，再用就绪的路由 `dW1/dW2` 填空。Pull 输入重算时，
AIV0 还可以用输入恢复量化填空，Combine 等待路由 `dX` 和对应的恢复 GET 完成。索引 Push 使用独立的输入重算接收区，Combine 只等待路由 `dX`。路由候选阶段由内部编排决定。
开启融合反向收尾时，BF16 partial 路由权重梯度在本 rank 的路由 Cube 汇合后回写。

仅启用路由激活重算（`MegaMoeRecomputeOptions(activation=True, permute=False)`）时，路由优先可能增加整步耗时，
因此该组合按关闭路径编排。

`prioritize_shared` 可以同时设置，也可以省略。两项配置同时启用且主窗口无就绪任务时，已就绪的共享 Cube
任务如果直接为候选范围内的共享 AIV0 任务供数，可以先于路由权重梯度执行。例如，共享 `dA` 可先产出
SwiGLU 梯度量化所需的输入，再让路由 `dW1/dW2` 与 AIV0 量化重叠。其余共享 Cube 候选按队首推进。
Pull 输入恢复量化在 AIV0 上优先于共享候选。

融合反向收尾直接写 FP32 权重梯度、且共享专家优先阶段到达 `dx` 时，主窗口没有就绪的路由
`dA/dX`，Cube 可优先执行就绪的共享 `dX`，然后再选路由权重梯度。最终 token 梯度归并
等待共享 `dX` 和 Combine 接收完成，可与路由权重梯度重叠。
Token Wave 的 AIV0 完成本核路由量化后，可以在排空 FIX 队列期间按同样的事件条件执行融合梯度恢复。
共享任务按原来的队列推进，退出前仍会完成本核的 FIX 排空。
同时开启反向低精通信与激活重算时，每个 AIV0 在本核完成相应专家的激活恢复后优先补齐 dY 列量化，以便尽早形成 `dW2` 就绪事件。
行梯度量化优先于下一项整专家恢复，空档还可以推进输入重算列量化和共享候选，`dW1` 仍等待整专家的输入与梯度。

## 模型接入

`MegaMoeExperts` 不创建或转换专家参数。已有模型应在参数持有模块的 forward 内传入当前本地专家权重；
若 gate/up 分开保存，模型侧需按正确顺序合并或调整参数布局，并处理对应的 checkpoint 与优化器状态。
应在模块替换后创建优化器；完整接入及 checkpoint 处理见[模型接入指南](../examples/README.md)。

### 接入 PyTorch FX 联合图

使用捕获 PyTorch FX 前反向联合图的训练框架时，由模型的专家模块或框架适配层在前向中显式调用 `experts.forward_fx(...)`。训练脚本照常调用外层模型或启动训练。下面是路由专家模块中的调用示例。

```python
# 在路由专家模块的 forward 中，self.experts 是预先创建的 MegaMoeExperts。
return self.experts.forward_fx(
    hidden_states,
    topk_ids,
    topk_weights,
    expert_weights=(self.gate_up_weight, self.down_weight),
)
```

当前仅支持 BF16。创建执行器时选择 BF16 push，设置 `MegaMoeNumericsOptions(apply_probs_before_fc2=True)`，
并关闭专家放置。每次调用传入当前 EP rank 的本地权重，布局沿用[输入与权重](#输入与权重)的约定。
前向算子将激活和路由状态交给图中的反向算子，调用方仍只接收模型输出。同一执行器必须在捕获和回放期间保持存活，关闭前须完成所有前向和反向。FX 回放在运行时提交 native kernel。

## MXFP8 概率迁移与选择性重算

`MegaMoeNumericsOptions(apply_probs_before_fc2=True)` 将路由概率随 Dispatch 发送到专家侧，
在 SwiGLU 的 BF16 结果上乘以 FP32 概率，再进行双轴 MXFP8 量化。FC2 后按 Top-K 求和，
不再次乘概率。反向在 SwiGLU 梯度阶段计算 dP，并随 dX 返回源 rank；选中的零概率仍保留路由和梯度。
这与 FC2 后加权的量化位置不同，切换配置需要对齐来源模型的数学语义。

```python
from hyper_multicore import MegaMoeRecomputeOptions

recompute = MegaMoeRecomputeOptions(
    permute=True,
    activation=True,
    shared_full=True,
)
# 传入 MegaMoeExperts(..., precision="mxfp8", recompute_options=recompute)。
```

| 选项 | 前向释放的保存量 | 反向恢复工作 |
| --- | --- | --- |
| `permute` | 专家输入的列量化数据和 scale | 由原始输入、原置换和原计数重放 Dispatch 及输入列量化，为 `dW1` 恢复数据 |
| `activation` | 路由专家激活的列量化数据、scale；前置概率模式下的未加权激活 | 由保存的 FC1 输出恢复 SwiGLU、概率加权及量化；作为反向图中的任务执行 |
| `shared_activation` | 共享专家激活的列量化数据和 scale | 由保存的共享 FC1 输出恢复 SwiGLU 和量化 |
| `shared_full` | 共享输入的列量化数据、scale、FC1 输出及激活列量化结果 | 保存原始输入；反向使用当前权重重跑输入量化和 FC1，再在反向图中恢复激活。隐含 `shared_activation=True` |

共享整 MLP 重算要求 FSDP 在反向重新提供共享 FC1 的前向权重轴；实现每次从参数根重新解析，
不保存前向 AllGather 视图。首次实现的共享 FC1 恢复使用独立 CANN 量化和 Matmul 调用，
不代表已经将该恢复阶段融合进 MegaMoE。重排重算增加一次 Dispatch，是否划算要结合显存和实测耗时判断。
这些选项只用于 MXFP8；共享选项要求开启融合共享专家。整模块 checkpoint 仍由外层框架负责，
不应为了打开选择性重算而同时重复开启相同范围的整模块重算。

MXFP8 使用 native ABI 21 和量化描述版本 3，须配套构建 native payload。

恢复 FC1 输入、路由和共享专家激活时，量化 task 只输出列轴数据与 scale，不分配或写回无消费者的行轴 HBM 缓冲。
这保留 CANN 原有列轴数值及 UB 队列处理，尚未省去内部行轴量化计算。共享整 MLP 的 FC1 重放仍需行轴输入。
输入恢复路径见[正反向 Permute 与索引 Dispatch](#正反向-permute-与索引-dispatch)。
