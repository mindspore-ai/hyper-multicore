# HyperMulticore Python 接口

模型从装配后的 `hyper_multicore` 导入模块。完整产品有 7 个根导出，另有 11 个实验接口。单组件或多组件包只提供入选组件的导出及所需的运行能力。开发机可使用[已装配的包树](../../docs/build.md#激活本地-payload)，训练机安装匹配的 wheel 即可，无需安装开发 SDK。两种用法都要准备匹配的 CANN、Torch 和 torch_npu。

- 接入模型，先查[硬件支持](#硬件支持)，再按[调用顺序](#从构造到反向)准备参数。
- 选择调优和采集入口，查[接口分层](#接口稳定性)。核对完整产品的名称可看[根类型桩](__init__.pyi)和[实验类型桩](experimental/__init__.pyi)。
- 开发新算子，先读 [SDK 契约](../../sdk/docs/CONTRACT.md)，按[接口清单](../../sdk/docs/API.md)选取自身声明的能力。

## 硬件支持

下表对比 Atlas A3系列产品与 Ascend 950PR&950DT系列产品上的三个内置组件。其他平台和具体限制见各组件指南。

| 模型接口 | 支持的产品系列 | 执行范围 |
| --- | --- | --- |
| [MegaGate](../../docs/mega_gate.md) | Atlas A3系列产品 | 非空 NPU 输入使用 `sqrtsoftplus` 时走原生路由，支持前向和一阶反向。`softmax`、`sigmoid` 或空输入走 Torch |
| [MegaMhc](../../docs/mega_mhc.md) | Atlas A3系列产品 | 四路残差混合前反向。模块 H 为 128 的正整数倍且 ≤ 5760。纯前向 T ≥ 1，训练 T ≥ max(40, 配置的 AIV 核数) |
| [MegaMoeExperts](../../docs/mega_moe.md#平台与功能支持) | Atlas A3系列产品、Ascend 950PR&950DT系列产品 | 精度、FX 与专家放置按下表选择 |

### MegaMoE 精度与通信

| 执行路径 | Atlas A3系列产品 | Ascend 950PR&950DT系列产品 | 适用条件 |
| --- | --- | --- | --- |
| BF16 | 支持前反向 | 支持前反向 | Eager 和 FX 均有 Push / Pull。普通有界路由只用 Pull |
| MXFP8 | 不支持 | 支持前反向 | Eager 路由专家的矩阵权重前向读取 col，反向读取 row。无普通 MXFP8 FX 入口 |
| [Block FP8](../../docs/mega_moe.md#block-fp8-路由专家) | 不支持 | 支持前反向 | 仅路由专家。Eager 使用块量化存储，FX 接收 BF16 EIO 权重。两种入口复用 MX 设备程序 |

- [FX 联合图](../../docs/mega_moe.md#接入-pytorch-fx-联合图)仅用于 BF16、Block FP8，要求 FC2 前加权且不使用专家放置。专家计算精度与 Dispatch 载荷精度分开选择。
- [HotReplica](../../docs/hot_replica.md) 需要显式 EP 组，至少 2 个 rank。Atlas A3系列产品支持 BF16 MTE Push / Pull，Pull 需实际行数 GET。自定义 `BasePlanner` 仅适用于 A3 BF16。Ascend 950PR&950DT系列产品的 BF16 不支持副本。该系列的 MXFP8 仅接受内置 `HotReplicaPlanner` 或 `MoonEPPlanner`，要求 UDMA、32 Cube、EIO 和 FP32 partial dW。MoonEP 还要求 Top-8、FC2 前加权以及 H ≤ 5120 且为 64 的倍数。
- Atlas A3系列产品默认使用 MTE，Ascend 950PR&950DT系列产品默认使用 `mte_udma`。配置通信引擎不会增加设备支持的精度或放置方式。详见[通信配置](../../docs/shmem.md)。

### 从日志定位程序

模型通过 Python 模块调用。以下原生名称便于核对组件清单和诊断记录。选编组件与 SoC 的方法见[构建指南](../../docs/build.md#按组件构建-wheel)。

| 组件清单 | 前向程序 | 反向程序 |
| --- | --- | --- |
| [mega_gate](../../operators/mega_gate/component.toml) | `HyperMegaGateRoute` | `HyperMegaGateRouteGrad` |
| [mega_mhc](../../operators/mega_mhc/component.toml) | `HyperMegaMhc` | `HyperMegaMhcGrad` |
| [mega_moe](../../operators/mega_moe/component.toml) BF16 | `HyperMegaMoe` | `HyperMegaMoeGrad` |
| mega_moe MXFP8 / Block FP8 | `HyperMegaMoeMxfp8` | `HyperMegaMoeMxfp8Grad` |

## 从构造到反向

使用 `module(...)` 触发 PyTorch 的 forward。下表按调用生命周期区分固定配置和每一步的数据。完整默认值、布局和示例见各组件指南。

| 入口 | 构造时确定 | 每次调用传入 | 返回及反向 |
| --- | --- | --- | --- |
| [MegaGate](../../docs/mega_gate.md) | `hidden_size`、`num_experts`、`top_k`、`scoring_func`、`routed_scaling_factor`，可选 `vision_enabled`、`initializer_range` | `hidden_states`，启用视觉路由后可传 `image_mask` | 依次返回 `logits`、`routing_weights`、`expert_indices`。索引离散，correction bias 不通过选择路径求梯度 |
| [MegaMhc](../../docs/mega_mhc.md#接口说明) | `hidden_size`，可选 `hc_eps`、`norm_eps`、`num_iters`、`token_tile`、`device` | `previous_output`、`residual`、`previous_pre_mix`、`previous_post_mix`、`previous_residual_mix` | 返回新残差、下一边界的三个 mix 和当前 `block_input`。根据梯度上下文决定是否保存反向状态 |
| [MegaMoeExperts](../../docs/mega_moe.md#接口说明) | `hidden_size`、`intermediate_size`、`num_experts`、`top_k`，以及 EP 组、精度、数值和执行策略 | `hidden_states`、`topk_ids`、`topk_weights`，关键字 `expert_weights`。按配置提供计数、共享权重和框架回调 | 返回与输入同形状、同 dtype 的输出。专家参数、优化器及 checkpoint 由模型管理 |

Gate 的返回顺序和专家层的输入顺序不同。下面假设两个模块已经构造完成，专家权重与执行精度匹配，调用方已按上表确认训练范围。

```python
logits, routing_weights, expert_indices = gate(hidden_states)
output = experts(
    hidden_states,
    topk_ids=expert_indices,
    topk_weights=routing_weights,
    expert_weights=(gate_up_weight, down_weight),
)
```

- 替换已有模块可用 `MegaGate.from_module(...)` 或 `MegaMhc.from_module(...)`。参数绑定和优化器创建顺序见[模型接入](../../examples/README.md)。
- 专家层在构造时设置 `ep_group`、`precision`、`activation`、`numerics_options`、`tuning_options`、`recompute_options`、`shared_intermediate_size` 和 `preset`。每次 forward 可传 `tokens_per_expert`、`shared_expert_weights`。`weight_grad_buffers` 和 `routed_up_offload` 是[实验性训练框架回调](../../docs/mega_moe.md#训练框架回调)。
- 兼容且串行执行的多个专家执行器可在首次调用前显式 `share_execution_resources(...)`。需要提前释放时，先完成所有调用、图回放和待执行的反向，各 EP 成员再按相同顺序逐个调用执行器的 `close()`。最后一个共享成员关闭后才释放资源，详见[资源共享与关闭](../../docs/mega_moe.md#资源共享与关闭)。

## 接口稳定性

| 使用方与导入位置 | 名称 | 兼容范围 |
| --- | --- | --- |
| 模型 · `hyper_multicore` | `MegaMoeExperts`、`MegaMoeNumericsOptions`、`SwiGLUParameters`、`SiTUGLUParameters` | 公开稳定。框架回调按实验协议管理 |
| 模型 · `hyper_multicore` | `MegaGate`、`MegaMhc`、`MegaMoeRecomputeOptions` | 公开，不承诺跨版本兼容 |
| 调优 · `hyper_multicore.experimental` | `MegaMoeTuningOptions`、`MegaMoeSchedulerOptions`、`MegaMoePriorityOptions`、`PhaseScheduleOptions`、`CubeScheduleOptions`、`VectorScheduleOptions` | [实验性调优](../../docs/mega_moe.md#公开实验性调优配置)，字段与默认策略可能变化 |
| 专家放置 · `hyper_multicore.experimental` | `HotReplicaPlanner`、`MoonEPPlanner`、`BasePlanner`、`PlacementRequest`、`ExpertPlacement` | [实验性规划协议](../../docs/hot_replica.md) |
| 应用诊断 · `hyper_multicore.diagnostics` | `profiler`、`dumper`、`schedule` | [采集入口](../../docs/diagnostics.md)，不承诺跨版本兼容 |
| 组件开发 · `hyper_multicore.diagnostics` | `MegaKernelDiagnostics`、`prepare_mega_kernel_diagnostics`、`validate_mega_kernel_diagnostic_contract` | [标准执行与诊断](../../sdk/docs/development.md)。组件补充业务信息，模型无需注册 |

组件内部 Torch 绑定、原生 Host 入口和 SHMEM 资源接口不属于模型根导出。组件作者按 [SDK 公开接口](../../sdk/docs/API.md)及[成员清单](../../sdk/docs/MEMBERS.md)开发。

## 阅读源码

阅读实现时，先从对应特性文档理解计算与调用方式；跨模块职责见[系统架构](../../docs/architecture.md)，
源码职责地图与修改约定见[开发入口](../../AGENTS.md)。

## 继续阅读

| 需求 | 文档 |
| --- | --- |
| 安装、构建与激活 | [构建指南](../../docs/build.md) |
| 运行单层专家前反向 | [MegaMoE 独立示例](../../examples/mega_moe_minimal.py) |
| 替换已有模块、保留参数和 checkpoint | [模型接入与示例](../../examples/README.md) |
| 理解任务、执行配置与设备调度 | [系统架构](../../docs/architecture.md) |
| 排查通信资源与重建问题 | [SHMEM](../../docs/shmem.md) |
| 采集时间与中间张量 | [诊断指南](../../docs/diagnostics.md) |
