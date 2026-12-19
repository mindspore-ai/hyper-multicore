# MegaKDA

`MegaKda` 面向 Ascend NPU 提供端到端融合的 Kimi Delta Attention（KDA）计算模块，将局部短卷积、激活归一化、分块状态递归注意力（P1–P7）、门控归一化以及跨卡 Context Parallelism（CP）状态扫描整合至单次持久化 megakernel 执行，并支持在纯向量波次中以 AIC 并发融合输出门控投影 `g_proj` 与输出投影权重梯度 `dW_o`。所有输入张量与模块参数须位于同一 NPU。

架构设计、调度波次、优化演进与开发记录见[MegaKDA 设计与开发记录](design/mega_kda_design.md)。

## 融合范围与计算语义

单次 `MegaKda` 调用涵盖以下计算阶段：

```text
输入 (q, k, v, g, beta, g_out / [hidden_states, g_proj_weight])
    -> ShortConv1d(kernel=4) + SiLU + Q/K L2Norm (外围 AIV)
       [并发可选] g_out = hidden_states @ g_proj_weight^T (AIC MatMulV3)
    -> Chunked KDA Recurrence: P1 (Intra-chunk WY) -> P2 (Inter-chunk State) -> P3 (Output)
       [CP > 1] SHMEM v1.8.0 PrefixSum / SuffixSum 跨卡状态传递与两段重放
    -> GatedRMSNorm: RMSNorm(o_attn, o_norm_weight) * sigmoid(g_out) (外围 AIV)
    -> [可选] 外部 o_proj 前向投影，反向 dW_o 与 NormGrad 并发执行 (AIC MatMulV3)
```

主要语义特性：

- **显存与重算模式（`save_mode`）**：支持 `save`（保留前向中间状态以获得最低反向延迟）与 `recompute`（反向重算部分中间态，降低 `bwd_cache` HBM 占用约 35%）。
- **变长序列（`cu_seqlens`）**：支持任意非 `chunk_size` 对齐的多文档拼接序列；在 CP 模式下自动完成跨卡边界切片、单文档 Pass 2 重放以及段边界卷积归零。
- **跨卡上下文并行（`cp_size`）**：基于仓库内置 SHMEM v1.8.0 实现设备侧单边 PUT/GET `Log2` 并行 PrefixSum（前向）与 SuffixSum（反向），支持 2 的幂次并行度（已完整验证 `CP=1` 与 `CP=16`）。
- **训推一致状态传递**：推理模式支持传入 `initial_state` 与 `conv_state` 并返回 `final_state` 与 `final_conv_state`，配合 `Chunk Replay` 实现全量前向与分段重放 0-ULP 逐位一致。

## 基本用法

先按[构建与安装](build.md)准备 CANN 环境与对应平台的 native payload，并激活 `hyper_multicore_set_env.bash`。以下示例均使用通用示意维度。

### 单卡前反向调用

```python
import torch
import torch_npu  # noqa: F401
from hyper_multicore import MegaKda

device = torch.device("npu:0")
torch.npu.set_device(device)

S, H, D = 256, 4, 128
mod = MegaKda(
    num_heads=H,
    head_dim=D,
    chunk_size=64,
    conv_size=4,
    gate_lower_bound=-5.0,
    rms_norm_eps=1e-6,
    save_mode="save",
    device=device,
)

q = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
g = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
beta = torch.randn(1, S, H, device=device, dtype=torch.bfloat16, requires_grad=True)
g_out = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)

out = mod(q, k, v, g, beta, g_out)
out.backward(torch.randn_like(out))
```

### 融合 `g_proj` 与 `dW_o` 调用

当调用方将 `g_out` 设为 `None` 并传入 `hidden_states` 与 `g_proj_weight` 时，模块自动将 `g_proj` 前向与反向投影调度至 AIC，与短卷积波次并发执行；传入 `o_proj_weight` 时，反向输出投影权重梯度 `dW_o` 与 `GatedRMSNorm` 反向波次并发执行。对非 BF16 或不满足 16 对齐约束的形状，路径自动回退至标准 PyTorch 线性算子。

```python
hidden = 512
x = torch.randn(1, S, hidden, device=device, dtype=torch.bfloat16, requires_grad=True)
g_proj_w = torch.randn(H * D, hidden, device=device, dtype=torch.bfloat16, requires_grad=True)
o_proj_w = torch.randn(hidden, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)

out = mod(
    q, k, v, g, beta,
    hidden_states=x,
    g_proj_weight=g_proj_w,
    o_proj_weight=o_proj_w,
)
out.backward(torch.randn_like(out))
```

### 多卡 CP 与变长调用

在多卡分布式训练中，通过 `cp_size`、`cp_rank` 与 `cp_group` 启用 SHMEM PrefixSum/SuffixSum；变长场景通过 `cu_seqlens`（或 `cu_seqlens_cpu`）传入全局累计序列长度：

```python
mod = MegaKda(
    num_heads=H,
    head_dim=128,
    save_mode="save",
    cp_size=world_size,
    cp_rank=rank,
    cp_group=cp_group,
    device=device,
)
out = mod(q_local, k_local, v_local, g_local, beta_local, g_out_local, cu_seqlens=global_cu_seqlens)
```

## 接口说明

### 构造参数

| 构造参数 | 默认值 | 含义与约束 |
| --- | --- | --- |
| `num_heads` | `32` | 注意力头数 `H`，正整数 |
| `head_dim` | `128` | 单头维度 `D`，当前固定为 `128` |
| `chunk_size` | `64` | 状态递推块大小，当前固定为 `64` |
| `conv_size` | `4` | 因果短卷积核宽，当前固定为 `4` |
| `lower_bound` / `gate_lower_bound` | `-5.0` | 衰减门下界；设置 `gate_lower_bound` 时覆盖 `lower_bound` |
| `scale` | `None` | Query 缩放系数，默认取 `head_dim ** -0.5` |
| `qk_norm_eps` | `1e-6` | Q/K L2Norm 的 epsilon |
| `rms_norm_eps` | `1e-5` | GatedRMSNorm 的 epsilon |
| `save_mode` | `"save"` | 中间态保存策略，支持 `"save"` 与 `"recompute"` |
| `head_groups` | `2` | 核心内核头分组参数 |
| `num_cube_cores` | `None` | 显式指定 AIC 核数，默认按设备属性自动检测 |
| `cp_size` / `cp_rank` / `cp_group` | `1` / `0` / `None` | 上下文并行配置，`cp_size` 须为 2 的幂次 |
| `dtype` | `torch.bfloat16` | 模块计算与卷积/归一化权重精度 |
| `device` | `None` | 模块部署设备，执行前须位于目标 NPU |

### 前向参数

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `q`, `k`, `v`, `g` | `BF16`, `[S, H*D]` 或 `[1, S, H*D]` | 线性投影后的 Q/K/V 及衰减门输入 |
| `beta` | `BF16`, `[S, H]` 或 `[1, S, H]` | Delta 更新步长输入，内部施加 `sigmoid` |
| `g_out` | `BF16`, `[S, H*D]` 或 `None` | 输出门控输入；与 `(hidden_states, g_proj_weight)` 二选一 |
| `cu_seqlens` / `cu_seqlens_cpu` | `Sequence[int]` 或 `Tensor` | 变长模式全局累计序列长度，首项为 `0`，末项等于全局总 token 数 |
| `initial_state` / `conv_state` | `FP32` / `BF16` | 推理或分段重放的初始递归态与卷积历史态 |
| `return_final_state` | `bool` | 为 `True` 时返回 `(out, final_state, final_conv_state)` |
| `save_mode` | `str \| None` | 本次调用临时覆盖模块默认 `save_mode` |
| `hidden_states` / `g_proj_weight` | `BF16`, `[S, hidden]` / `[H*D, hidden]` | 启用 `g_proj` AIC 并发融合时传入 |
| `o_proj_weight` | `BF16`, `[hidden, H*D]` | 启用 `o_proj` 前向及 `dW_o` AIC 并发融合时传入 |

## 验证入口

仓库提供完整的单元测试、单卡/多卡精度回归与整层性能基准脚本：

- 调度器单元测试：`tests/ut/scheduler`
- 单卡前向与 Chunk Replay 回归：`tests/npu/test_mega_kda_fs_fwd.py`
- 单卡反向与 CPU FP32 标杆精度回归：`tests/npu/test_mega_kda_fs_bwd.py`
- CP=16 分布式等价性与性能回归：`tests/npu/test_mega_kda_fs_cp16.py`
- 整层 KDA 对标基准：`tests/npu/bench_kda_full_layer.py`
