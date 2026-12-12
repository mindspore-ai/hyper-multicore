# MegaKDA

`MegaKda` 将 Kimi Delta Attention（KDA）的核心算子链——短卷积（ShortConv1d + SiLU）、Q/K L2Norm、
衰减门控、chunk-64 分块线性注意力递推以及门控 RMSNorm——融合为持久化 AscendC megakernel，
同时支持单卡（`CP=1`）、多卡上下文并行（`CP>1`：Ulysses、AllGather、Prefix-Sum）、变长打包序列
（`cu_seqlens`）、定长多 batch（`B>1`）以及与 64-chunk 训练 0-ULP 比特一致的增量 Chunk-Replay 推理。

外围线性投影（`q_proj`、`k_proj`、`v_proj`、`f_a_proj`、`f_b_proj`、`b_proj`、`g_a_proj`/`g_b_proj`/`g_proj`、`o_proj`）
由调用方模型持有与执行，`MegaKda` 仅持有 6 个核内参数（`q/k/v_conv1d_weight`、`A_log`、`dt_bias`、`o_norm_weight`），
接收已投影的 `(q, k, v, g, beta, g_out)` 并输出经门控 RMSNorm 归一化后的注意力激活 `o_normed`（随后由调用方执行 `o_proj`）。

当前设备算子支持 `ascend910b` 与 `ascend910_93`（`arch22`）；`ascend950` 暂不包含 KDA 设备内核。

## 核心接口

- `MegaKda`：融合核心 PyTorch `nn.Module`，支持训练（自动注册融合反向 `HyperMegaKdaGrad`）与推理。
- `KdaChunkReplayPool`：按槽位（slot）固定分配的增量推理状态池（`h_pool`、`tail_qkv`、`chunk_cache`）。
- `KdaChunkReplayEngine`：基于 `MegaKda` 与 `KdaChunkReplayPool` 的零误差（0-ULP）Prefill 与批量增量 Decode 引擎。

顶层导出：

```python
from hyper_multicore import KdaChunkReplayEngine, KdaChunkReplayPool, MegaKda
```

## 环境准备

启动训练或推理前需先加载已安装 wheel 提供的自定义算子环境脚本，并按需开启确定性与变长对齐环境变量：

```bash
source <python_site_packages>/hyper_multicore/lib/set_env.bash
export CLOSE_MATMUL_K_SHIFT=1        # 可选：保障调用方外围线性投影跨 batch-size 的 0-Bit 确定性
export HYPER_MEGA_KDA_ALIGN_VARLEN=1 # 可选：RL 场景开启非 64 打包变长 & 多卡 CP 核心 0-ULP 对齐
```

## 基本用法

### 单卡训练与推理（`CP=1`）

`MegaKda` 支持在 CPU 上构造后再通过 `.to(device)` 迁移到 NPU；对模型执行 `.bfloat16()` 或 `.half()` 时，
控制参数 `A_log` 与 `dt_bias` 会自动保持 FP32 精度。

```python
import torch
import torch_npu  # noqa: F401

from hyper_multicore import MegaKda

device = torch.device("npu:0")
torch.npu.set_device(device)

core = MegaKda(
    num_heads=16,
    head_dim=128,
    chunk_size=64,
    gate_lower_bound=-5.0,
    device=device,
)

bsz, seq_len, num_heads, head_dim = 2, 1024, 16, 128
proj_dim = num_heads * head_dim
q = torch.randn(bsz, seq_len, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(bsz, seq_len, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(bsz, seq_len, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
g = torch.randn(bsz, seq_len, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
beta = torch.randn(bsz, seq_len, num_heads, device=device, dtype=torch.bfloat16, requires_grad=True)
g_out = torch.randn(bsz, seq_len, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)

o_normed = core(q, k, v, g, beta, g_out)
o_normed.float().square().mean().backward()

core.release_resources()
```

### 上下文并行（`CP>1`）

支持三种上下文并行模式，通过 `cp_mode` 或默认 `auto` 选择：

- `auto`：当 `num_heads % cp_size == 0` 且 `(num_heads // cp_size)` 为偶数时，默认静态选择零 SHMEM 的 `ulysses`（各 rank 选路完全一致、与 `MegaMoeExperts` 任意初始化顺序共存且不阻塞 `shmem._restart()` 扩容）；当头数不满足 Ulysses 整除条件时，`cp_size <= 4` 选择 `allgather`、`cp_size > 4` 选择 `prefix_sum`，并在首次获取 SHMEM 前对全 CP 组做集合预检（若任一 rank 存在外部 SHMEM 持有者则统一报错拒绝附着第二份引用）。
- `allgather`：一轮 SHMEM 状态聚合，适合中小规模 `CP`。
- `prefix_sum`：O(log2(CP)) SHMEM 分组前缀扫描，支持任意 `cp_size`（包括非 2 的幂与 `cp_size > num_heads`）。
- `ulysses`：基于 `all_to_all` 的头维度切分（要求 `num_heads % cp_size == 0` 且本地头数为偶数）。

```python
import os
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from hyper_multicore import MegaKda

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
torch.npu.set_device(local_rank)
device = torch.device(f"npu:{local_rank}")
dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)

core = MegaKda(
    num_heads=32,
    cp_size=world_size,
    cp_rank=rank,
    cp_group=dist.group.WORLD,
    cp_mode="auto",
    device=device,
)

proj_dim = 32 * 128
q_local = torch.randn(1, 2048, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
k_local = torch.randn(1, 2048, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
v_local = torch.randn(1, 2048, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
g_local = torch.randn(1, 2048, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
beta_local = torch.randn(1, 2048, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
g_out_local = torch.randn(1, 2048, proj_dim, device=device, dtype=torch.bfloat16, requires_grad=True)

o_local = core(q_local, k_local, v_local, g_local, beta_local, g_out_local)
o_local.float().square().mean().backward()

core.release_resources()
dist.destroy_process_group()
```

同一设备与同一 `cp_group` 下的多层 `MegaKda` 自动共享进程级 SHMEM 缓冲池（引用计数管理），
所有层调用 `release_resources()`（或 `close()`）后自动归还底层 SHMEM 资源。

### 变长序列（`cu_seqlens`）

`B=1` 时可传入全局累计序列边界 `cu_seqlens`（起始为 `0`，末尾等于 `S_local * cp_size`）；
若已有 CPU 侧拷贝，推荐通过 `cu_seqlens_cpu` 传入以避免主机同步开销。

```python
o = core(q, k, v, g, beta, g_out, cu_seqlens=[0, 256, 768, 1024])
```

### 零误差增量推理（Prefill + Decode / MTP）

`KdaChunkReplayEngine` 支持任意长度 Prefill（含非 64 倍数和 `L_p < 64`，以及定长 `B>1` 批量 Prefill）
与单步/多步 MTP 增量 Decode，输出与 chunk-64 训练保持 0-ULP 比特一致。

```python
from hyper_multicore import KdaChunkReplayEngine, KdaChunkReplayPool, MegaKda

core = MegaKda(num_heads=16, device=device).eval()
pool = KdaChunkReplayPool(max_slots=8, num_heads=16, head_dim=128, device=device)
engine = KdaChunkReplayEngine(core, pool)
# 也可直接由引擎创建状态池：engine = KdaChunkReplayEngine(core, max_slots=8)

o_prefill = engine.prefill(q_prompt, k_prompt, v_prompt, g_prompt, beta_prompt, g_out_prompt, slot_id=0)
o_decode = engine.decode_step(q_step, k_step, v_step, g_step, beta_step, g_out_step, slot_ids=[0])
```

## 约束与注意事项

| 项目 | 说明 |
| --- | --- |
| 精度与设备 | 支持纯 CPU 构造后再 `.to(device)` 迁移到 NPU；对模块调用 `.bfloat16()` / `.half()` 时 `A_log`、`dt_bias` 自动保持 FP32 |
| 形状与数据类型 | `head_dim=128`、`chunk_size=64`、`conv_size=4`、`num_heads` 为正偶数；激活与卷积/归一化权重为 `torch.bfloat16`，`A_log`/`dt_bias` 为 `torch.float32` |
| 变长与任意长度 | 无状态前/反向支持 `S_local >= 1` 与任意非 64 对齐 `cu_seqlens`（末尾等于 `S_local * cp_size`；`CP > 1` 且 `S_local < 64` 且头数满足整除时自动回退 `ulysses`）；有状态 Prefill（`initial_state`/`conv_state`/`return_final_state`）仅支持 `CP=1` 推理模式且要求 `S_local % 64 == 0` |
| 训练长度 | 训练时单次内核处理的本地序列上限为 1,048,576 个 token，包含对齐填充、批次拼接和 Ulysses 重排后的长度。推理保留原有全局长度上限 |
| 核数与任务配置 | 按设备的可用 Cube 核数选择执行队列。变更限核配置前应完成在途计算，前向与反向之间保持核数不变。直接使用底层接口时，配置必须与核数、方向和 CP 模式相符 |
| RL 端到端 0-ULP 对齐 | 开启 `HYPER_MEGA_KDA_ALIGN_VARLEN=1` 后，核心算子可无需 64 边界限制实现任意非 64 打包样本及多卡 CP 与单条 Decode Rollout 的 0-ULP 比特一致；若希望包含外围线性投影的整层输出同样 0-ULP 一致，调用方需同时设置 `CLOSE_MATMUL_K_SHIFT=1` 并在训练与推理侧对同一权重使用相同线性算子（`F.linear`） |
| 输入连续性与内存安全 | 内核输入要求 contiguous 且 `storage_offset == 0`（模块层自动对非零 offset 切片做安全拷贝）；输出与中间缓冲不允许重叠 |
| SHMEM 共享池与流并发 | 默认 `share_pool=True` 时，同一 `(device, cp_group)` 下所有 `MegaKda` 层共享一份引用计数 SHMEM 缓冲池，前提是这些层在同一 NPU stream 上顺序执行（常规 Transformer 训练/推理均满足）；若需在多条 NPU stream 上并发执行不同层，请显式传入 `share_pool=False` 隔离缓冲 |
| 与 MegaMoE 共存（SHMEM） | `cp_mode="auto"` 在头数满足 Ulysses 整除约束时静态选择零 SHMEM 的 `ulysses`，无论先初始化 `MegaKda` 还是先初始化 `MegaMoeExperts`，均不占用 SHMEM 引用计数，完整保留 `MegaMoeExperts` 的动态 `shmem._restart()` 扩容能力与独立 EP/CP 组；当头数不支持 Ulysses 时，`cp_mode="auto"` 会在 CP 组内集合预检并拒绝附着到已有外部 SHMEM。显式传入 `allgather` / `prefix_sum` 时允许同 Root 组固定堆共享（运行前全 CP 组集合校验 Root 与堆大小），但在所有 `MegaKda` 层调用 `release_resources()` 释放前不可触发 `shmem._restart()` |
| Decode 约束与显存 | 单次 `decode_step` 禁止重复 `slot_id`；`decode_step_device`（零主机同步快速路径）在设备核内直接校验 `slot_id` 边界、同 batch 唯一性、`token_offsets` 完整覆盖及 `r0 + m <= 64`，并在全部校验通过前不修改任何槽位状态；每 slot 显存约 **10.65 MB**（`H=32`）或 **21.30 MB**（`H=64`） |
| 诊断统计 | 当前 `MegaKda` 暂未接入 `MegaKernelDiagnostics` 性能事件采集 |

## MindSpeed-MM 整网训练接入

在基于 FSDP + CP + EP 的整网训练框架（以 MindSpeed-MM 中 `kimi_k3` 模型为例）中接入 `MegaKda` 时，推荐按以下四步实施：

1. **准备算子环境**：在训练使用的 Python 环境中安装与设备、CANN 和 PyTorch 兼容的 `hyper_multicore` wheel。启动训练前加载 wheel 提供的 `set_env.bash`，并确认各 rank 使用同一份算子和自定义 OPP。
2. **保留原生后端开关**：在模型层的 `forward()` 中完成外围线性投影（`q/k/v/f_a/f_b/b/g_a/g_b`），再按配置分派核心注意力后端，并在 `MegaKda` 返回 `o_normed` 后调用模型自身的 `o_proj`。
3. **复用已有训练入口**：向模型配置传入后端和 CP 选项，沿用原有的数据加载、FSDP、EP、重算及优化器配置。训练结束后依次释放各层的 `MegaKda` 运行时，再释放训练入口持有的 SHMEM 引用。
4. **验证后端切换**：对照双方使用相同的初始权重、分布式配置和逐步输入。先比较单层输出与梯度，再分别用固定 batch 和逐步随机 batch 跑整网，对比 loss、gradnorm 曲线的相对 L2。吞吐或单步耗时在相同批量、重算和并行配置下单独对照。

MindSpeed-MM 配置示例：

```yaml
model:
  kda_implementation: megakda
  causal_conv1d_implementation: ascendc
  megakda_cp_mode: prefix_sum
```

序列并行度由 `parallel.ulysses_parallel_size` 指定。该训练适配器使用纯序列切分，因此 `ring_attention_size` 和 `kvallgather_parallel_size` 均设为 1。切回原生 Torch 对照时，将 `kda_implementation` 和 `causal_conv1d_implementation` 都设为 `eager`。

> **与 `MegaMoeExperts` 共存时的 SHMEM 前置条件**：上述示例显式启用 `megakda_cp_mode: prefix_sum` 以获取最高状态传递吞吐；若同进程同时启用 `MegaMoeExperts`，需确保（1）KDA 的 `cp_group` 与 `MegaMoeExperts` 的 SHMEM Root 组拥有完全一致的有序 rank 集合；（2）预先配置足够大的固定 SHMEM 堆，在所有 `MegaKda` 层调用 `release_megakda(model)` 释放前不触发 `MegaMoeExperts` 的动态 `shmem._restart()` 扩容。若需与 `MegaMoeExperts` 动态扩容或独立 EP/CP 组共存，请改用 `cp_mode="auto"` / `"ulysses"`（零 SHMEM 占用）。

### 1. 模型层增加 MegaKDA 分支

以 `mindspeed_mm/fsdp/models/kimi_k3/modeling_kimi_linear.py` 为例：构造时从模型配置读取 `kda_implementation`。
`KimiDeltaAttention.forward()` 沿用模型自身的外围线性投影（零权重重复、天然兼容 TP/FSDP/PEFT），仅将核心短卷积 + 递推 + 门控 RMSNorm 交给 MegaKDA 适配器：

```python
ps = get_parallel_state() if dist.is_initialized() else None
if self.kda_implementation == "megakda":
    if ps is None or not ps.is_ulysses_enable():
        raise ValueError("The MegaKDA training adapter requires sequence context parallelism.")
    if ps.ring_attention_size != 1 or ps.kvallgather_parallel_size != 1:
        raise ValueError("The MegaKDA training adapter requires a pure sequence split.")
    from mindspeed_mm.fsdp.ops.kda.megakda import forward_megakda

    q = self.q_proj(hidden_states)
    k = self.k_proj(hidden_states)
    v = self.v_proj(hidden_states)
    g = self.f_b_proj(self.f_a_proj(hidden_states))
    beta = self.b_proj(hidden_states)
    g_out = self.g_proj(hidden_states) if self.use_full_rank_gate else self.g_b_proj(self.g_a_proj(hidden_states))
    o_normed = forward_megakda(
        self, q, k, v, g, beta, g_out, ps.get_cp_group(),
        attention_mask=attention_mask, cache_params=cache_params, **kwargs,
    )
    return self.o_proj(o_normed)
```

### 2. 适配器绑定核心权重与运行时资源

以 `mindspeed_mm/fsdp/ops/kda/megakda.py` 为例：原模型继续作为全部参数的唯一持有者，适配器缓存每层的 `MegaKda` 运行时，
并在 FSDP 每次解分片（含重算）时仅重新绑定 6 个核心参数（短卷积、归一化和 FP32 门控参数），无需触碰外围线性投影权重。

运行时通过 `torch.device("meta")` 构造以避免重复分配参数；首次调用时需将非持久缓冲 `_dummy_varlen_meta` 实体化到激活所在的 NPU。
任务图按需编译，运行时配置按设备、流、核数、执行方向、跨卡状态传递和 Decode 任务数缓存。

```python
# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Use the installed MegaKda core module with model-owned FSDP parameters."""

import torch


def forward_megakda(
    module, q, k, v, g, beta, g_out, group, attention_mask=None, cache_params=None, **kwargs
):
    """Bind this invocation's unsharded core weights without adding parameter owners."""
    import torch.distributed as dist
    from hyper_multicore.modules.mega_kda import MegaKda

    if q.dtype != torch.bfloat16 or q.device.type != "npu":
        raise ValueError("MegaKDA requires BF16 NPU activations")
    if not torch.is_grad_enabled() or cache_params is not None or q.shape[0] != 1:
        raise ValueError("This MegaKDA adapter supports microbatch-one differentiable training without cache")
    if module.head_dim != 128 or module.num_k_heads != module.num_heads or module.conv_size != 4:
        raise ValueError("MegaKDA requires matching Q/K/V heads, head_dim=128 and conv_size=4")
    if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
        raise ValueError("MegaKDA currently requires an unpadded document")

    runtime = module.__dict__.get("_megakda_runtime")
    if runtime is None:
        mode = getattr(module.config, "megakda_cp_mode", "allgather")
        if mode not in {"auto", "ulysses", "allgather", "prefix_sum"}:
            raise ValueError(f"Unsupported MegaKDA state communication mode {mode!r}")
        with torch.device("meta"):
            runtime = MegaKda(
                num_heads=module.num_heads, head_dim=module.head_dim,
                conv_size=module.conv_size,
                gate_lower_bound=module.gate_lower_bound,
                rms_norm_eps=module.o_norm.variance_epsilon,
                cp_size=dist.get_world_size(group), cp_rank=dist.get_rank(group),
                cp_group=group, cp_mode=mode, dtype=q.dtype, share_pool=True,
            )
        device = q.device
        runtime._dummy_varlen_meta = torch.zeros_like(runtime._dummy_varlen_meta, device=device)
        module.__dict__["_megakda_runtime"] = runtime

    bindings = {
        "q_conv1d_weight": module.q_conv1d.weight,
        "k_conv1d_weight": module.k_conv1d.weight,
        "v_conv1d_weight": module.v_conv1d.weight,
        "A_log": module.A_log.float(),
        "dt_bias": module.dt_bias.float(),
        "o_norm_weight": module.o_norm.weight,
    }
    for name, tensor in bindings.items():
        if hasattr(runtime, name):
            delattr(runtime, name)
        setattr(runtime, name, tensor)
    try:
        return runtime(q, k, v, g, beta, g_out, cu_seqlens=kwargs.get("cu_seqlens"))
    finally:
        for name in bindings:
            delattr(runtime, name)


def release_megakda(model):
    """Release every layer's SHMEM allocation after all backward work completes."""
    released = 0
    for module in model.modules():
        runtime = module.__dict__.pop("_megakda_runtime", None)
        if runtime is not None:
            runtime.release_resources()
            released += 1
    return released
```
