# MegaKDA

`MegaKda` 将整层 Kimi Delta Attention（KDA）的短卷积（ShortConv1d + SiLU）、L2Norm、衰减门控、
chunk-64 分块线性注意力递推以及门控 RMSNorm 融合为持久化 AscendC megakernel，同时支持单卡（`CP=1`）、
多卡上下文并行（`CP>1`：Ulysses、AllGather、Prefix-Sum）、变长打包序列（`cu_seqlens`）、
定长多 batch（`B>1`）以及与 64-chunk 训练 0-ULP 比特一致的增量 Chunk-Replay 推理。

当前设备算子支持 `ascend910b` 与 `ascend910_93`（`arch22`）；`ascend950` 暂不包含 KDA 设备内核。

## 核心接口

- `MegaKda`：整层 PyTorch `nn.Module`，支持训练（自动注册融合反向 `HyperMegaKdaGrad`）与推理。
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
export CLOSE_MATMUL_K_SHIFT=1        # 保障外围投影跨 batch-size / 跨算子的 0-Bit 确定性
export HYPER_MEGA_KDA_ALIGN_VARLEN=1 # 可选：RL 场景开启非 64 打包变长 & 多卡 CP 端到端 0-ULP 对齐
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

layer = MegaKda(
    hidden_size=2048,
    num_heads=16,
    head_dim=128,
    chunk_size=64,
    gate_lower_bound=-5.0,
    device=device,
)

x = torch.randn(2, 1024, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
y = layer(x)
y.float().square().mean().backward()

layer.release_resources()
```

### 上下文并行（`CP>1`）

支持三种上下文并行模式，通过 `cp_mode` 或默认 `auto` 选择：

- `auto`：`cp_size <= 4` 选择 `allgather`，`cp_size > 4` 选择 `prefix_sum`；若检测到进程已有外部 SHMEM 持有者且头数可整除，自动回退 `ulysses`。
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

layer = MegaKda(
    hidden_size=4096,
    num_heads=32,
    cp_size=world_size,
    cp_rank=rank,
    cp_group=dist.group.WORLD,
    cp_mode="auto",
    device=device,
)

x_local = torch.randn(1, 2048, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
y_local = layer(x_local)
y_local.float().square().mean().backward()

layer.release_resources()
dist.destroy_process_group()
```

同一设备与同一 `cp_group` 下的多层 `MegaKda` 自动共享进程级 SHMEM 缓冲池（引用计数管理），
不再按层重复占用对称堆内存。

### 变长序列打包（Varlen）

当输入为 `B=1`（`[1, S_local, D]` 或 `[S_local, D]`）时，可传入全局边界 `cu_seqlens`
（从 `0` 开始、以 `S_local * cp_size` 结束、单调不减）：

```python
cu_seqlens = [0, 300, 1024, 2048]
y = layer(x_local, cu_seqlens_cpu=cu_seqlens)
```

### 0-ULP 增量 Chunk-Replay 推理

`KdaChunkReplayEngine` 支持任意长度 Prefill（含非 64 倍数和 `L_p < 64`，以及定长 `B>1` 批量 Prefill）
和批量单步/多 token（MTP）Decode：

```python
from hyper_multicore import KdaChunkReplayEngine, KdaChunkReplayPool, MegaKda

layer = MegaKda(hidden_size=2048, num_heads=16, device=device).eval()
pool = KdaChunkReplayPool(max_slots=8, num_heads=16, head_dim=128, device=device)
engine = KdaChunkReplayEngine(layer, pool)
# 也可直接由引擎创建状态池：engine = KdaChunkReplayEngine(layer, max_slots=8)

prompt = torch.randn(1, 113, 2048, device=device, dtype=torch.bfloat16)
prefill_out = engine.prefill(prompt, slot_id=0)

next_tok = torch.randn(1, 2048, device=device, dtype=torch.bfloat16)
decode_out = engine.decode_step(next_tok, slot_indices=[0])
```

## 形状与注意事项

| 项目 | 约束与使用说明 |
| --- | --- |
| 数据类型与精度保护 | 输入与投影权重为 `torch.bfloat16`；支持纯 CPU 构造后 `.to(device)`，调用 `.bfloat16()` / `.half()` 时 `A_log` 与 `dt_bias` 自动保持 `torch.float32` |
| 头数与维度 | `head_dim == 128`，`chunk_size == 64`，`conv_size == 4`，`num_heads` 为正偶数 |
| 序列长度与 Varlen | 无状态前/反向支持任意 `S_local >= 1` 及任意非 64 对齐 `cu_seqlens`（末尾须等于 `S_local * cp_size`；`CP > 1` 且 `S_local < 64` 自动回退 `ulysses`）；有状态 `initial_state`/`return_final_state` 接口要求 `S_local` 为 64 倍数；`B > 1` 定长模式不支持同时传 `cu_seqlens` |
| RL 严格 0-ULP 变长对齐 | 同时设置 `CLOSE_MATMUL_K_SHIFT=1` 与 `HYPER_MEGA_KDA_ALIGN_VARLEN=1` 后，无需 64 边界限制即可自动执行核心层逐样本 Scatter-Pad 与 `CP > 1` 1-Hop 边界移交（支持低秩与全秩门控），实现任意打包变长及多卡 CP 与单条 Decode Rollout 的整层 0-ULP 比特一致 |
| 状态传递参数 | `initial_state` / `conv_state` / `return_final_state` / `ckpt_chunk_idx` 仅用于 `CP=1` 推理（无梯度）；`B=1` 使用 3D `[H, d, d]` 状态，`B > 1` 使用 4D `[B, H, d, d]` 状态 |
| Decode 槽位与显存 | 单次 `decode_step` / `decode_step_device` 禁止重复 `slot_id`；状态池单 slot 显存占用约 **10.65 MB**（`H=32`）或 **21.30 MB**（`H=64`） |
| SHMEM 共享池与流并发 | 默认 `share_pool=True` 时，同一 `(device, cp_group)` 下所有 `MegaKda` 层共享一份引用计数 SHMEM 缓冲池，前提是这些层在同一 NPU stream 上顺序执行（常规 Transformer 训练/推理均满足）；若需在多条 NPU stream 上并发执行不同层，请显式传入 `share_pool=False` 隔离缓冲 |
| 与 MegaMoE 共存（SHMEM） | 当同一进程已有外部 SHMEM 持有者（如 `MegaMoeExperts`）时：`cp_mode="auto"` 在头数可整除时会自动选择零 SHMEM 的 `ulysses`，避免占用 SHMEM 引用计数从而保留 `MegaMoeExperts` 的动态 `shmem.restart()` 扩容能力与独立 EP/CP 组；若显式使用 `allgather`/`prefix_sum`，则要求与外部 SHMEM 使用相同有序进程组，且在 `MegaKda.release_resources()` 释放前不可触发 `shmem.restart()` |
| 资源释放 | 请在调用 `dist.destroy_process_group()` 之前显式调用 `layer.release_resources()`（或别名 `layer.close()`）以释放共享/独立 SHMEM 引用；若未显式释放，进程退出时（`atexit`）会执行尽力而为的兜底清理（不会拦截或阻塞 `ProcessGroup` 销毁）。使用 `retain_graph=True` 时若在第二次 `backward()` 前已释放资源池，将抛出明确 `RuntimeError` |
| 设备侧解码状态同步 | 若直接调用零同步接口 `engine.decode_step_device(...)`，设备侧核函数会在写入前自动校验槽位不重复、边界合法及 `token_offsets` 完整覆盖 `[0, T_total]`；调用方负责维护设备侧 `chunk_pos`，在混用高层 `engine.decode_step(...)` 前需先调用 `pool.sync_chunk_pos_from_device(...)` 同步 CPU 侧游标 |
| 诊断统计 | 当前 `MegaKda` 暂未接入 `MegaKernelDiagnostics` 性能事件采集 |

## MindSpeed-MM 整网训练接入

在基于 FSDP + CP + EP 的整网训练框架（以 MindSpeed-MM 中 `kimi_k3` 模型为例）中接入 `MegaKda` 时，推荐按以下四步实施：

1. **准备算子环境**：在训练使用的 Python 环境中安装与设备、CANN 和 PyTorch 兼容的 MegaKDA wheel。启动训练前加载 wheel 提供的 `set_env.bash`，并确认各 rank 使用同一份算子和自定义 OPP。
2. **保留原生后端开关**：在模型层的 `forward()` 中按配置选择 KDA 实现。MegaKDA 分支接收本 rank 的激活和框架已有的 CP group；框架负责切分序列，适配器使用 CP group 的大小和组内 rank 构造 `MegaKda`，`megakda_cp_mode` 可设为 `prefix_sum` 或 `allgather`。
3. **复用已有训练入口**：向模型配置传入后端和 CP 选项，沿用原有的数据加载、FSDP、EP、重算及优化器配置。训练结束后先释放各层的 MegaKDA 运行时，再释放训练入口持有的 SHMEM 引用与通信组。
4. **验证后端切换**：对照两边使用相同的初始权重、分布式配置和逐步输入。先比较单层输出与梯度，再分别用固定 batch 和逐步随机 batch 跑整网，对比 loss、gradnorm 曲线的相对 L2；吞吐或单步耗时在相同批量、重算和并行配置下单独对照。

### 配置示例

```yaml
model:
  kda_implementation: megakda
  causal_conv1d_implementation: ascendc
  megakda_cp_mode: prefix_sum
```

序列并行度由 `parallel.ulysses_parallel_size` 指定。该训练适配器使用纯序列切分，因此 `ring_attention_size` 和 `kvallgather_parallel_size` 均设为 `1`。切回原生 Torch 对照时，将 `kda_implementation` 和 `causal_conv1d_implementation` 均设为 `eager`。

### 1. 在模型层增加 MegaKDA 分支

以 `mindspeed_mm/fsdp/models/kimi_k3/modeling_kimi_linear.py` 为例：构造时从模型配置读取 `kda_implementation`；在 `KimiDeltaAttention.forward()` 进入原有投影和短卷积流程前检查后端，直接将原始 `hidden_states`、CP group 和序列参数交给适配器，避免提前做投影或序列到头的交换：

```python
ps = get_parallel_state() if dist.is_initialized() else None
if self.kda_implementation == "megakda":
    if ps is None or not ps.is_ulysses_enable():
        raise ValueError("The MegaKDA training adapter requires sequence context parallelism.")
    if ps.ring_attention_size != 1 or ps.kvallgather_parallel_size != 1:
        raise ValueError("The MegaKDA training adapter requires a pure sequence split.")
    from mindspeed_mm.fsdp.ops.kda.megakda import forward_megakda

    return forward_megakda(
        self, hidden_states, ps.get_cp_group(), attention_mask=attention_mask,
        cache_params=cache_params, **kwargs)
```

### 2. 适配层绑定模型权重与运行时资源

以 `mindspeed_mm/fsdp/ops/kda/megakda.py` 为例：原模型继续作为全部参数的唯一持有者，适配器缓存每层的 `MegaKda` 运行时、复用已有线性投影模块，并在 FSDP 每次解分片（含重算）时重新绑定短卷积、归一化和 FP32 门控参数。

运行时通过 `torch.device("meta")` 构造以避免重复分配权重显存；首次调用时仅将非持久化运行时缓冲 `_dummy_x`、`_dummy_varlen_meta` 和 `_dummy_cfg` 实例化到激活所在 NPU（保留在 Meta 上会触发形状推导路径而非实际算子执行）。以下参考适配器面向 BF16、microbatch=1、同头数 Q/K/V、`head_dim=128`、`conv_size=4`、单条无 padding 训练输入；接入变长打包等布局时可按接口透传 `cu_seqlens`：

```python
# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Use the installed MegaKda training module with model-owned FSDP parameters."""

import torch


def forward_megakda(module, hidden_states, group, attention_mask=None, cache_params=None, **kwargs):
    """Bind this invocation's unsharded weights without adding parameter owners."""
    import torch.distributed as dist
    from hyper_multicore.modules.mega_kda import MegaKda
    from hyper_multicore.modules.mega_kda.graph import DUMMY_RUNTIME_CONFIG_BYTES

    if hidden_states.dtype != torch.bfloat16 or hidden_states.device.type != "npu":
        raise ValueError("MegaKDA requires BF16 NPU activations")
    if not torch.is_grad_enabled() or cache_params is not None or hidden_states.shape[0] != 1:
        raise ValueError("This MegaKDA adapter supports microbatch-one differentiable training without cache")
    if module.head_dim != 128 or module.num_k_heads != module.num_heads or module.conv_size != 4:
        raise ValueError("MegaKDA requires matching Q/K/V heads, head_dim=128 and conv_size=4")
    if kwargs.get("cu_seqlens") is not None:
        offsets = kwargs["cu_seqlens"]
        offsets = offsets.detach().cpu().tolist() if isinstance(offsets, torch.Tensor) else offsets
        if tuple(offsets) != (0, hidden_states.shape[1] * dist.get_world_size(group)):
            raise ValueError("MegaKDA currently supports one contiguous document")
    if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
        raise ValueError("MegaKDA currently requires an unpadded document")

    runtime = module.__dict__.get("_megakda_runtime")
    if runtime is None:
        # Factory tensors are meta: no duplicate weights, allocation, or RNG draw.
        # device=None lets the public constructor select the current NPU for its pool.
        mode = getattr(module.config, "megakda_cp_mode", "allgather")
        if mode not in {"allgather", "prefix_sum"}:
            raise ValueError(f"Unsupported MegaKDA state communication mode {mode!r}")
        with torch.device("meta"):
            runtime = MegaKda(
                hidden_size=module.hidden_size, num_heads=module.num_heads,
                head_dim=module.head_dim, conv_size=module.conv_size,
                use_full_rank_gate=module.use_full_rank_gate,
                gate_lower_bound=module.gate_lower_bound,
                rms_norm_eps=module.o_norm.variance_epsilon,
                cp_size=dist.get_world_size(group), cp_rank=dist.get_rank(group),
                cp_group=group, cp_mode=mode, dtype=hidden_states.dtype, share_pool=True,
            )
        # Materialize only the wheel's nonpersistent runtime buffers. A Meta
        # argument would dispatch the fused op to its shape-only implementation.
        device = hidden_states.device
        runtime._dummy_x = torch.zeros_like(runtime._dummy_x, device=device)
        runtime._dummy_varlen_meta = torch.zeros_like(runtime._dummy_varlen_meta, device=device)
        runtime._dummy_cfg = torch.tensor(list(DUMMY_RUNTIME_CONFIG_BYTES), dtype=torch.uint8, device=device)
        for name in ("q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "b_proj", "o_proj"):
            setattr(runtime, name, getattr(module, name))
        gates = ("g_proj",) if module.use_full_rank_gate else ("g_a_proj", "g_b_proj")
        for name in gates:
            setattr(runtime, name, getattr(module, name))
        # The original model remains the sole registered owner of all parameters.
        module.__dict__["_megakda_runtime"] = runtime

    bindings = {
        "q_conv1d_weight": module.q_conv1d.weight,
        "k_conv1d_weight": module.k_conv1d.weight,
        "v_conv1d_weight": module.v_conv1d.weight,
        "A_log": module.A_log.float(), "dt_bias": module.dt_bias.float(),
        "o_norm_weight": module.o_norm.weight,
    }
    for name, tensor in bindings.items():
        if hasattr(runtime, name):
            delattr(runtime, name)
        setattr(runtime, name, tensor)
    module.__dict__["_megakda_calls"] = module.__dict__.get("_megakda_calls", 0) + 1
    try:
        return runtime(hidden_states)
    finally:
        # FSDP rebinds these tensors on every unshard, including checkpoint replay.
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

## 测试与基准

- CPU 单元测试：`python -m pytest tests/ut/modules/test_mega_kda_align.py tests/ut/modules/test_mega_kda_device.py tests/ut/modules/test_mega_kda_graph.py tests/ut/test_multicore_boundary.py -v`
- NPU 回归测试：`python -m pytest tests/torch/test_mega_kda_bwd.py tests/torch/test_mega_kda_heads.py -v`
- 独立基准脚本：`tests/torch/benchmark_mega_kda.py` 与 `tests/torch/benchmark_mega_kda_bwd.py`
