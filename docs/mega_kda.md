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

- `auto`：`cp_size <= 4` 选择 `allgather`，`cp_size > 4` 选择 `prefix_sum`。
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

## 形状与约束

| 项目 | 约束说明 |
| --- | --- |
| 数据类型 | 输入与投影权重为 `torch.bfloat16`；`A_log` 与 `dt_bias` 保持 `torch.float32` |
| 头数与维度 | `head_dim == 128`，`chunk_size == 64`，`conv_size == 4`，`num_heads` 为正偶数 |
| 序列长度 | `S_local > 0` 且为 `64` 的整数倍；`B > 1` 定长模式不支持同时传 `cu_seqlens` |
| 状态传递参数 | `initial_state` / `conv_state` / `return_final_state` / `ckpt_chunk_idx` 仅用于 `CP=1` 推理（无梯度） |
| SHMEM 共享池与流并发 | 默认 `share_pool=True` 时，同一 `(device, cp_group)` 下所有 `MegaKda` 层共享一份引用计数 SHMEM 缓冲池，前提是这些层在同一 NPU stream 上顺序执行（常规 Transformer 训练/推理均满足）；若需在多条 NPU stream 上并发执行不同层，请显式传入 `share_pool=False` 隔离缓冲 |
| 资源释放 | 结束前调用 `layer.release_resources()`（或别名 `layer.close()`）以释放共享/独立 SHMEM 引用 |

## 测试与基准

- CPU 单元测试：`python -m pytest tests/ut/modules/test_mega_kda_graph.py tests/ut/test_multicore_boundary.py -v`
- NPU 回归测试：`python -m pytest tests/torch/test_mega_kda_bwd.py tests/torch/test_mega_kda_heads.py -v`
- 独立基准脚本：`tests/torch/benchmark_mega_kda.py` 与 `tests/torch/benchmark_mega_kda_bwd.py`
