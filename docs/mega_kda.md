# MegaKDA（Ascend 950DT / Arch35）

`MegaKda` 在 Ascend 950DT（`arch35 / DAV_3510`）上以单次 AIMix 持久核执行 Kimi Delta Attention（KDA）整段非 Linear 训练计算：将 Q/K/V 短卷积与 SiLU 激活、KDA 分块正反向递推、跨卡上下文并行（CP）状态交换与归并、输出 Gated-RMSNorm 及 Beta Sigmoid 反向统一组织在同一持久核内，外围保持 `BSND/TND`（token-major）零转置衔接。

详细架构设计与实测评估见 [MegaKDA 设计文档](design/mega_kda_design.md)。

硬件与软件要求为 Ascend 950DT（`arch35 / DAV_3510`），CANN 9.2.2，上游算子源码锁定 `flashserve/flash-linear-attention-npu`（分支 `v26.11.0`，Tag `v26.11.0-release`，版本 `26.11.0`，`commit: b2155d74d3e925c540c4b80d27e8d75846549214`）与 `cann/catlass`（`41bf90da65`）。

## 构建参数

构建 `arch35` 算子包时，需通过 `--fla-npu-source` 与 `--catlass-source`（或对应环境变量 `HP_FLA_NPU_SOURCE`、`HP_CATLASS_SOURCE`）指定锁定版本的本地源码目录，其余构建步骤遵循 [构建与安装](build.md)。

## 基本用法

```python
import torch
import torch_npu

from hyper_multicore.modules.mega_kda import MegaKda

device = torch.device("npu:0")
torch.npu.set_device(device)

# H、D、S 分别为注意力头数、单头维度与本地序列长度
H, D, S = 32, 128, 512
core = MegaKda(
    num_heads=H,
    head_dim=D,
    save_mode="save",  # 可选 "save" 或 "recompute"
    cp_size=1,
    cp_rank=0,
    cp_group=None,
    device=device,
)

# 外部投影输出（token-major BF16）
q_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
k_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
v_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
g_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
b_p = torch.randn(1, S, H, device=device, dtype=torch.bfloat16, requires_grad=True)
go_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)

# 定长：cu_seqlens=None；变长：传入全局（或单卡）累计长度序列，如 [0, ..., S]
out = core(q_p, k_p, v_p, g_p, b_p, go_p, cu_seqlens=None)
loss = out.float().square().mean()
loss.backward()
```

## 输入和梯度

令 H 为头数，D 固定为 128，S 为本卡序列长度。输入都在同一 NPU 上。
`q`、`k`、`v`、`g` 和 `g_out` 为 BF16，形状为 `[S, H*D]` 或 `[1, S, H*D]`。
`beta` 的最后一维为 H，其他维度与 q 一致。非连续输入会在入队前连续化。
S 必须为正，启用上下文并行时每个 rank 至少提供 3 个 token。
可选的 `cu_seqlens` 为全局文档边界，严格递增，从 0 到 `S * cp_size`，所有 rank 传相同内容。

三个深度卷积权重各有 `H*D` 行、4 个抽头，可保留单例输入通道。
归一化权重为 `[D]`。这些权重均使用 BF16。
`A_log` 为 `[H]`、`dt_bias` 为 `[H*D]`，两者必须保留 FP32。
对整个模块调用 `.bfloat16()` 会破坏这两个参数的类型约定。
构造模块时直接指定 NPU 设备并使用默认 dtype 即可。

已在外部生成衰减门 `g` 时，提供 `g_out` 或同时提供 `hidden_states` 和 `g_proj_weight`，两种方式互斥。
后者融合 G 投影，输入宽度为 K，权重形状为 `[H*D, K]`。
可选的 `o_proj_weight` 为 `[N, H*D]`，将返回值的最后一维变为 N。
训练支持 `save` 和 `recompute`。关闭梯度或没有任何可求导输入和参数时使用推理路径。

**双低秩投影**。输入 `x` 为 BF16，形状为 `[S, K]` 或 `[1, S, K]`。F、G 各自先投影到 128 维，再扩展至 `H*128`。两路均无偏置。按 PyTorch Linear 顺序传入权重，A 形状为 `[128, K]`，B 为 `[H*128, 128]`。Q/K/V、beta 与 O 保留在外部。

```python
y = layer(q, k, v, None, beta, hidden_states=x,
          low_rank_gate_weights=(f_a.weight, f_b.weight, g_a.weight, g_b.weight))
y = o_proj(y)
```

此时不可再传入已计算的门值、`g_proj_weight` 或 `o_proj_weight`。四个权重的梯度均为本地贡献。CP 训练中，F 在 A1 之前完成，G 的扩展与前向状态交换并行。反向将已就绪的 G 梯度安排在状态交换时计算，F 梯度在 A6 后与短卷积反向并行。两路对输入的梯度在返回前相加。

构造 `MegaKda` 时用 `reduce_param_grads` 指定三个卷积权重、归一化权重、`A_log` 和 `dt_bias` 的梯度归约方式。

- 默认值 `True` 保留算子内部的 CP 求和。调用方应避免再次累加同一 CP 组的梯度。
- 当 FSDP 的参数归约组覆盖整个 CP 组时，设置 `reduce_param_grads=False`。算子只写回本卡的参数梯度，由框架统一归约。移除额外的 CP 求和及其对应的除以 CP 大小的补偿，保留框架原有的损失缩放。

两种模式下，调用方持有的 G/O 投影权重都返回本卡贡献，由调用方跨 CP 归约一次。状态交换和卷积边界通信始终按序列依赖执行。

## 通信策略

在 HCCL 进程组初始化后创建 CP 模块。单机验证范围为 CP1、2、4、8。

`cp_group` 选择进程组。只传进程组时自动推断大小与组内 rank。
显式传 `cp_size` 和 `cp_rank` 时，两者需要与实际组一致。多卡省略组时使用 WORLD。
CP 大小为 1 到 128 之间的 2 的幂。CP1 不通信。
`num_cube_cores` 可省略，显式值必须与设备实际启动核数一致。

| cp_mode | 跨卡状态交换 |
| --- | --- |
| `auto` | CP 不超过 8 且每个 rank 至少能分到一个向量工作者时使用 Direct AllGather，其他配置使用倍增 PrefixSum |
| `allgather` | 显式要求 Direct AllGather，超出上述范围会报错 |
| `prefix_sum` | 强制走倍增扫描和最终一跳，包括 CP2 |

启用内部参数归约时，CP 不超过 8 且向量工作者总数至少为 CP 的两倍时使用 Direct AllGather 并按 rank 顺序求和。
其他配置使用 Butterfly AllReduce。H 不超过 64 时融合打包与归约，较大头数单独打包。
同一进程组内所有 rank 需要按相同顺序使用相同的头数和策略。
改变序列长度或训练保存模式不会切换参数协议。同组同头数的层共享通信池，切换参数归约方式前需完成所有反向，并在所有 rank 上调用下节的 `release_all()`。

## 资源与退出

首次建池会检查各 peer 的 MTE 可达性，缺失时全组在训练内核启动前报错。
独占目标队列的批量传输仅在该 peer 支持 UDMA 且至少有两个可用 QP 时使用双 QP。
单 QP、纯 MTE 和多工作者并发写同一 peer 的路径使用 MTE。接收方消费完成后发送 ACK。
前向与反向各使用两个接收区，代次即将超出 int32 时全组排空并重置。

同一模块在每台设备上固定使用一条流。`share_pool=True` 允许同设备同流的层复用临时工作区。
`share_pool=False` 为本层保留独立临时工作区。反向需要保存的激活始终独立分配。
相同组和头数的对称通信区仍要求串行使用同一条流。
首次建池确定堆预算。每次新增头数规格前，各 rank 会核对剩余容量与收发区的总需求。
容量不足时全组拒绝新增规格，已建的池仍可使用，运行中不会自动扩堆。
例如先建 H32 的默认 512 MiB 堆无法同时容纳 H96。可在所有反向完成后集体释放，再按需优先建较大的规格。

训练完成后，所有 rank 在销毁进程组前调用以下清理接口。切换实际状态协议前同样需要完成全部反向并集体释放旧池。

```python
from hyper_multicore.modules.mega_kda import MegaKda
from hyper_multicore.modules.mega_kda.cp_shmem import FsCpShmemPool

core = MegaKda(
    num_heads=H,
    head_dim=D,
    save_mode="save",
    cp_size=world_size,
    cp_rank=rank,
    cp_group=cp_group,
    device=device,
)
# 训练结束或销毁进程组前释放 SHMEM 资源
FsCpShmemPool.release_all()
```
