# MegaKDA（Ascend 950DT / Arch35）

`MegaKda` 在 Ascend 950DT（`arch35 / DAV_3510`）上以单次 AIMix 持久核执行 Kimi Delta Attention（KDA）整段非 Linear 训练计算：将 Q/K/V 短卷积与 SiLU 激活、KDA 分块正反向递推、跨卡上下文并行（CP）状态交换与归并、输出 Gated-RMSNorm 及 Beta Sigmoid 反向统一组织在同一持久核内，外围保持 `BSND/TND`（token-major）零转置衔接。

详细架构设计与实测评估见 [MegaKDA 设计文档](design/mega_kda_design.md)。

## 职责边界与支持范围

- **硬件与软件要求**：Ascend 950DT（`arch35 / DAV_3510`），CANN 9.2.2，上游算子源码锁定 `flashserve/flash-linear-attention-npu`（分支 `v26.11.0`，Tag `v26.11.0-release`，版本 `26.11.0`，`commit: b2155d74d3e925c540c4b80d27e8d75846549214`）与 `cann/catlass`（`41bf90da65`）。
- **数据类型**：纯 BF16 激活与权重训练，关键门控、状态递推与参数归约在核内保持 FP32 累加。
- **输入布局**：支持 2D `[S, H*D]` 与 3D `[1, S, H*D]`（token-major），同时支持定长序列（`cu_seqlens=None`）与非 64 对齐变长打包序列（传入 `cu_seqlens`）。
- **激活保存模式**：
  - `save_mode="save"`：保存前向中间状态，追求最低训练步耗时；
  - `save_mode="recompute"`：释放部分前向中间张量并在反向核内重算，以显存换算力。
- **上下文并行（Context Parallel）**：支持 2 的幂次规模 `cp_size`（`CP=1` 单卡；`CP=2/4/8` 采用 1-hop Dual-QP UDMA SHMEM + Fixpipe `L0C→UB` 直通 MIX 状态归并；`CP=16..128` 采用 $O(\log \text{CP})$ 倍增前缀和）。
- **投影层衔接**：默认外部 `nn.Linear` 投影（`q_proj`、`k_proj`、`v_proj`、`f_a_proj`、`f_b_proj`、`b_proj`、`g_proj`、`o_proj`）与 `MegaKda` 解耦；亦提供可选核内纯 BF16 `g_proj_weight` / `o_proj_weight` 融合参数。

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

### 分布式上下文并行（CP > 1）

在 `torch.distributed`（HCCL）初始化后创建 CP 模块。仅传 `cp_group` 会按组推导规模和组内 rank。显式指定 `cp_size > 1` 时，`cp_rank` 必须与实际组内 rank 一致，省略组时使用 WORLD。最终规模须为 1 到 128 之间的 2 的幂。单机 8 卡验证仅覆盖 CP1/2/4/8。

CP 模式下每卡长度一致且至少为 3，宽度 4 的因果卷积从相邻 rank 获取 3 个历史 token。变长输入传入**全局** `cu_seqlens`，末段只有 1 或 2 个 token 时，反向只向该文档的本地位置累加梯度。

**训练梯度约定**　模块内部已对 Q/K/V 卷积权重、`A_log`、`dt_bias`、`o_norm_weight` 六项梯度按 CP 组求和。融合 G/O 投影时，调用方传入的 `g_proj_weight`、`o_proj_weight` 仍返回局部梯度。使用复制权重时，上层在更新前对这两项各做一次 CP 求和，避免对内部六项重复求和。数据并行归约和损失缩放由训练框架管理。

进程组销毁前，所有参与者结束设备及远端访问后再调用 `FsCpShmemPool.release_all()`。对称堆按首次使用的规格创建，多种头数共用同一组时须预留足够容量。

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
