# MegaKDA（Ascend 950DT / Arch35）

`MegaKda` 在 Ascend 950DT（`arch35 / DAV_3510`）上以单次 AIMix 持久核执行 Kimi Delta Attention（KDA）整段非 Linear 训练计算：将 Q/K/V 短卷积与 SiLU 激活、KDA 分块正反向递推、跨卡上下文并行（CP）状态交换与归并、输出 Gated-RMSNorm 及 Beta Sigmoid 反向统一组织在同一持久核内，外围保持 `BSND/TND`（token-major）零转置衔接。

已有注意力层只需替换分块注意力时，可从[纯注意力入口](#只执行分块注意力)开始。保留模型原有短卷积时，见[外置卷积接入整网训练](#外置卷积接入整网训练)。详细架构设计与实测评估见 [MegaKDA 设计文档](design/mega_kda_design.md)。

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
默认 `beta_mode="scalar"`，`beta` 的最后一维为 H。构造 `MegaKda` 时指定 `beta_mode="channel"` 可启用逐通道 beta，最后一维为 H*D。两种模式的其他维度均与 q 一致，输入为 BF16 logits。逐通道模式支持双低秩 F/G 投影。非连续输入会在入队前连续化。
默认要求 S 为正，启用上下文并行时每个 rank 至少提供 3 个 token。若传入卷积初态且所有文档均为空，允许 S 为 0，返回空输出，反向梯度均为零。
可选的 `cu_seqlens` 为全局文档边界，从 0 到 `S * cp_size`，所有 rank 传相同内容。默认要求严格递增。传入卷积初态时允许相邻边界相同，表示空文档。

三个深度卷积权重各有 `H*D` 行、4 个抽头，可保留单例输入通道。
归一化权重为 `[D]`。这些权重均使用 BF16。
`A_log` 为 `[H]`、`dt_bias` 为 `[H*D]`，两者必须保留 FP32。
对整个模块调用 `.bfloat16()` 会破坏这两个参数的类型约定。
构造模块时直接指定 NPU 设备并使用默认 dtype 即可。

已在外部生成衰减门 `g` 时，提供 `g_out` 或同时提供 `hidden_states` 和 `g_proj_weight`，两种方式互斥。
后者融合 G 投影，输入宽度为 K，权重形状为 `[H*D, K]`。
可选的 `o_proj_weight` 为 `[N, H*D]`，将返回值的最后一维变为 N。
训练支持 `save` 和 `recompute`。关闭梯度或没有任何可求导输入和参数时使用推理路径。

**可选的 Q/K/V 卷积初态**

`MegaKda.forward(initial_state=...)` 接受三元组 `(q_history, k_history, v_history)`。每个张量与输入同设备，使用 FP32，形状为 `[N, 4, H*128]`。也可沿第 1 维堆叠成一个 `[N, 3, 4, H*128]` 的张量。N 是全局文档数，包括空文档。省略 `cu_seqlens` 时 N 为 1。

每篇文档的第 0 行为占位行，算子仅读取第 1～3 行。三行依次对应卷积之前的三个原始 token，从旧到新。初态只参与卷积，`MegaKdaChunk` 的注意力矩阵初态使用独立接口。

```python
# 两篇文档，Q/K/V 的最后一维均为 H*128
states = tuple(torch.zeros(2, 4, H * 128, dtype=torch.float32, device=q_p.device,
                           requires_grad=True) for _ in range(3))
bounds = (0, 64, S * core.cp_size)
y = core(q_p, k_p, v_p, g_p, b_p, go_p, cu_seqlens=bounds, initial_state=states)
d_initial_state = torch.autograd.grad(y, states, grad_outputs=torch.ones_like(y))
```

使用 `loss.backward()` 时可从三个叶张量的 `.grad` 取得相同形状的 FP32 梯度。占位行和空文档梯度均为零。需要零初态处的梯度时，请显式传入可求导的零张量。省略 `initial_state` 会沿用现有卷积路径。带初态时，前向按 FP32 累加，反向按参考卷积约定先将激活前的值舍入到 BF16，再以 FP32 计算 SiLU 导数。

CP 模式下所有 rank 传入相同的全局初态。文档跨卡时，后续卡优先使用前卡真实 token 补齐窗口。若前卡只有 1 或 2 个该文档的 token，仍从显式初态补足余下位置。反向通过现有 Halo 将跨卡贡献返回，只有包含文档起点的 rank 保留该文档的初态梯度。需要在每个 rank 获取全部文档的梯度时，由调用方对这些梯度做一次 CP 组求和。`reduce_param_grads` 只控制参数梯度。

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

## 只执行分块注意力

已经在外部完成卷积的模型可以用 `MegaKdaChunk`。它接受 Q、K、V、衰减门和 beta，返回注意力输出与可选终态。卷积、输出门、RMSNorm 和全部投影由调用方负责。模块自身没有可训练参数。前反向缓存由 autograd 管理，调用方无需传递其他算子的内部缓存。

以下示例使用逐通道 beta、两个非空文档和一个空文档。输入和权重都保留梯度，终态可直接参与损失计算。

```python
import torch
import torch_npu
from hyper_multicore.modules.mega_kda import MegaKdaChunk

device = torch.device("npu:0")
torch.npu.set_device(device)
T, H, D = 512, 32, 128
chunk = MegaKdaChunk(H, device=device)
q, k, v, g, beta = [
    torch.randn(T, H, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    for _ in range(5)
]
a_log = torch.zeros(H, device=device, dtype=torch.float32, requires_grad=True)
bias = torch.zeros(H * D, device=device, dtype=torch.float32, requires_grad=True)
h0 = torch.zeros(3, H, D, D, device=device, dtype=torch.float32, requires_grad=True)
out, ht = chunk(
    q, k, v, g, beta, a_log=a_log, dt_bias=bias, scale=D ** -0.5,
    layout="TND", cu_seqlens=(0, 191, 191, T), initial_state=h0,
    return_output_final_state=True, enable_recompute=True,
)
(out.float().square().mean() + ht.square().mean()).backward()
```

| 项目 | 约定 |
| --- | --- |
| 布局 | Q、K、V 为同形状 BF16 张量。支持 `TND`、`NTD`、`BSND` 和 `BNSD`，其中 N 表示头数 H。优先使用 token 在前的布局。D 为 128，分块大小为 64。 |
| 衰减门和 beta | `g` 与 Q 同形状。逐通道 beta 与 Q 同形状，标量 beta 省略末尾 D。支持 BF16 或 FP32。输入为预处理前的值时，内部执行 Q/K 归一化和 beta 的 sigmoid。 |
| 参数与缩放 | 内部预处理需要 FP32 的 `a_log[H]`，可选 FP32 的 `dt_bias[H*D]` 或 `dt_bias[H,D]`。默认 `scale=1.0`，需要标准缩放时显式传入 `D ** -0.5`。 |
| 门控选项 | `lower_bound` 默认为 -5，传入 `None` 使用 softplus。`allow_neg_eigval=True` 将有效 beta 乘 2。FP32 辅助输入、softplus 和标量 beta 的双倍模式使用外部预处理。 |
| 外部预处理 | 传入 `fuse_preprocess_in_kernel=False` 时，调用方提供已归一化的 Q/K、逐步对数衰减量和有效标量 beta，省略 `a_log` 与 `dt_bias`。逐通道模式若在外部预处理，需先用 `sqrt(beta_eff + 1e-10)` 同时缩放 K 和 V，再传入全 1 的标量 beta。 |
| 文档边界 | `cu_seqlens` 为从 0 到全局 token 数的非递减整数序列。可传 Python 序列或 CPU 整数张量。可选 `chunk_indices` 按文档号和文档内块号成对展平。多批次定长输入各自独立，传入边界时须先展平批次。 |
| 初态与终态 | 单卡可提供 FP32 的 `initial_state[文档数,H,D,D]`。空文档的终态沿用初态，未提供初态时为零。默认返回 `(out, None)`。启用 `return_output_final_state` 后返回 FP32 终态。 |
| 训练 | `enable_recompute=True` 为默认值，可设为 `False` 以保存中间结果。使用 `torch.no_grad()` 执行推理。参数梯度始终为本卡贡献，需由框架按训练拓扑统一归约。 |

多卡调用时显式传入 `cp_size`、`cp_rank` 和 `cp_group`。每张卡持有一个等长的连续分片，批次为 1，所有卡传入相同的全局文档边界。状态由 CP 协议管理，此时不能传入初态或请求显式终态。纯注意力不需要卷积的三个历史 token，可以处理每卡仅 1 或 2 个 token 的分片。

同组同头数的 `MegaKdaChunk` 与 `MegaKda` 可共用通信区。此时两者采用相同的状态通信策略，整层设置 `reduce_param_grads=False`，各 rank 的调用顺序保持一致。状态交换和卷积边界交换分别计数，跳过卷积的调用只推进状态交换。

### 外置卷积接入整网训练

用 `MegaKdaChunk` 替换原有分块注意力及其 CP 状态交换。模型保留 Q/K/V 投影、因果卷积与 SiLU、F/G 和 beta 投影、Gated RMSNorm 及 O 投影。F 产生传给注意力的衰减门 `g`，G 产生传给 `o_norm` 的输出门。两路不能互换。

以下以 MindSpeed-MM 的 FSDP 训练路径中使用的 `KimiDeltaAttention` 为例。现有 `kda_implementation="megakda"` 调用含卷积的 `MegaKda`。要使用示例中的 `kda_implementation="megakda_chunk"`，需先在框架侧新增这个选项和对应的调用分支。

1. 在 `mindspeed_mm/fsdp/models/kimi_k3/__init__.py` 的 `kda_implementation` 校验中加入 `megakda_chunk`。在同目录 `modeling_kimi_linear.py` 的 `KimiDeltaAttention.forward` 中，先分派这个分支，再处理原有状态 CP 和 Ulysses 分支。MLA 保持原路径。
2. 选定本地 NPU 并初始化并行组后，每层调用一次 `init_chunk(self, group)`。CP1 传 `None`，多卡传 `ps.get_cp_group()`。按组内 rank 顺序连续等分 token，每卡保留全部头。使用 `cp_mode="auto"` 时由模块选择[状态通信策略](#通信策略)，无需再调用 `allgather_chunk_kda` 或做 Ulysses 换轴。
3. 在新分支中调用下方的 `forward_chunk(self, hidden_states, bounds)`。示例使用无 padding 的 BF16 训练输入 `[1, S, hidden_size]`，Q/K/V 头数相同，D 为 128，卷积核宽度为 4。外置卷积选用 `causal_conv1d_implementation="ascendc"`，不走单步解码和推理缓存路径。

**先确认变长边界的参数名**。MindSpeed-MM 的 `test/kimi-k3-fg-overlap` 分支在切分序列前从全局 `position_ids` 生成 `cu_seq_lens_q`，此时 `cu_seqlens` 可能为 `None`。仅读取后者会把多篇文档当作一篇，短卷积和注意力状态都会越过文档边界。可以用下面的函数取出全局边界，再把返回值作为 `bounds` 传给 `forward_chunk`。

```python
def kda_bounds(kwargs):
    bounds = kwargs.get("cu_seqlens")
    if bounds is None:
        bounds = kwargs.get("cu_seq_lens_q")
    return bounds
```

KDA 自注意力的 Q、K 应使用相同边界。定长单文档的 `(0, S * cp_size)` 可简化为 `None`。若训练数据已经打包，却未收到任一参数，应先修复上游透传。验证变长训练时，在每层首次前向和重算中核对边界与原始文档长度一致，仅比较 loss 可能遗漏跨文档污染。

下面沿用模型已有的投影、短卷积和输出归一化模块。

```python
import torch
import torch.distributed as dist
import torch.nn.functional as F
from hyper_multicore.modules.mega_kda import MegaKdaChunk, slice_global_cu_seqlens
from mindspeed_mm.fsdp.ops.kda.allgather_cp import convolution_halo


def init_chunk(layer, group):
    layer.kda_chunk = MegaKdaChunk(
        layer.num_heads, cp_group=group, cp_mode="auto",
        cp_size=dist.get_world_size(group) if group is not None else 1,
        cp_rank=dist.get_rank(group) if group is not None else 0,
    )


def convolve_qkv(layer, x, cu_seqlens):
    chunk = layer.kda_chunk
    local_cu, continues, _, _ = slice_global_cu_seqlens(
        cu_seqlens, seq_local=x.size(1), cp_size=chunk.cp_size, cp_rank=chunk.cp_rank,
    )
    qkv = [proj(x) for proj in (layer.q_proj, layer.k_proj, layer.v_proj)]
    prefix = 0
    if chunk.cp_size > 1:
        prefix = layer.conv_size - 1
        # 只发送末篇文档的投影值，历史不足时在左侧补零。
        count = prefix if local_cu is None else min(prefix, local_cu[-1] - local_cu[-2])
        tail = torch.cat([p[:, -count:] for p in qkv], dim=-1)
        halo = convolution_halo(F.pad(tail, (0, 0, prefix - count, 0)), chunk.cp_group, prefix)
        if not continues:
            halo = halo * 0  # 新文档清空历史，保留集体通信的反向路径
        qkv = [torch.cat((h, p), dim=1) for h, p in zip(halo.chunk(3, dim=-1), qkv)]
        if local_cu is not None:
            local_cu = [0] + [end + prefix for end in local_cu[1:]]

    result = []
    for p, conv in zip(qkv, (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)):
        y, _ = conv(x=p, cu_seqlens=local_cu, output_layout="BNSD")
        result.append(y[:, :, prefix:, :].transpose(1, 2).contiguous())
    return result


def forward_chunk(layer, x, cu_seqlens=None, *, recompute=True):
    q, k, v = convolve_qkv(layer, x, cu_seqlens)
    g = layer.f_b_proj(layer.f_a_proj(x)).reshape_as(q)
    beta = layer.b_proj(x)
    out, _ = layer.kda_chunk(
        q, k, v, g, beta, a_log=layer.A_log.float(), dt_bias=layer.dt_bias.float(),
        layout="BSND", cu_seqlens=cu_seqlens, scale=layer.head_dim ** -0.5,
        lower_bound=layer.gate_lower_bound, fuse_preprocess_in_kernel=True,
        enable_recompute=recompute,
    )
    go = layer.g_proj(x) if layer.use_full_rank_gate else layer.g_b_proj(layer.g_a_proj(x))
    out = layer.o_norm(out, go.reshape_as(out))
    return layer.o_proj(out.flatten(2))
```

**多卡卷积使用本地边界，注意力使用全局边界**。定长单文档传 `None`。变长时在数据准备阶段生成全局 `cu_seqlens`，各层复用同一份 CPU 元数据。示例中的卷积分片函数要求边界严格递增，含空文档时先去掉重复边界。多卡单跳卷积要求每卡至少 3 个 token。所有 rank 都要参与卷积历史交换，反向由 `convolution_halo` 把梯度送回投影所在的 rank。

例如 CP2、每卡 8 个 token，全局边界为 `(0, 6, 11, 16)`。rank 1 的本地边界为 `(0, 3, 8)`。前一张卡只有 2 个 token 属于跨卡文档，因此卷积历史为一个零向量和全局下标 6、7 的投影。拼接后卷积使用 `(0, 6, 11)`。裁掉 3 个前缀输出后，传给 `MegaKdaChunk` 的仍是原始全局边界 `(0, 6, 11, 16)`。

**训练与验证**。外置卷积已包含 SiLU。示例将卷积输出整理为 `[1, S, H, 128]`，传入未经激活的 F 和 beta 投影，避免重复做 Q/K 归一化、衰减门变换或 beta sigmoid。变长输入也可使用这里的 `BSND` 布局。

- 模型继续持有所有参数，`A_log` 和 `dt_bias` 保留 FP32。两者的梯度是本卡贡献。FSDP 归约组覆盖 CP 时由框架统一归约一次，跳过整层兼容路径的 `_CpSumForFsdp` 和额外的 CP 求和。
- 先用 CP1 对齐原实现的输出、输入梯度与参数梯度，再用 CP8 检查定长、文档跨卡和文档恰好在卡间结束的场景。固定权重、输入和上游梯度，重点核对分片开头 3 个 token 的输出及前卡尾部梯度。分别验证 `recompute=False`（save）和 `True`（recompute），最后核对整网 loss。
- 所有 rank 完成反向后，在销毁进程组前按[资源与退出](#资源与退出)调用 `FsCpShmemPool.release_all()`。

## 通信策略

在 HCCL 进程组初始化后创建 CP 模块。单机验证范围为 CP1、2、4、8。

`MegaKda` 通过 `cp_group` 选择进程组。只传进程组时自动推断大小与组内 rank。
显式传 `cp_size` 和 `cp_rank` 时，两者需要与实际组一致。多卡省略组时使用 WORLD。
CP 大小为 1 到 128 之间的 2 的幂。CP1 不通信。
`num_cube_cores` 可省略，显式值必须与设备实际启动核数一致。

状态交换只覆盖同一文档实际跨越的连续 rank。文档恰好在分片边界结束时，两侧无需为该文档交换状态。
单卡内的文档跳过跨卡状态计算与归并。定长输入视作一个跨全组的文档。卷积边界和参数梯度仍按各自的协议处理。

| cp_mode | 跨卡状态交换 |
| --- | --- |
| `auto` | 每个文档单独选择。跨 2 到 8 卡且向量工作者数不少于文档覆盖的卡数时使用 Direct AllGather，其他跨卡文档使用倍增 PrefixSum |
| `allgather` | 强制按文档直接交换。要求整个 CP 组不超过 8 卡，且向量工作者数不少于全组卡数 |
| `prefix_sum` | 强制按文档做倍增扫描并传递最终状态。仅跨两卡的文档只需最后一跳 |

同一组可以在 `auto` 下随文档边界改变状态交换方式，无需释放通信池。所有 rank 都要使用相同的全局文档边界和分片长度。

启用内部参数归约时，CP 不超过 8 且向量工作者总数至少为 CP 的两倍时使用 Direct AllGather 并按 rank 顺序求和。
其他配置使用 Butterfly AllReduce。H 不超过 64 时融合打包与归约，较大头数单独打包。
同一进程组内所有 rank 需要按相同顺序使用相同的头数和策略。
改变序列长度或训练保存模式不会切换参数协议。同组同头数的层共享通信池，切换参数归约方式前需完成所有反向，并在所有 rank 上调用下节的 `release_all()`。

## 资源与退出

首次建池会检查各 peer 的 MTE 可达性，缺失时全组在训练内核启动前报错。
独占目标队列的批量传输仅在该 peer 支持 UDMA 且至少有两个可用 QP 时使用双 QP。
单 QP、纯 MTE 和多工作者并发写同一 peer 的路径使用 MTE。
跨卡状态接收方在同一条流上完成上一轮读取后，向本轮发送方发布可写代次。卷积边界和参数梯度仍在接收方消费完成后发送 ACK。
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
