# MegaKDA 整层 AscendC 融合算子设计、优化全记录与评测报告

> **项目仓库**：`/home/qinhaibo/code/hyper-multicore-gemini`（基于 `mindspore-ai/hyper-multicore`）
> **测试硬件**：Ascend 910B3（`ascend910b` / `dav-2201`，20 AIC + 40 AIV，64 GB HBM）
> **软件栈**：CANN 9.2.0（`/home/qinhaibo/Ascend/cann-9.2.0`）、PyTorch 2.9.0 + `torch_npu` 2.9.0.post9、Conda `hyper-multicore-gemini`（Python 3.12）
> **精度极限标杆**：MindSpeed-MM 原生 Eager 实现（`chunk_kda_naive.py` + `KimiDeltaAttention`）
> **性能基线标杆**：MindSpeed-MM 整层 KDA（基于 `fla_npu` AscendC 版本 + HCCL CP）
> **最终版本**：**MegaKDA-v7 前向（3-Phase L2-Resident）+ `HyperMegaKdaGrad` 完整自研融合反向（4-Phase L2-Ring + Cube Diag-16 + 反向 SHMEM 状态传递）**

---

## 1. 项目背景、目标与基线拆解

### 1.1 整层 KDA 计算链路

MindSpeed-MM 中的 `chunk_kda_naive.py` 仅包含线性注意力核心 `chunk_kda` 递推，而实际大模型（如 Kimi-K3 / GLM5-Next 的 `KimiDeltaAttention`）的完整前向一层包含 6 大串联阶段：

1. **输入线性投影**：`q_proj`、`k_proj`、`v_proj`、`b_proj`（beta）、低秩衰减门控 `f_a_proj → f_b_proj`、输出门控 `g_a_proj → g_b_proj`（或全秩 `g_proj`）。
2. **上下文并行（CP）前置通信（仅 `CP > 1`）**：传统方案（Ulysses）需通过 HCCL All-to-All #1 将 `q/k/v/g/beta` 从 `[B, S_local, H, d]` 转为 `[B, S_full, H_local, d]`。
3. **短因果深度卷积 + 激活**：对 `q / k / v` 执行 `kernel_size=4` 的 `ShortConv1d + SiLU`。
4. **核心 `chunk_kda`（块大小 `C = 64`）**：
   - `Q / K` L2Norm；
   - `beta = sigmoid(beta_raw)` 与 log-space 衰减门控 `kda_gate`（支持 `lower_bound=-5.0` 与 `lower_bound=None` 两种模式）；
   - Chunk 内构造严格下三角矩阵 $A_{kk}$ 与下三角矩阵 $A_{qk}$，执行单位下三角求逆 $(I + A_{kk})^{-1}$，并通过 WY 变换得到 $u = A_{\text{inv}} v_\beta$ 与 $w = A_{\text{inv}} k_{\beta g}$；
   - Chunk 间维护 FP32 状态矩阵 $H_c \in \mathbb{R}^{d \times d}$ 的 Delta-Rule 递推并计算注意力输出 $O_{\text{attn}}$：
     $$v_{\text{new}, c} = u_c - w_c H_c, \qquad H_{c+1} = \operatorname{diag}(e^{g_{c,\text{last}}}) H_c + k_{g,c}^T v_{\text{new}, c}$$
     $$O_c = q_{g,c} H_c + A_{qk, c} v_{\text{new}, c}$$
5. **CP 后置通信（仅 `CP > 1`）**：Ulysses 需通过 HCCL All-to-All #2 将 `O_attn` 还原为 `[B, S_local, H, d]`。
6. **输出门控归一化与投影**：`RMSNorm(O_attn, w_norm, eps) * sigmoid(g_out)` + `o_proj`。

### 1.2 核心目标

| 维度 | 验收标准 | 最终达成情况 |
| :--- | :--- | :--- |
| **精度对齐** | 尽量零误差对齐 `chunk_kda_naive.py` 与 `fla_npu`（BF16 合理误差内） | 全场景 `cos >= 0.99996638`，`max_abs <= 9.77e-4`（`D=2048`），与 `fla_npu` 同处 BF16 舍入极限 |
| **`CP=1` 性能** | 整层较 `fla_npu` 提升 **>= +10%**（`>= 1.10×`） | **2K `+54.4%` (`1.54×`)** / **4K `+42.2%` (`1.42×`)** / **8K `+33.7%` (`1.34×`)** |
| **`CP=2 / 4` 性能** | 整层较 `fla_npu` 提升 **>= +20%**（`>= 1.20×`），覆盖 2K~32K | **`CP=2`: `2.47×~3.89×` (`+147%~+289%`)**；**`CP=4`: `2.20×~5.26×` (`+120%~+426%`)** |
| **多 CP 支持** | 同时支持 `ulysses`、`allgather`、`prefix_sum` 与 `auto` | 四种模式全部打通并通过精度与多卡实测 |

### 1.3 基线（`fla_npu`）整层耗时拆解

在 Ascend 910B3 空闲卡上对 `fla_npu` 整层（`CP=1, D=2048, H=16, d=128`）进行逐段 Profiling，结果如下：

| 序列长度 `S` | 整层合计 | `in_proj` (`aclnnMm`) | `3×ShortConv` | `chunk_kda` | `GatedRMSNorm` | `o_proj` (`aclnnMm`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2048** | `1629.2 us` | `303.0 us` | `636.2 us` | `508.0 us` | `105.6 us` | `76.4 us` |
| **4096** | `2512.0 us` | `476.1 us` | `825.5 us` | `964.4 us` | `110.2 us` | `135.7 us` |
| **8192** | `4692.6 us` | `943.3 us` | `1310.1 us` | `2015.5 us` | `161.6 us` | `262.1 us` |

**两大核心洞察**：
1. **`CP=1` 瓶颈**：`3×ShortConv + chunk_kda + GatedRMSNorm` 占整层 **~70%**，其中 `3×ShortConv` 与 `chunk_kda` 内部存在大量中间张量落盘 HBM 与小算子下发墙；而 `in_proj + o_proj` 仅占 ~30% 且华为汇编 `aclnnMm` 已接近 Cube 硬件极限。
2. **`CP>1` 瓶颈**：`fla_npu` 采用 HCCL Ulysses，需要传输 $O(B \cdot S_{\text{full}} \cdot D)$ 的 6 份全序列激活张量（5 份 A2A #1 + 1 份 A2A #2），且每张卡仍需处理全序列长度 $S_{\text{full}}$ 的卷积与递推，通信量与 Host/HCCL 同步延迟随序列拉长剧增。

---

## 2. 整体架构与设计方案

### 2.1 三种 CP 模式的数学统一与对比

MegaKDA 同时实现了三种上下文并行范式，并在核内通过 CANN **SHMEM（单边 RMA `aclshmem_putmem_nbi` + `aclshmemx_signal_op`）** 零拷贝驱动，彻底绕开 Host/HCCL 同步墙：

#### 1. Ulysses CP（头维切分，序列回收）
- 在 `ShortConv1d` 之前按 `(dst_rank, head_group)` 细粒度 SHMEM Put 分片完成 A2A #1，每卡独立计算 $H_{\text{local}} = H / \text{CP}$ 个 Head 的全长 $S_{\text{full}}$，再以细粒度 SHMEM Put 完成 A2A #2。
- **特点**：单遍递推，但通信量为 $O(S \cdot H \cdot d)$，随序列长度线性膨胀。

#### 2. 状态传递 CP：`allgather` 与 `prefix_sum`（序列切分，零序列通信）
基于 KDA Delta-Rule 状态递推的**仿射线性结合律**：任意单个 Rank $r$（负责本地序列段 $S_{\text{local}} = S_{\text{full}} / \text{CP}$）对初始状态 $H_{\text{in}}$ 的整体映射都可以表示为一对与序列长度无关的状态摘要 $(A_r, B_r) \in \mathbb{R}^{H \times d \times d} \times \mathbb{R}^{H \times d \times d}$：

$$H_{\text{out}}(H_{\text{in}}) = A_r H_{\text{in}} + B_r$$

两个相邻区间 $(A_1, B_1)$ 与 $(A_2, B_2)$ 的复合满足严格结合律（非交换半群）：

$$(A_2, B_2) \circ (A_1, B_1) = (A_2 A_1, \; A_2 B_1 + B_2)$$

对于前置因果卷积 `ShortConv1d`（`kernel_size = 4`），Rank $r$ 只需通过 SHMEM 将末尾 **3 个 token** 的 `q/k/v`（仅 $3 \times 3 \times D \times 2\text{B} = 36\text{ KB}$）点对点直写给 Rank $r+1$ 即可实现跨卡精确因果拼接。

在此统一数学框架下，两种状态传递模式仅在“状态摘要汇总”阶段不同：
- **`allgather` 模式**：1 轮并行 AIV SHMEM Put，每个 Rank 将 $(A_r, B_r)$ 并发推送至所有后继 Rank $dst > r$，各 Rank 本地按序合并得到严格前缀初态 $H_{\text{init}, r}$。通信轮数 $1$，适合 **`CP <= 4`**。
- **`prefix_sum` 模式**：$\lceil \log_2 \text{CP} \rceil$ 轮 **Hillis-Steele Exclusive Tree-Scan**，每轮跨步 `dist = 1, 2, 4, ...` 进行点对点 SHMEM 状态交换与 `ScanMerge`，单卡通信量从 $O(\text{CP})$ 降至 $O(\log_2 \text{CP})$，适合 **`CP > 4`**（如 `CP=8, 16`）。

| CP 模式 | 通信量（每卡） | 通信轮数 | 本地 KDA 长度 | 最佳适用区间 |
| :--- | :---: | :---: | :---: | :--- |
| **`ulysses`** | $O(S_{\text{full}} \cdot H \cdot d)$ | 2 次 A2A | $S_{\text{full}}$（$H/\text{CP}$ 头） | 极短序列或头数极大且 $d$ 极大场景 |
| **`allgather`** | $O(\text{CP} \cdot H \cdot d^2)$ + 36 KB Halo | **1 轮并行** | $S_{\text{full}} / \text{CP}$（全 $H$ 头） | **`CP <= 4` 默认最优**（`auto` 选用） |
| **`prefix_sum`** | $O(\log_2(\text{CP}) \cdot H \cdot d^2)$ + 36 KB Halo | $\lceil \log_2 \text{CP} \rceil$ 轮 | $S_{\text{full}} / \text{CP}$（全 $H$ 头） | **`CP > 4` 扩展最优**（`auto` 选用） |

### 2.2 MegaKDA-v7 统一双引擎架构

经过多轮迭代，最终定型为 **“外围投影用合并 `aclnnMm` + 核内双引擎分流”** 架构：

1. **输入投影合并（`module.py`）**：将 `q / k / v / f_a / b / g_a` 打包为 1 次大矩阵乘 `aclnnMm(x, W_packed)`，紧接 `f_b`、`g_b` 两次小矩阵乘；最后 `o_proj` 调用 `aclnnMm`。彻底发挥华为官方汇编 Matmul 的 85%+ Cube 算力。
2. **核心融合引擎分流（`hyper_mega_kda.cpp`）**：
   - **快速融合引擎（`kda_cp1_fast.h`）**：覆盖 **`CP=1`**（`RunCp1FastPath`）以及 **`CP>1` 的 `allgather` / `prefix_sum`**（`RunStatePassingCpFastPath`），完全绕过 Persistent DAG 队列调度开销，执行 **3-Phase L2-Resident 零中间 HBM 落盘流水线**。
   - **通用 Persistent DAG 引擎（`worker_kernel.cpp`）**：保留用于 **`ulysses`**（细粒度通信-计算重叠）及 `projMTile > 0` 回退路径。

```mermaid
flowchart TD
    IN["Input x [S_local, D]"] --> PROJ["Packed aclnnMm: q/k/v/f_a/b/g_a + f_b, g_b"]
    PROJ --> DISP{"CP Mode Dispatch"}

    DISP -->|"CP=1 或 CP>1 allgather / prefix_sum"| P0["Phase 0/0.5 (CP>1): SHMEM Gen-Barrier + 36KB 3-Token Halo P2P"]
    P0 --> P1["Phase 1 (2*N AIV): 4-Head 连续行切分 ShortConv1d + SiLU + Q/K L2Norm"]
    P1 --> P2["Phase 2 (N AIC <-> 2*N AIV): 双缓冲 L2-Ring FusedPrepare\nPreGate + IntraCube + TriDiag16 + Cube Neumann Inv + 6-Mmad WY"]

    P2 --> P3A{"CP=1 / Rank 0"}
    P2 --> P3B{"CP>1 Rank 1..CP-2"}
    P2 --> P3C{"CP>1 Last Rank"}

    P3A --> F0["单遍 1:2 AIC<->2AIV: FusedFwdH + FinalizeO + Overlapped GatedRMSNorm -> IDX_OUT\n(CP>1 时发布 FP32 B_0)"]
    P3B --> IS["Pass 1: ExecuteInterSummary -> (A_r, B_r)"]
    P3C --> WAIT["等待前缀状态"]

    F0 --> EX["SHMEM 状态交换: 1-Round AllGather 或 log2(CP) Tree-Scan + ScanMerge"]
    IS --> EX
    WAIT --> EX

    EX --> P3P2["Pass 2 (Rank >= 1): 带入 H_init 执行 FusedFwdH + FinalizeO + GatedRMSNorm -> IDX_OUT"]
    P3P2 --> P4["Phase 4 (CP>1): SHMEM Completion Gen-Barrier"]
    F0 --> P4

    DISP -->|"ulysses / fallback"| DAG["Persistent Heterogeneous DAG (A2A #1 <-> KDA <-> A2A #2)"]

    P4 --> OPROJ["o_proj (aclnnMm) -> Output y [S_local, D]"]
    DAG --> OPROJ
```

#### Phase 2 双缓冲 L2-Ring-Buffer `FusedPrepare` 核间协同机制

每个 AIC 与其绑定的 2 个 AIV（`lane 0 / lane 1`）共享位于 L2 Cache 的 **576 KB 环形槽位**（2 slots × 2 lanes × 144 KB），通过硬件轻量标志 `CrossCoreSetFlag<0x2> / CrossCoreWaitFlag<0x2>`（6 个 flag 构成双缓冲闭环）实现零 HBM 写回流水：

```mermaid
sequenceDiagram
    participant AIV as "2×AIV (Lane 0 / Lane 1)"
    participant L2 as "L2 Ring Slot (slot = j & 1, 288 KB)"
    participant AIC as "1×AIC (Cube)"

    AIV->>L2: "PreGate + 6步并行前缀和 + 写入 subIn / kbg / vbeta"
    AIV->>AIC: "CrossCoreSetFlag(0 + slot)"
    AIC->>L2: "IntraCube: 3个非对角块 + 4个对角块 -> subOut"
    AIC->>AIV: "CrossCoreSetFlag(2 + slot)"
    AIV->>L2: "TriDiag16: 掩码拼装 64×64 Akk / Aqk -> Akk"
    AIV->>AIC: "CrossCoreSetFlag(4 + slot)"
    Note over AIV: "立即切换 slot^1 并行启动下一个 chunk 的 PreGate!"
    AIC->>L2: "Cube Neumann 16×16 求逆 + 6-Mmad Block-Schur WY -> 仅落盘 W, U, Qg, Kg, Aqk"
    AIC->>AIV: "CrossCoreSetFlag(6 + slot)"
```

### 2.3 仓库核心代码结构

```text
/home/qinhaibo/code/hyper-multicore-gemini/
├── hyper_multicore/
│   ├── modules/mega_kda/
│   │   ├── module.py             # MegaKdaLayer 前向入口、Packed aclnnMm、自动核数探测
│   │   ├── graph.py              # 多 CP 调度图构建、resolve_cp_mode("auto") 校准
│   │   └── resources.py          # Workspace / SHMEM 缓冲区与事件槽分配管理
│   ├── ops/hyper_mega_kda/
│   │   ├── op_host/
│   │   │   ├── hyper_mega_kda_tiling.h
│   │   │   └── hyper_mega_kda_tiling.cpp   # 动态 GetCoreNumAic()、紧凑 L2 Workspace、910B/910C/950 注册
│   │   └── op_kernel/
│   │       ├── hyper_mega_kda.cpp          # 入口分流：RunCp1FastPath / RunStatePassingCpFastPath / DAG
│   │       ├── kda_cp1_fast.h              # MegaKDA-v7 统一 3-Phase L2-Resident 融合引擎
│   │       ├── kda_compute.h               # 公共基础计算原语（InterSummary / ScanMerge / Cube 封装）
│   │       └── worker_kernel.cpp           # Persistent DAG 执行器与 SHMEM Gen-Barrier 协议
│   └── torch/csrc/
│       ├── mega_kda.cpp                    # Torch C++ 算子桥接与 Tiling 绑定
│       └── registration_kda.cpp
└── tests/
    ├── ut/modules/test_mega_kda_graph.py   # 17 项调度图与多 CP 单元测试
    └── torch/benchmark_mega_kda.py         # 整层精度对齐（vs naive & fla_npu）与性能评测脚本
```

### 2.4 计算范围与融合边界逐项对比

为保证评测完全公平，**MegaKDA 与基线（MindSpeed-MM `eager` / `fla_npu`）覆盖 100% 相同的整层数学计算范围**：共用同一套 `MegaKda` 权重实例，输入均为序列切分后的 `hidden_states [B, S_local, D]`（BF16），输出均为最终 `o_proj` 后的 `[B, S_local, D]`（BF16）。二者的核心区别在于**融合粒度、通信原语与中间 HBM 落盘次数**：

| 计算环节 | MindSpeed-MM Eager (`chunk_kda_naive`) | MindSpeed-MM `fla_npu` 基线 | **MegaKDA-v7 快速路径 (`CP=1` / `allgather` / `prefix_sum`)** | MegaKDA 全核模式 (`projMTile > 0` / `ulysses`) |
| :--- | :--- | :--- | :--- | :--- |
| **输入投影 (`q/k/v/f_a/b/g_a`)** | 6 次独立 `aclnnMm` | 6 次独立 `aclnnMm` | **合并为 1 次大 `aclnnMm`** | 核内 AIC Persistent 任务 |
| **低秩门控 (`f_b`, `g_b`)** | 2 次独立 `aclnnMm` | 2 次独立 `aclnnMm` | 2 次独立 `aclnnMm`（`full_rank_gate` 为 0 次） | 核内 AIC Persistent 任务 |
| **CP 前置通信 (`CP > 1`)** | 5 次独立 HCCL All-to-All（全序列 $O(SD)$） | 5 次独立 HCCL All-to-All（全序列 $O(SD)$） | **融合进单核**（36 KB SHMEM 3-token Halo） | **融合进单核**（细粒度 SHMEM A2A #1） |
| **`3×(ShortConv1d + SiLU)`** | 3 次 `F.conv1d + F.silu`（~12 个小算子） | 3 次 `F.conv1d + F.silu`*（落盘 HBM） | **融合进单核 Phase 1**（4-Head 行切分 + Halo 拼接） | **融合进单核** |
| **`Q/K L2Norm`** | 独立 PyTorch 小算子 | `fla_npu` 内部分离算子（落盘 HBM） | **融合进单核 Phase 1**（片上顺带完成） | **融合进单核** |
| **`beta sigmoid + kda_gate + Cumsum`** | 独立 PyTorch 小算子 | `fla_npu` 内部分离算子（落盘 HBM） | **融合进单核 Phase 2**（L2-Ring 零 HBM 落盘） | **融合进单核** |
| **`IntraCube (Akk, Aqk)` + `TriInv` + `WY (w, u)`** | 独立 PyTorch 循环 + Matmul | `fla_npu` 多个分离 AscendC Kernel（落盘 `Akk/Aqk/w/u`） | **融合进单核 Phase 2**（L2-Ring + Cube Neumann 求逆 + 6-Mmad WY，消除 ~400 MB HBM 读写） | **融合进单核** |
| **Chunk 间状态递推 `FwdH` + `FinalizeO`** | 独立 PyTorch 递推循环 | `fla_npu` 分离 `fwd_h` + `fwd_o` Kernel（落盘 `H/Vnew/O`） | **融合进单核 Phase 3**（1:2 `AIC↔2AIV`，零 `H/Vnew/O` HBM 写回） | **融合进单核** |
| **CP 状态合并 / 后置通信 (`CP > 1`)** | 1 次 HCCL All-to-All #2（全序列 $O(SD)$） | 1 次 HCCL All-to-All #2（全序列 $O(SD)$） | **融合进单核 Phase 3**（SHMEM AllGather / Tree-Scan + ScanMerge） | **融合进单核**（细粒度 SHMEM A2A #2） |
| **`GatedRMSNorm`** | `npu_rms_norm + sigmoid + mul`（3 个算子） | `npu_rms_norm + sigmoid + mul`（3 个算子） | **融合进单核 Phase 3 尾拍**（与 `FinalizeO` 重叠直写输出） | **融合进单核** |
| **输出投影 (`o_proj`)** | 1 次 `aclnnMm` | 1 次 `aclnnMm` | 1 次 `aclnnMm` | 核内 AIC Persistent 任务 |
| **整层 Kernel Launch 总数** | **~35+ 次** + 6 次 HCCL | **~25~30 次** + 6 次 HCCL | **5 次（全秩门控仅 3 次）+ 0 次 HCCL** | **1 次 + 0 次 HCCL** |

*\*注：在 CANN 9.2.0 环境下，`fla_npu` 的 `causal_conv1d_fn` 依赖的 `aclnnCausalConv1d` 存在符号兼容性问题，因此基线按 MindSpeed-MM 原生回退逻辑执行 `F.conv1d + F.silu`；`chunk_kda_fwd` 则调用 `fla_npu.ops.ascendc.chunk_kda_fwd` 完整 AscendC 版本。*

---

## 3. 端到端优化演进全过程（v1 → v7）

优化过程并非一蹴而就，而是经历了从 **`0.37×` → `1.54×`（`CP=1`）** 以及 **`1.24×` → `2.55×`（`CP=4` 长序列）** 的 7 个关键阶段迭代：

| 版本 | 核心改动与突破 | 典型指标变化（`D=2048, H=16, d=128`） |
| :--- | :--- | :--- |
| **v1（原型打通）** | 全自研 Persistent DAG 9 类异构任务，核内手写全部线性投影与 KDA，完成 MindSpeed-MM `naive` 精度对齐 | `CP=1 2K`: `4.561 ms` (`0.37×`)；精度 `cos=0.999966` 达标 |
| **v2（Cube 提速）** | 优化核内 `IntraCube` / `WyCube` 批量复用 `MatmulImpl` 与粗粒度 L1 Tile | `CP=1 2K`: `4.561 → 3.611 ms` (`0.49×`) |
| **v3（多 CP 架构落地）** | 引入状态传递 `allgather` 与 $O(\log_2 \text{CP})$ `prefix_sum`（Hillis-Steele Tree-Scan + 36 KB Halo） | `CP=4 2K`: 飙升至 `0.925 ms` (`4.06×`)；`CP=4 8K`: `2.432 ms` (`1.49×`) |
| **v4（投影边界重构）** | 诊断发现核内手写 Matmul 远慢于华为汇编 `aclnnMm`，切分为 **Packed `aclnnMm` + `projMTile=0` 核内专注 KDA** | `CP=1 2K`: `3.052 → 1.621 ms` (**首次反超 `fla_npu`，`1.05×`**) |
| **v5（`CP=1` 专路径 v1）** | 绕过 DAG 队列调度，引入 40-AIV 4-Head 连续行切分 `ShortConv` + L2-Ring `FusedPrepare` + 零 HBM 写回 `FusedFwdH+FinalizeO+RMSNorm` | `CP=1 2K`: `1.621 → 1.104 ms` (**`1.54×`**, `+54.4%`)；`4K`: `1.42×`；`8K`: `1.34×` |
| **v6（长序列诊断）** | 实测 `CP=4` 扩展至 `16K / 32K`，发现收益呈 U 型下降（`16K: 1.24×`, `32K: 1.36×`），根因为 `CP>1` 仍在走旧 8-stage DAG，写 ~400 MB 中间 HBM | 精确定位 `CP>1` 存在 **~2.0 ms（16K）/ ~4.3 ms（32K）** 纯可消除开销 |
| **v7（统一融合引擎）** | 将 v5 的 3-Phase L2-Resident 引擎完整搬迁至 `CP>1` (`RunStatePassingCpFastPath`)，复用精确 `InterSummary` / `ScanMerge`，校准 `auto` 策略 | **`CP=4 16K`: `4.686 → 2.632 ms` (`2.20×`)**；**`32K`: `9.345 → 4.989 ms` (`2.55×`)**；**`CP=2 8K`: `2.395 ms` (`2.49×`)**；**`D=4096 8K`: `1.17× → 1.64×`** |

### 关键疑难问题与精度保障复盘

1. **精度零漂移保障（全路径维持 `cos >= 0.999966`）**
   - **关键路径全 FP32**：`ShortConv1d + SiLU + L2Norm`、`kda_gate`（含 `lower_bound` 安全上下界与 `[-40, 40]` exp 防溢出）、6 步 Hillis-Steele 前缀和、64×64 单位下三角求逆、以及状态矩阵 $H \in \mathbb{R}^{128\times 128}$ 递推与 `InterSummary` / `ScanMerge` 均严格保持 FP32 累加，仅在最终写回与 Cube 输入边界转 BF16。
   - **Cube 16×16 Neumann 求逆替代标量循环**：利用 4 阶幂零矩阵性质 $(I+N)^{-1} = I - N + N^2 - N^3$ 在 L1 内由 AIC 高速完成 16×16 对角块求逆与 6-Mmad Block-Schur 拼装，数学等价且精度零损失。
2. **SHMEM 连续迭代死锁修复（Generation-Separated Dissemination Barrier）**
   - 早期 `CP=2 allgather` 连续多轮评测偶发 hang，根因是 `KdaInvocationProtocol::Publish` 缺少跨卡完成握手，导致 Rank 0 提前进入 `iter + 1` 覆写 Rank 1 正在等待的 `event_counters`。
   - **修复**：引入基于代际号（`gen`）递增的双向 Dissemination Barrier（`ready` 与 `completion` 各占独立 64B 对齐 cache line，`ready_event=16, completion_event=32`），在 `worker_kernel.cpp` 与 `kda_cp1_fast.h` 中彻底消除跨轮竞态。
3. **`CP=2/4` 曾出现 `cos=0.50` 错位修复**
   - `hyper_mega_kda_tiling.cpp` 中 `recvOSlotBytes` 原先仅在 `if (isUlysses)` 分支内计算，导致 `allgather/prefix_sum` 模式下为 `0`，引发 `g=1` 覆写 `g=0`。移至条件外无条件计算后瞬间恢复 `cos=0.9999676`。
4. **ABI 错配与构建清理**
   - `pip install --force-reinstall` 不会删除 `site-packages/hyper_multicore/adapters/` 下的旧版本 `.so`，导致 `[HYPER-MULTICORE-ABI-MISMATCH]`。固化洁净重装流程（先 `rm -rf` 旧安装目录再安装新 wheel），确保环境 100% 干净。

---

## 4. 最终实测效果（Ascend 910B3 空闲卡全矩阵）

> 所有测试均在 `npu-smi info` 确认完全空闲的 Ascend 910B3 卡上执行（`warmup=8, iters=20`），整层端到端包含全部投影、通信、卷积、KDA、GatedRMSNorm 与输出投影。

### 4.1 `CP=1` 性能与精度（`D=2048, H=16, d=128, BF16`）

| 序列长度 | `fla_npu` 基线 | **MegaKDA-v7 (`auto`)** | **加速比 / 提升** | vs MindSpeed-MM `naive` (`cos` / `max_abs`) |
| :---: | :---: | :---: | :---: | :---: |
| **2K** | `1.704 ms` | **`1.104 ms`** | **`1.54×` (+54.4%)** | `0.99996758` / `9.77e-4` |
| **4K** | `2.697 ms` | **`1.897 ms`** | **`1.42×` (+42.2%)** | `0.99996769` / `9.77e-4` |
| **8K** | `4.884 ms` | **`3.652 ms`** | **`1.34×` (+33.7%)** | `0.99996758` / `9.77e-4` |

### 4.2 `CP=2` 性能与精度（`D=2048, H=16, d=128, BF16`）

| 序列长度 (`S_local`) | `fla_npu` 基线 | **MegaKDA-v7 (`allgather`)** | **MegaKDA-v7 (`prefix_sum`)** | **最优加速比 / 提升** | 精度 (`cos` / `max_abs`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2K** (`1024`) | `3.372 ms` | `0.870 ms` (`3.88×`) | **`0.866 ms`** | **`3.89×` (+289.4%)** | `0.99996763` / `7.94e-4` |
| **4K** (`2048`) | `3.435 ms` | **`1.391 ms`** | `1.395 ms` (`2.46×`) | **`2.47×` (+147.0%)** | `0.99996758` / `9.77e-4` |
| **8K** (`4096`) | `5.954 ms` | `2.410 ms` (`2.47×`) | **`2.395 ms`** | **`2.49×` (+148.7%)** | `0.99996769` / `9.77e-4` |

### 4.3 `CP=4` 全序列性能与精度（`2K ~ 32K`，含 v6 → v7 跃升对比）

| 序列长度 (`S_local`) | `fla_npu` 基线 | v6（搬迁前） | **v7 (`allgather`)** | **v7 (`prefix_sum`)** | **最终加速比 / 提升** | 精度 (`cos` / `max_abs`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2K** (`512`) | `3.756 ms` | `0.925 ms` (`4.06×`) | **`0.714 ms`** | `0.801 ms` (`4.69×`) | **`5.26×` (+426.3%)** | `0.99996763` / `7.94e-4` |
| **4K** (`1024`) | `3.253 ms` | `1.483 ms` (`2.19×`) | **`0.992 ms`** | `1.077 ms` (`3.02×`) | **`3.28×` (+227.8%)** | `0.99996763` / `7.94e-4` |
| **8K** (`2048`) | `3.604 ms` | `2.671 ms` (`1.35×`) | **`1.568 ms`** | `1.651 ms` (`2.18×`) | **`2.30×` (+129.9%)** | `0.99996758` / `9.77e-4` |
| **16K** (`4096`) | `5.791 ms` | `4.686 ms` (`1.24×`) | **`2.632 ms`** | `2.712 ms` (`2.14×`) | **`2.20×` (+120.0%)** | `0.99996638`* / `9.77e-4` |
| **32K** (`8192`) | `12.705 ms` | `9.345 ms` (`1.36×`) | **`4.989 ms`** | `5.066 ms` (`2.51×`) | **`2.55×` (+154.6%)** | `0.99996638`* / `9.77e-4` |

*\*注：`16K / 32K` 因 Eager 原生显存受限，精度指标为直接对比 `fla_npu` AscendC 的结果；`2K / 4K / 8K` 同时对齐 MindSpeed-MM `naive`（`cos ≈ 0.9999676`）与 `fla_npu`（`cos ≈ 0.9999663`）。*

### 4.4 扩展维度与变体配置回归

| 测试场景 | `fla_npu` 基线 | **MegaKDA-v7** | **加速比** | 精度 (`cos`) |
| :--- | :---: | :---: | :---: | :---: |
| **`CP=4, 8K, D=4096, H=32`** (`allgather`) | `5.579 ms` | **`3.411 ms`**（v6 为 `4.782 ms`） | **`1.64×` (+63.6%)** | `0.99996638` |
| **`CP=1, 4K, D=4096, H=32`** | `5.649 ms` | **`4.735 ms`** | **`1.19×` (+19.3%)** | `0.99996734` |
| **`CP=1, 2K, --no-lower-bound`** | `1.724 ms` | **`1.102 ms`** | **`1.56×` (+56.4%)** | `0.99996722` |
| **`CP=1, 2K, --full-rank-gate`** | `1.789 ms` | **`1.139 ms`** | **`1.57×` (+57.1%)** | `0.99996799` |
| **洁净 Wheel 回归（`CP=4, 16K, auto`）** | `5.803 ms` | **`2.647 ms`** | **`2.19×` (+119.2%)** | `0.99996638` |
| **单元测试（`test_mega_kda_graph.py`）** | — | **17 / 17 Passed (`0.48s`)** | — | — |

### 4.5 性能与精度评测脚本及复现命令

实际评测使用仓库内完整脚本 `tests/torch/benchmark_mega_kda.py`。下面给出其核心评测逻辑（包含 MindSpeed-MM 整层基线构建、多卡同步高精度计时 `_measure_ms` 与精度指标计算 `_err_str`）：

```python
# tests/torch/benchmark_mega_kda.py (核心评测逻辑摘录)
import importlib.util
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu  # noqa: F401
import fla_npu.ops.ascendc as fa

from hyper_multicore.modules.mega_kda import MegaKda


def _load_chunk_kda_naive():
    path = "/home/qinhaibo/code/MindSpeed-MM/mindspeed_mm/fsdp/ops/kda/chunk_kda_naive.py"
    spec = importlib.util.spec_from_file_location("chunk_kda_naive", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.chunk_kda_naive


CHUNK_KDA_NAIVE = _load_chunk_kda_naive()


def ulysses_all_to_all(x: torch.Tensor, group, scatter_dim: int, gather_dim: int) -> torch.Tensor:
    cp = dist.get_world_size(group)
    if cp == 1:
        return x
    chunks = [t.contiguous() for t in torch.chunk(x, cp, dim=scatter_dim)]
    in_buf = torch.stack(chunks, dim=0).contiguous()
    out_buf = torch.empty_like(in_buf)
    dist.all_to_all_single(out_buf, in_buf, group=group)
    return torch.cat(list(out_buf.unbind(0)), dim=gather_dim).contiguous()


def short_conv1d_native(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    y = F.conv1d(x.transpose(1, 2), weight, bias=None, padding=weight.shape[-1] - 1, groups=D)[..., :T]
    return F.silu(y.float()).to(x.dtype).transpose(1, 2).contiguous()


def mindspeed_mm_kda_layer_forward(
    module: MegaKda,
    hidden_states: torch.Tensor,
    *,
    backend: str = "ascendc",  # "eager" (chunk_kda_naive) 或 "ascendc" (fla_npu)
    cp_group=None,
) -> torch.Tensor:
    """与 MegaKda 共享同一套权重、严格等价的整层 KimiDeltaAttention 前向参考实现。"""
    cp_size, cp_rank = module.cp_size, module.cp_rank
    B, S_local, _ = hidden_states.shape
    H, d = module.num_heads, module.head_dim
    H_local = H // cp_size
    d_off, d_len = cp_rank * H_local * d, H_local * d

    # 1. 输入投影 (sequence-sharded)
    q = module.q_proj(hidden_states)
    k = module.k_proj(hidden_states)
    v = module.v_proj(hidden_states)
    g = module.f_b_proj(module.f_a_proj(hidden_states))
    beta = module.b_proj(hidden_states)

    # 2. Ulysses CP All-to-All #1 (scatter heads, gather sequence)
    if cp_size > 1:
        q = ulysses_all_to_all(q, cp_group, scatter_dim=2, gather_dim=1)
        k = ulysses_all_to_all(k, cp_group, scatter_dim=2, gather_dim=1)
        v = ulysses_all_to_all(v, cp_group, scatter_dim=2, gather_dim=1)
        g = ulysses_all_to_all(g, cp_group, scatter_dim=2, gather_dim=1)
        beta = ulysses_all_to_all(beta, cp_group, scatter_dim=2, gather_dim=1)

    # 3. 3x ShortConv1d + SiLU
    q = short_conv1d_native(q, module.q_conv1d_weight[d_off : d_off + d_len]).view(B, -1, H_local, d)
    k = short_conv1d_native(k, module.k_conv1d_weight[d_off : d_off + d_len]).view(B, -1, H_local, d)
    v = short_conv1d_native(v, module.v_conv1d_weight[d_off : d_off + d_len]).view(B, -1, H_local, d)
    g = g.view(B, -1, H_local, d)
    beta = beta.float()

    # 4. 核心 chunk_kda (MindSpeed-MM naive vs fla_npu ascendc)
    a_log = module.A_log[cp_rank * H_local : (cp_rank + 1) * H_local]
    dt_bias = module.dt_bias[d_off : d_off + d_len]
    if backend == "eager":
        o, _ = CHUNK_KDA_NAIVE(
            q=q, k=k, v=v, g=g, beta=beta,
            A_log=a_log, dt_bias=dt_bias,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            lower_bound=module.gate_lower_bound,
            chunk_size=module.chunk_size,
        )
    else:
        o = fa.chunk_kda_fwd(
            q=q, k=k, v=v, g=g, beta=beta,
            scale=d ** -0.5,
            chunk_size=module.chunk_size,
            A_log=a_log, dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=(module.gate_lower_bound is not None),
            lower_bound=module.gate_lower_bound,
        )[0]

    # 5. Ulysses CP All-to-All #2 (gather heads, scatter sequence)
    if cp_size > 1:
        o = ulysses_all_to_all(o, cp_group, scatter_dim=1, gather_dim=2)

    # 6. Gated RMSNorm + o_proj
    g_out = module.g_proj(hidden_states) if module.use_full_rank_gate else module.g_b_proj(module.g_a_proj(hidden_states))
    o = torch_npu.npu_rms_norm(o, module.o_norm_weight, module.rms_norm_eps)[0]
    o = o * F.sigmoid(g_out.view(B, S_local, H, d))
    return module.o_proj(o.reshape(B, S_local, H * d))


def _measure_ms(fn, warmup: int, iters: int, sync_dist: bool) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    if sync_dist:
        dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    if sync_dist:
        dist.barrier()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _err_str(out: torch.Tensor, ref: torch.Tensor) -> str:
    diff = (out.float() - ref.float()).abs()
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    rel = diff.norm().item() / (ref.float().norm().item() + 1e-12)
    return f"max_abs={diff.max().item():.3e}  mean_abs={diff.mean().item():.3e}  rel_l2={rel:.3e}  cos={cos:.8f}"
```

#### 标准复现命令（先用 `npu-smi info` 确认空闲卡）

```bash
source /home/qinhaibo/Ascend/cann-9.2.0/set_env.sh
export PATH=/home/qinhaibo/miniforge3/envs/hyper-multicore-gemini/bin:$PATH
source /home/qinhaibo/miniforge3/envs/hyper-multicore-gemini/lib/python3.12/site-packages/hyper_multicore/lib/set_env.bash

REPO=/home/qinhaibo/code/hyper-multicore-gemini

# 1. CP=1（单卡空闲 NPU 0，2K / 4K / 8K）
for S in 2048 4096 8192; do
  ASCEND_RT_VISIBLE_DEVICES=0 python $REPO/tests/torch/benchmark_mega_kda.py \
    --seq-full $S --hidden-size 2048 --num-heads 16 --head-dim 128 --warmup 8 --iters 20
done

# 2. CP=2（双卡空闲 NPU 6,7，对比 allgather 与 prefix_sum）
for S in 2048 4096 8192; do
  ASCEND_RT_VISIBLE_DEVICES=6,7 python -m torch.distributed.run --nproc_per_node=2 --master_port=29701 \
    $REPO/tests/torch/benchmark_mega_kda.py \
    --seq-full $S --hidden-size 2048 --num-heads 16 --head-dim 128 \
    --warmup 8 --iters 20 --cp-modes allgather,prefix_sum
done

# 3. CP=4（四卡空闲 NPU 0,1,6,7，覆盖 2K ~ 32K；16K/32K 加 --skip-eager）
for S in 2048 4096 8192 16384 32768; do
  EXTRA=""; [ $S -ge 16384 ] && EXTRA="--skip-eager"
  ASCEND_RT_VISIBLE_DEVICES=0,1,6,7 python -m torch.distributed.run --nproc_per_node=4 --master_port=29705 \
    $REPO/tests/torch/benchmark_mega_kda.py \
    --seq-full $S --hidden-size 2048 --num-heads 16 --head-dim 128 \
    --warmup 8 --iters 20 --cp-modes allgather,prefix_sum $EXTRA
done
```

---

## 5. 跨硬件适配评估（Ascend 910C 24 AIC / 48 AIV 及未来架构）

经逐文件代码审计，MegaKDA 核心计算与 Host Tiling **没有任何 `20` / `40` 的绝对核数硬编码**：

1. **910B3 → 910C（`ascend910_93`，24 AIC / 48 AIV）：零改码直接复用**
   - Host Tiling 动态调用 `platform.GetCoreNumAic()` 与 `SetBlockDim(numCubeCores)`，并已注册 `AddConfig("ascend910_93", config)`；
   - Python 入口动态调用 `get_device_core_spec(device).num_cube_cores` 覆盖调度默认参数；
   - Kernel 内部以 `numCube = t->numCubeCores`、`numAiv = 2U * t->numCubeCores` 动态切分 Phase 1 / 2 / 3，L2 Ring 缓冲按 `numCubeCores × 576 KB` 自动扩容（24 核约 `13.8 MB`，依然驻留 L2）；
   - **唯一必需动作**：针对 910C 重新编译 vendor 算子与 SHMEM SDK：
     ```bash
     ./build.sh --soc-list ascend910_93 --jobs 64
     # 或双平台打包：
     ./build.sh --soc-list ascend910b,ascend910_93 --jobs 64
     ```
2. **910C 上需要关注的 2 个性能特征**
   - **Phase 3 核数与 Head 数匹配**：`H=24 / 48` 模型在 910C 上刚好 100% 整除满载；但 `H=16` 模型在 Phase 3 只用到 `16/24 = 66.7%` 算力（8 AIC 闲置），可通过下文 v10 优化补齐。
   - **双 Die SIO + 跨卡 HCCS 拓扑校准**：910C 上机后建议重测 `CP=2/4/8` 校准 `auto` 模式的 `allgather / prefix_sum` 拐点。
3. **未来非 `1:2` 跨代芯片（如 Ascend 950）**
   - 当前 `kda_cp1_fast.h` 隐含了 DaVinci v220 的 **`AIC : AIV = 1 : 2`**（`CrossCoreSetFlag<0x2>`）与 192 KB UB / 512 KB L1 静态规划；若未来硬件改变核配比或大幅扩大 UB/L1，需同步调整配对同步与 tile 尺寸。

---

## 6. 瓶颈拆解与进一步优化方向（v8 ~ v10 Roadmap）

当前 MegaKDA-v7 已吃掉 80% 以上的工程大头红利，处于“高性价比甜点区”：
- **`CP=1` 离硬件 Roofline 还有 ~15%~25% 空间**：`in_proj + o_proj`（`aclnnMm`）已占整层 ~30%~32%（构成 Amdahl 下限）；
- **`CP=4` 长序列还有 ~20%~35% 空间**：对比同 `S_local` 的单卡与 4 卡耗时（`4K`: `1.897 ms` vs `16K`: `2.632 ms`，差值 `+0.735 ms`；`8K`: `3.652 ms` vs `32K`: `4.989 ms`，差值 `+1.337 ms`），多出的耗时主要来自**中间 rank Pass 1（`ExecuteInterSummary`）与 Rank 0/3 等待气泡**。

按投入产出比（ROI）排序，后续可按三步继续逼近物理极限：

### v8（最高 ROI，零精度风险）：`InterSummary` 批量重铸 + Rank 0 提前发 `B_0`
- **目标场景**：`CP=2 / 4 / 8`，预期再提速 **+15% ~ +25%**。
- **核心改法**：
  1. **合并 $[A_r, B_r]$ 为 `[128, 256]` 批量 `Mmad` + L2 双缓冲**：将中间 rank 的 Pass 1 双态递推从两次独立矩阵乘合并为单次大矩阵乘，Cube 利用率翻倍、Pass 1 耗时预计削减 35%~45%；
  2. **Rank 0 提前异步发布 `B_0`**：Rank 0 算完最后一个 chunk 的状态递推后立即触发 SHMEM Put，将 `FinalizeO + GatedRMSNorm` 与跨卡通信/后继 rank 计算完全重叠，消除 `CP=2` 下 Rank 1 的空等气泡。

### v9（高 ROI，零精度风险）：`f_b` / `g_b` 低秩投影片上融合 + 去全局 `SyncAll`
- **目标场景**：`CP=1` 与 `CP>1` 全场景，预期再提速 **+10% ~ +15%**。
- **核心改法**：
  1. **片上内联 `f_b` 与 `g_b`**：将 `[S, 128] @ [128, D]` 融入 Phase 2 `PreGate` 和 Phase 3 `GatedRMSNorm` 片上计算，彻底消掉两份 `[S, D]` 大张量的 HBM 读写（`S=8192` 可直接省掉 ~134 MB HBM 流量与 2 次 kernel launch）；
  2. **Head 级细粒度信号量替代 Phase 1 → 2 → 3 全局 `SyncAll`**：先完成 Phase 2 的 Head 立刻进入 Phase 3，消除跨阶段核间尾延迟气泡。

### v10（极限冲榜）：闲置 AIC 算力卸载 / 单卡分段并行
- **目标场景**：`H=16`（910B 闲置 4 AIC、910C 闲置 8 AIC）及 `H=32` 尾波场景，预期 `CP=1` 再提速 **+10% ~ +15%**。
- **核心改法**：
  - 将 Phase 3 中的 `FinalizeO`（`Q @ H + A_intra @ V_new`）卸载至空闲 AIC 形成与 `H` 状态递推解耦的流水线，或在超长序列下做单卡 2-Segment 并行扫描（类似单卡版 `prefix_sum`）把 20/24 颗 AIC 全部打满。

> [!CAUTION]
> **不建议触碰的方向**
> 1. **降低递推精度**：将状态 $H$ 或 `PreGate` 降为纯 BF16 会显著破坏长序列稳定性，违背与原生实现零误差对齐的约束；
> 2. **核内手写替代 `in_proj` / `o_proj`**：在自定义 AscendC 中追平华为汇编 `aclnnMm`（85%+ 峰值 Cube 效率）工程成本极高、收益极小，维持外围合并 `aclnnMm` 是最优工程边界。

---

## 7. 完整自研融合反向：`HyperMegaKdaGrad` 架构、优化与训练评测

为支持全层端到端训练，在保持纯推理路径（`requires_grad=False`）**零性能回归**的前提下，新增独立 AscendC 融合反向算子 **`HyperMegaKdaGrad`**（`hyper_mega_kda_grad`）与 `torch.autograd.Function`（`_MegaKdaCoreFunction` + 可微 `_UlyssesAllToAll`），覆盖 **`CP=1`、`CP=2`、`CP=4`（`allgather / prefix_sum / ulysses / auto`）**、**`lower_bound=-5.0` / `lower_bound=None`** 以及 **`--full-rank-gate`** 全配置。

### 7.1 前反向边界划分与 19-Slice `bwd_cache` 零推理开销设计

1. **外围线性层反传**：`o_proj`、`g_a/g_b`（或 `g_proj`）、`b_proj`、`f_a/f_b`、`q/k/v_proj` 的 `dX / dW` 继续复用 PyTorch / `aclnnMm`，保证外围 GEMM 达到硬件峰值；
2. **核内全融合反向（`HyperMegaKdaGrad`）**：单次 kernel launch 融合 **GatedRMSNorm_bwd → FusedBwdH（含 CP>1 反向后缀扫描）→ Double-Buffered L2-Ring WY/Intra/dG/Gate/Beta/L2Norm 反向 → SiLU_bwd + 36 KB 反向 Conv Halo + ShortConv1d_bwd + 权重归约**；
3. **零重计算检查点缓存（`common/mega_kda/bwd_cache_layout.h`）**：
   - 前向仅在 `save_for_bwd=True`（训练态）时将 19 块 512B 对齐中间张量（`qNorm, kNorm, vConv, qRstd, kRstd, gCum, mInv, aqk, w, u, qg, kg, expGLast, hChunks, vNew, oAttn, oRstd, haloQkv, aRank`）旁路写入紧凑 `bwd_cache`；
   - 其中 `mInv = (I + A_kk)^{-1}` 在前向 Phase 2 复用 L1 结果顺手落盘，中间 Rank 的 `aRank = A_r` 直接缓存供反向 Pass 1 复用（免去重算 $A_r^T$，中间 Rank Pass 1 计算量直接减半）；
   - 推理态（`save_for_bwd=False`）所有写分支静态短路，**实测零推理回归**（`CP=1`: `2K` `1.110 ms` / **1.55×**，`4K` `1.914 ms` / **1.40×**，`8K` `3.692 ms` / **1.32×**）。

### 7.2 核内 4-Phase L2-Ring 反向流水线与关键数学/硬件优化

```mermaid
flowchart TD
    IN["d_o_normed [S_local, D] + bwd_cache"] --> B0["Phase B0 (2N AIV): CP>1 Ready Gen-Barrier + GatedRMSNorm_bwd -> d_O, d_g_out, partial d_w_norm"]
    B0 --> B1["Phase B1 (N AIC <-> 2N AIV): FusedBwdH (逆序 Chunk)\nCP>1: 反向 Suffix-Scan (AllGather / Tree-Scan，复用缓存 A_r)"]
    B1 --> B2["Phase B2 (N AIC <-> 2N AIV, 1024KB/Core L2-Ring):\nWY_bwd + dAkk + 6 Off-Diag Cube + 8 Diag-16 Cube + FP32 (i==j & i==j+1)\n+ 闭式 dG + 6-Step Reverse Cumsum + Gate/Beta/QK-L2Norm_bwd"]
    B2 --> B3["Phase B3 (2N AIV): SiLU_bwd + 36KB Reverse Conv Halo (rank -> rank-1)\n+ ShortConv1d_bwd + 权重归约 + d_beta [H,S]->[S,H] + Completion Gen-Barrier"]
```

1. **TriInv + WY 反向免求 $dM$ 恒等式**：
   $$dk_{\beta g} = M^{-T} dw, \qquad dv_\beta = M^{-T} dv_{\text{new}}, \qquad dA_{kk} = -\operatorname{strict\_tril}(dk_{\beta g} w^T + dv_\beta u^T)$$
2. **闭式 $dG$ 零额外矩阵乘恒等式**：
   $$dG_t = q_t \odot dq_{\text{tot}, t} + k_t \odot dk_{\text{pos}, t} - k_t \odot dk_{\text{neg}, t}, \qquad dG_{C-1} \mathrel{+}= e^{G_{C-1}} \odot d\gamma + \sum_{p=0}^{C-1} k_{g,p} \odot dk_{g,p}$$
   再经 6 步树形并行反向前缀和（`Reverse Inclusive Cumsum`）得到 $dg_t$，彻底省去专门的 $dG$ 矩阵乘。
3. **中点参考 Cube Diag-16 + 双对角 FP32 精确分离（关键突破）**：
   - 将每个 $16 \times 16$ 对角块按 `i == j`、`i == j + 1` 与长尾 `i >= j + 2` 拆分：
     - **`i == j`（$\exp(0) = 1.0$）与 `i == j + 1`（$\exp(-2.5) \approx 0.08$）**：在 AIV 复用已加载的 `kNorm / qNorm` 以纯 FP32 向量精确计算，保证 `dG = q*dq + k*dk_pos - k*dk_neg` 中主导项在 FP32 下**比特级对消**（`A_log / dt_bias` 精度从 `0.53` 跃升至 `0.9994–0.9998`）；
     - FP32 相邻项覆盖每个 64-token chunk 的全部 63 对，包括跨 16-token 块的 `15→16`、`31→32`、`47→48`；这些项从 BF16 Cube strip 中置零，由 FP32 路径各计算一次，避免门控梯度在反向累加时放大舍入误差。独立逐 token 递推回归入口为 `python -m pytest tests/torch/test_mega_kda_bwd.py -q`。
     - **长尾 `i >= j + 2`（$\le 0.0067$）**：在 `lower_bound >= -5.5` 时取块中点 `rMid = base + 8` 作为参考点（$|\Delta G| \le 40$ 严格在 BF16 安全区间内且零动态范围损失），下沉为 AIC 上 8 个极小 `32×16×128 / 16×32×128` Cube Mmad，将 AIV 侧从 544 次逐行标量循环锐减至 4 轮 16-row 向量缩放；
     - 无界模式（`lower_bound=None`）自动走 64 轮 FP32 批处理 AIV 兜底路径（`fla_npu` 在 910B 上不支持 `safe_gate=False`，而 MegaKDA 原生支持且全部 14 项输出/梯度与 Eager 对齐至 `cos = 0.99988–0.999970`）。
4. **CP>1 反向仿射后缀扫描**：前向 $H_{r+1} = A_r H_r + B_r$ 对应反向伴随递推 $dH_r = A_r^T dH_{r+1} + D_r$（同样满足严格结合律），复用前向已缓存的 $A_r$ 直接执行 1 轮并行 SHMEM `allgather` 或 $\lceil \log_2 \text{CP} \rceil$ 轮反向 Tree-Scan；前置因果卷积的反向传递则通过 36 KB 反向 SHMEM Halo（`rank -> rank - 1` 传前 3 个 token 的 `du[0..2]`）实现跨卡无缝拼接。

### 7.3 整层训练前反向实测结果（Ascend 910B3，最终发布 Wheel）

> **配置**：`D=2048, H=16, d=128, BF16, chunk_size=64, lower_bound=-5.0, warmup=5, iters=20`。
> **性能基线**：MindSpeed-MM 整层 + **`fla_npu` 最快训练配置**（`chunk_kda_fwd` + `chunk_kda_bwd(disable_recompute=True)` + HCCL Ulysses）。
> **精度标杆**：MindSpeed-MM 原生 Eager `chunk_kda_naive.py` Autograd（16K 下对比 `fla_npu`）。

#### 1. `CP=1`（单卡）

| 序列 `S` | 配置 | `fla_npu` Fwd / Bwd / **Tot** | `MegaKda` Fwd / Bwd / **Tot** | Fwd / Bwd / **Tot 加速比** | 全梯度精度 vs Eager（14 项） |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **2048** | 默认低秩门控 | `2.12 / 4.67 / 6.79 ms` | `1.52 / 3.12 / 4.64 ms` | `1.40× / 1.50×` / **`1.46× (+46.4%)`** | `out/dx/权重`: `0.999959–0.999975`；`A_log/dt_bias`: `0.99963 / 0.99946` |
| **2048** | `--full-rank-gate` | `2.13 / 4.91 / 7.04 ms` | `1.58 / 3.47 / 5.04 ms` | `1.35× / 1.42×` / **`1.40× (+39.6%)`** | `out/dx/权重`: `0.999961–0.999976`；`A_log/dt_bias`: `0.99992 / 0.99967` |
| **2048** | `lower_bound=None` | *(`fla_npu` 910B 报错不支持)* | *原生支持* | — | `out/dx/权重`: `0.999961–0.999970`；`A_log/dt_bias`: `0.99989 / 0.99988` |
| **4096** | 默认低秩门控 | `2.79 / 6.79 / 9.58 ms` | `2.24 / 5.35 / 7.59 ms` | `1.24× / 1.27×` / **`1.26× (+26.2%)`** | `out/dx/权重`: `0.999958–0.999974`；`A_log/dt_bias`: `0.99983 / 0.99938` |
| **8192** | 默认低秩门控 | `4.97 / 11.11 / 16.07 ms` | `4.09 / 9.85 / 13.94 ms` | `1.21× / 1.13×` / **`1.15× (+15.3%)`** | `out/dx/权重`: `0.999958–0.999974`；`A_log/dt_bias`: `0.99938 / 0.99947` |

#### 2. `CP=2` 与 `CP=4`（多卡状态传递 SHMEM vs HCCL Ulysses `fla_npu`）

| CP | `S_full` (`S_local`) | `fla_npu` Fwd / Bwd / **Tot** | `MegaKda (allgather)` Fwd / Bwd / **Tot** | `MegaKda (prefix_sum)` Fwd / Bwd / **Tot** | **最优总加速比** | `dx / f_b / A_log` 精度 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CP=2** | **2048** (1024) | `4.40 / 6.33 / 10.73 ms` | `2.07 / 2.81 / 4.88 ms` (`2.20×`) | `1.84 / 2.89 / 4.73 ms` (`2.27×`) | **`2.27× (+126.9%)`** | `0.999965 / 0.999955 / 0.99961` |
| **CP=2** | **4096** (2048) | `4.43 / 6.66 / 11.09 ms` | `2.52 / 3.88 / 6.40 ms` (`1.73×`) | `2.18 / 3.96 / 6.14 ms` (`1.81×`) | **`1.81× (+80.8%)`** | `0.999965 / 0.999955 / 0.99983` |
| **CP=2** | **8192** (4096) | `6.59 / 11.02 / 17.61 ms` | `3.20 / 6.30 / 9.49 ms` (`1.85×`) | `3.22 / 6.51 / 9.73 ms` (`1.81×`) | **`1.85× (+85.5%)`** | `0.999965 / 0.999955 / 0.99936` |
| **CP=4** | **2048** (512) | `4.85 / 6.83 / 11.67 ms` | `1.79 / 2.43 / 4.22 ms` (`2.77×`) | `1.83 / 2.56 / 4.39 ms` (`2.66×`) | **`2.77× (+176.7%)`** | `0.999965 / 0.999643 / 0.99878` |
| **CP=4** | **4096** (1024) | `4.90 / 7.32 / 12.21 ms` | `2.42 / 3.00 / 5.42 ms` (`2.25×`) | `2.11 / 3.23 / 5.34 ms` (`2.29×`) | **`2.29× (+128.8%)`** | `0.999965 / 0.999788 / 0.99944` |
| **CP=4** | **8192** (2048) | `6.28 / 7.18 / 13.45 ms` | `2.39 / 4.11 / 6.50 ms` (`2.07×`) | `2.59 / 4.35 / 6.94 ms` (`1.94×`) | **`2.07× (+107.1%)`** | `0.999965 / 0.999858 / 0.99908` |
| **CP=4** | **16384** (4096) | `7.21 / 10.56 / 17.77 ms` | `3.50 / 6.38 / 9.87 ms` (`1.80×`) | `4.06 / 6.86 / 10.92 ms` (`1.63×`) | **`1.80× (+80.0%)`** | vs `fla_npu`: `0.999965 / 0.999892 / 0.99964` |

> [!NOTE]
> `CP=2` 下同步验证了可微 `ulysses` 模式，全部 14 项输出/梯度与 `allgather` / `prefix_sum` 保持同量级对齐（`dx cos=0.999965`），整层前反向较 `fla_npu` 仍快 **1.09×–1.14×**。

#### 3. 训练评测复现命令（`tests/torch/benchmark_mega_kda_bwd.py`）

```bash
source /home/qinhaibo/Ascend/cann-9.2.0/set_env.sh
export PATH=/home/qinhaibo/miniforge3/envs/hyper-multicore-gemini/bin:$PATH
source /home/qinhaibo/code/hyper-multicore-gemini/build/native/payload/hyper_multicore/lib/set_env.bash
cd /home/qinhaibo/code/hyper-multicore-gemini

# CP=1 (2K / 4K / 8K)
for S in 2048 4096 8192; do
  ASCEND_RT_VISIBLE_DEVICES=0 python3 tests/torch/benchmark_mega_kda_bwd.py \
    --seq-full $S --warmup 5 --iters 20
done

# CP=2 (allgather / prefix_sum / ulysses)
for S in 2048 4096 8192; do
  ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29631 \
    tests/torch/benchmark_mega_kda_bwd.py --seq-full $S \
    --cp-modes allgather,prefix_sum,ulysses --warmup 5 --iters 20
done

# CP=4 (2K ~ 16K; 16K 加 --skip-eager)
for S in 2048 4096 8192 16384; do
  EXTRA=""; [ $S -ge 16384 ] && EXTRA="--skip-eager"
  ASCEND_RT_VISIBLE_DEVICES=0,1,6,7 torchrun --nproc_per_node=4 --master_port=29632 \
    tests/torch/benchmark_mega_kda_bwd.py --seq-full $S \
    --cp-modes allgather,prefix_sum $EXTRA --warmup 5 --iters 20
done
```
