# MegaKDA（Ascend 950DT / Arch35）架构设计与工程优化文档

> **目标平台**：Ascend 950PR / 950DT（Atlas A5，`ascend950`，`arch35 / DAV_3510`，单卡 32 AIC / 64 AIV，143 GB HBM，128 MB L2），CANN `9.2.2`  
> **锁定上游基线**：`flashserve/flash-linear-attention-npu`（分支 `v26.11.0`，Tag `v26.11.0-release`，版本 `26.11.0` / `flash-linear-attention-npu-a5`，`commit: b2155d74d3e925c540c4b80d27e8d75846549214`）+ `cann/catlass`（`commit: 41bf90da655bba3c66d0acd7e00abe33960ecfd6`）+ `cann/ops-nn`（`v9.2.0`）+ `cann/ops-tensor`（`blaze` `c350b98e15`）+ `cann/shmem`（`v1.8.0`）  
> **使用手册**：公开接口与接入方式见 [MegaKDA](../mega_kda.md)。  
> **记号约定**：本文以抽象符号 $H$（注意力头数）、$D$（单头维度）、$d_{\text{model}}$（隐藏层维度）、$W$（短卷积核宽）、$C$（算法分块大小）描述计算形态；评估配置统一记为 **配置 A（标准头数配置）** 与 **配置 B（高头数大投影配置）**，不涉及具体模型配置参数。

---

## 1. 硬件特征与技术路线选型

### 1.1 Ascend 950DT（`arch35`）关键硬件特征

1. **片上 `L0C → UB` 直通通路（`CopyL0CToUB`）**：Cube 计算输出的中间矩阵可直接流入 UB，避免经 GM 绕行，大幅降低 KDA 分块核与 CP 状态归并的 HBM 带宽压力。
2. **原生 SIMD-Regbase（MicroAPI）向量指令与更高算力密度**：支持 `regbase` 向量指令、硬件 FMA（`MulAddDst`）及 1-ULP 快速超越函数；上游 `chunk_kda_bwd_finalize/arch35` 已内置 Q/K L2Norm 反向。
3. **高计算访存比放大外围与通信开销**：单卡算力提升后，离散分段执行引入的布局转换（`Transpose`/`ConcatD`/`ViewCopy`）、独立向量算子 HBM 往返、Kernel 启动气泡与同步 HCCL CP 通信成为整层主要瓶颈。

### 1.2 技术方案对比与分期定位

| 方案 | 技术组合 | 兼容单持久核 | 定位与决策 |
| :--- | :--- | :---: | :--- |
| **方案 A-1（当前交付主路径）** | **`hyper-multicore` AIMix 持久核 + `flash-linear-attention-npu`（`v26.11.0-release`）`arch35` KDA 拆解件套 + 自研 SIMD-Regbase 外围融合核 + 无 `SyncAll` Dual-QP UDMA SHMEM CP（纯 BF16，外部 `QKV/O Proj` 解耦）** | **支持** | **当前主交付实现**：覆盖 `CP=1/2/4/8` 定长与非 64 对齐变长训练（`save` / `recompute`），并内置可选核内 BF16 `G/O Proj` 融合能力 |
| **方案 A-2（二期量化扩展）** | 在方案 A-1 基础上扩展 `arch35` MXFP8 投影流水（`DynamicMxQuant + BlazeBMM`）与 `secondary` 候选窗口 `dW` 并发重叠 | **支持（调度底座已就绪）** | 面向后续 MXFP8 训练场景，进一步压缩外部大投影耗时 |
| **方案 B（CANN 内置大算子）** | CANN 内置独立 KDA 算子（9.2.2 含 `aclnn_chunk_kda_fwd`；9.3.0 含 `FlashKDA`/`FlashKDAGrad`） | **不支持** | 不提供可 C++ 内联源码且自带独占 Persistent 调度器，无法嵌入持久核编排，且 9.2.2 不含训练反向算子 |
| **方案 C（推理专用路径）** | Prefill：`chunk_kda_fwd_fused`（$C=32$ 单 Kernel 全融合）；Decode：`recurrent_kda/arch35` | 独立推理路径 | 面向线上低延迟推理，不在训练融合交付范围 |

### 1.3 与 `fla_npu` 正向大融合算子的能力边界

| 算子形态 | 算法分块 | 支持训练反向 | 支持 `CP > 1` | 融合范围与实测边界 |
| :--- | :---: | :---: | :---: | :--- |
| **`chunk_kda_fwd`** | $C=64$ | **支持** | **不支持** | 仅融合 KDA 内部（不含 `ShortConv1d+SiLU` 与 `Gated-RMSNorm`，`BSND/TND` 输入在 L2 仍需转置）；950DT 非对齐变长下内部仍分 4 阶段提交，单卡仅比 3 算子拆解版快 `0.012–0.068 ms` |
| **`chunk_kda_fwd_fused`** | $C=32$ | **不支持**（路由层显式拒绝导出反向中间量） | **不支持** | 950 专属推理 Prefill 单 Kernel，片上单遍计算无中间量落盘；纯前向快于训练态 $C=64$ 核，但不可用于训练 |

---

## 2. 核心架构与硬件定向优化

### 2.1 全链路融合流水架构

```mermaid
flowchart LR
    subgraph FWD["950DT 前向持久核（外围 BSND/TND 零转置，单次 Kernel 启动）"]
        F0["外部 BF16 Q/K/V/f/b/g Proj"] --> F1["ShortConv1d+SiLU + CP Halo<br/>纯 AIV (SIMD-Regbase)"]
        F1 --> F2["chunk_kda_fwd_prepare (A1)<br/>MIX 1:2 (BSND进, arch35 L0C→UB)"]
        F2 --> F3["PreProcessFwd (A7) + SHMEM<br/>按文档直接交换或倍增前缀和"]
        F3 --> F4["同一文档内按顺序归并状态"]
        F4 --> F5["chunk_fwd_h (A2, USE_GK=1)<br/>MIX 1:2 (arch35 L0C→UB)"]
        F5 --> F6["chunk_kda_fwd_finalize (A3)<br/>纯 AIC (BSND/TND出)"]
        F6 --> F7["GatedRMSNorm<br/>纯 AIV (SIMD-Regbase)"]
        F7 --> F8["外部 BF16 OutProj"]
    end

    subgraph BWD["950DT 反向持久核（save / recompute 双模式，单次 Kernel 启动）"]
        B1["外部 BF16 OutProj dX/dW"] --> B2["GatedRMSNormBwd + NormWReduce<br/>纯 AIV (2-row 交错 SIMD-Regbase)"]
        B2 --> B3["[recompute 可选] bwd_recompute + fwd_h"]
        B3 --> B4["chunk_kda_bwd_prepare (A4)<br/>MIX 1:2 (BSND/TND进)"]
        B4 --> B5["PreProcessBwd (A8) + SHMEM<br/>按文档反向交换与归并"]
        B5 --> B6["dh0 Zero (AIV) + bwd_dhu (A5)<br/>MIX 1:2 (已剥离 SyncAll)"]
        B6 --> B7["chunk_kda_bwd_finalize (A6)<br/>MIX 1:2 (内置 L2Norm 反向, BSND出)"]
        B7 --> B8["ShortConvSiluBwd (23-reg FMA)<br/>∥ BetaSigmoidBwd<br/>∥ ParamAllGather(升序确定性) + ConvHaloBwd"]
        B8 --> B9["外部 BF16 Q/K/V/f/b/g Proj dX/dW"]
    end
```

### 2.2 五项核心工程优化

1. **外围统一 `BSND / TND` 零转置直连与共享 Arena 显存复用**
   - 外部投影与外围向量核天然为 token-major（`BSND/TND`），通过扩展上游 A1/A3/A4/A6 边界核支持 token-major Head-Group stride，消除 40 余次 `Transpose`、`ConcatD`、`ZerosLike`、`ViewCopy`、`Cast`、`Slice` 布局胶水算子。
   - 内部计算临时区统一采用每设备偏移-0 临时缓冲复用（ephemeral scratch），并在 Host 侧缓存 SliceSpec 与前反向 `saved_core_views`，显著压低峰值显存（降低 `2.5×–6.7×`）与 Host 调度开销。
   - 变长序列的前反向计划按各自的文档切分生成。若核数、任务与事件容量、事件依赖和每个阶段的任务类型、记录偏移、工作核范围及触发条件全部相同，Host 可复用已序列化的只读工作队列。进程内最多保留 32 项。子任务记录、设备事件、通信代次和工作区仍按原有计划和流管理。

2. **自研 950DT SIMD-Regbase 融合外围向量核（`kda950_outer_{fwd,bwd}.h`）**
   - 实机 Profiler 表明，上游独立 3×`CausalConv1dBwd` 占基线非 Linear 设备耗时的 **27.8%**，是最大单点瓶颈。
   - 在持久核内以 MicroAPI `VF_CALL` 全线重写外围向量核，启用硬件 FMA（`MulAddDst`）、`Neg` 及显式 `PRECISION_1ULP_FTZ_TRUE` 快速超越函数，去除前向冗余中间 BF16 舍入；
   - `ShortConvSiluBwd` 消除向量寄存器溢出（**29 → 23 regs**），模板特化 `<bool HAS_RESET>` 无分支 4 路交错 2-row FMA 循环，并采用 `HT=2, BT=56, N_TB=4` 密集 UB 分块（约 219.5 KiB）与向量化 `Gather` 归约 `dw`，短卷积反向实测提速 **`1.71×`**。

3. **无 `SyncAll` Dual-QP UDMA SHMEM CP 与片上直通 MIX 状态归并（`kda950_cp_{shmem,merge}.h`）**
   - **文档范围**　Host 用全局文档边界求出穿过分片左右两端的文档及其实际 rank 范围。前向从左到右传递状态，反向从右到左。两端属于不同文档时，先发送本卡发起的文档状态，再接收并归并另一篇文档的状态。仅与本卡相关的文档跳过 A7/A8 和跨卡状态交换。
   - **边界计算**　每段用仿射变换 `S_out = M @ S_in + B` 表示。前向首卡和反向末卡在对应方向的输入为零，A7/A8 只计算 B 并以连续 FP32 格式写入发送区。中间卡保留 M 和 B，末端只接收。归并时先读首个 B，再应用后续变换。
   - **状态计算分批**　设设备实际 AIC 数为 C。头数不超过 C 时沿用原有单批调度。超过 C 时，前向 A7 和反向 A8 按头号顺序分批，每批最多 C 个头，每个头由一个 AIC 和两个 AIV 处理。尾批只调度剩余头所需的核，完成事件按实际参与的核数计数。例如 32 个 AIC 处理 65 个头时分为 32、32、1 三批。A8 通过半头切分复用片上状态路径。批间依次复用工作区，写入各自的头区间。最后一批完成后统一交换状态，G 投影或梯度计算只调度一次。
   - **协议选择**　设一篇文档跨越 p 个 rank。`auto` 在 p 为 2 到 8 且 AIV 数量足够时直接交换，使用 Fixpipe 从 L0C 到 UB 归并。其余跨卡文档采用倍增扫描，在 O(log p) 轮内完成合并和最终一跳。倍增结果已包含文档起点后，后续传输仅需 B。状态交换使用文档内相对 rank，访问 SHMEM 前加回组内起始 rank。
   - **接收区复用**　文档边界变化可能让一对 rank 连续多轮没有通信。各 rank 仍推进代次，接收方在有数据依赖的轮次开始时发布可写代次，发送方等到当前代次才写入。可写信号按方向、传输类型和 rank 距离区分。同一条流保证旧数据已消费完毕。
   - **反向参数归约与 Halo 并发**　当 `reduce_param_grads=False` 时，保留卡内分块归约并写回本地梯度，跳过参数打包、通信和对应的 ACK。Halo 在本地梯度就绪后使用全部 AIV，保留短尾 dbeta 的依赖。启用内部参数归约时，CP≤8 且 AIV 数量足够时，六项内部参数梯度通过 Direct AllGather 按 rank 升序累加。多块卷积将参数打包融合到本地归约，单块卷积增加独立打包任务。两者使用相同的数据和 ACK 槽，避免序列长度切换时等待未写入的旧代次。其他配置按头数选择融合或分步的蝶形归约。
   - **反向边界与写回**　Halo 发送方按首段终点控制有效输入，接收方按末段起点限制梯度累加。预处理的补齐槽参与 AIC/AIV 握手，只有有效槽能写回。拆分行数为零时跳过对应向量操作和搬运。

4. **AIMix 持久核轻量轮询协议与编译管线调优**
   - 在 `worker_kernel.h` 中引入 `Kda950InvocationProtocol`，将 GM Event 轮询周期降至 **250 cycles（约 0.25 us）**；
   - 针对 `HyperMegaKda950` 启用 `--cce-auto-sync=off` 与 `-mllvm -cce-aicore-dcci-before-kernel-end=false`，配合严格显式屏障消除保守同步与退出 DCCI 刷新开销。

5. **可选核内纯 BF16 投影融合与 `secondary` 候选窗口**
   - `MixGroupScheduleBuilder` 支持 `secondary` 候选窗口接口，允许纯 AIC 非 MIX 任务在等待纯 AIV 或 CP 期间乱序重叠执行；核内已支持纯 BF16 `Blaze GEMM` 可选融合 `g_proj` / `o_proj`，并为二期方案 A-2（MXFP8 投影流水 + `dW` 重叠）保留完整调度底座。
   - F_B 和 G_B 的输入梯度形状为 `[M, K] × [K, 128]`。当 M 是 128 的倍数、K 至少为 4096 且按 256 对齐时，计划按本任务分配的 Cube 数选择每块 64 或 128 行，优先选能在一轮内完成的较小块。每个 Cube 负责所分行的全部 128 列，按原顺序累加完整 K 维。需要多轮或形状不匹配时沿用 Blaze 默认分块。

---

## 3. 调度协同、`arch35` 同步契约与锁定 Patch 清单

### 3.1 `arch35` 同步安全与确定性契约

1. **MIX 顺序锁定（Order-Locking）**：同一物理核组 `(c, 2c, 2c+1)` 的所有 MIX 任务必须按一致顺序进入 `primary` 窗口且 `ready_depth = 0`（由 `validate_mix_pairing` 强制校验）；下游 GM Event 汇聚阈值为 `3 * K`。
2. **`<0x4>` 严格 1:2 同步与退出配平**：Ascend 950 上 `<0x4>` 按 subblock 分槽实现 1 AIC ↔ 2 AIV 同步，禁止降级为 `<0x2>`；剥离 A5/A6 全局 `SyncAll` 后，核退出前必须将未消费 CrossCore Flag（含 `TASK_L1_FREE`、`ZB_FREE` credits）严格配平并执行 `PipeBarrier<PIPE_ALL>()`。
3. **`--cce-auto-sync=off` 跨管线屏障约束**：凡涉及 `PIPE_V` 归约结果与 `MTE2`/`MTE3` 交接的临界区（例如 `RunKda950CpDirectParamSumUnpackAiv` 的多 Rank 累加循环尾），必须使用 `PipeBarrier<PIPE_ALL>()` 而非 `PipeBarrier<PIPE_V>()`，确保 0-ULP 确定性。

### 3.2 `flash-linear-attention-npu`（分支 `v26.11.0` / `v26.11.0-release`）锁定 Patch 清单

通过 `dependencies.lock.json` 与 `assemble_multicore_source.py` 锁定上游 `b2155d74d3e925c540c4b80d27e8d75846549214` 仅导出 `arch35` 核源码：

| 编号 | 上游 `arch35` 算子 | 核型 | 锁定 Patch 与核心改造 | `SyncAll` 处理 |
| :---: | :--- | :---: | :--- | :--- |
| **A1** | `chunk_kda_fwd_prepare` | MIX 1:2 | `a1_fwd_prepare_arch35_logical_core.patch`：逻辑核化、Arena 切换、token-major stride | 0 处 |
| **A2** | `chunk_fwd_h` (`USE_GK=1`) | MIX 1:2 | `a2_fwd_h_arch35_logical_core.patch`：逻辑核化、FP32 状态接口、变长负载均衡 | 0 处 |
| **A3** | `chunk_kda_fwd_finalize` | 纯 AIC | `a3_fwd_finalize_arch35_logical_core.patch`：逻辑核化、token-major 输出 stride | 0 处 |
| **A4** | `chunk_kda_bwd_prepare` | MIX 1:2 | `a4_bwd_prepare_arch35_logical_core.patch`：逻辑核化、token-major `do` 输入 | 0 处 |
| **A5** | `chunk_gated_delta_rule_bwd_dhu` | MIX 1:2 | `a5_bwd_dhu_arch35_logical_core.patch`：逻辑核化、剥离 `dh0` 清零与 `SyncAll`（改前置纯 AIV Zero Task） | **剥离 1 处** |
| **A6** | `chunk_kda_bwd_finalize` | MIX 1:2 | `a6_bwd_finalize_arch35_logical_core.patch`：逻辑核化、剥离外壳 `SyncAll`、退出 credit 严格配平、FP32 `betaEff` | **剥离 1 处** |
| **A7/A8** | `pre_process_{fwd,bwd}_kernel_merged` | MIX 1:2 | `a7/a8_pre_process_*_arch35_logical_core.patch`：逻辑核化、token-major `do`、`commSend` 零拷贝直写、洁净退出。`doc_source_state.patch` 在文档传递起点跳过 M 的计算与写回。`hm_l1.patch` 让 T1 在 L1 内交接并重叠状态写回和预取 | 0 处 |

A7 和 A8 仍在原来的位置将 T1 从 FP32 舍入为 BF16。A7 先发布 H，Cube 读取 W、H 并预取 K 时，两个 AIV 用独立的 UB 暂存区回写 M。第一个块和只计算 B 的路径沿用一次通知。A8 在两个 AIV 分担一个头、K 和 V 均为 128、块长为 64 的 BF16 路径复用同一份 W，按原来的两个 128 维分块依次累加。两个窗口各保留一份衰减向量，当前状态写回后即可通知 Cube，同时准备后续块的输入。工作区布局、跨卡数据格式及通信顺序保持不变。

---

## 4. 基线剖析与全矩阵实测评估

### 4.1 `fla_allgather` 基线构成与收益来源

除 8 个外部 `nn.Linear` 投影外，`fla_allgather` 基线（`CP=8` 配置 A `dense_4k`）单步稳态 Ascend Profiler 统计如下：
- **`fla_npu.ops.ascendc` 算子占非 Linear 耗时的 76.8%**：KDA 核心与 CP 摘要/归并（9 次，`2,846.4 us`，48.9%）+ 3×`CausalConv1d`/`CausalConv1dBwd`（6 次，`1,620.2 us`，27.8%）；
- **其余 23.2%**：HCCL 4 次同步 AllGather（8 次，`573.3 us`，9.9%）+ CANN/ATen 布局与胶水算子（41 次，`506.2 us`，8.7%）+ Gated-RMSNorm/SiLU/BetaSigmoidBwd（11 次，`271.7 us`，4.7%）。
- MegaKda 将 **75 个离散 Kernel + 4 次同步 HCCL** 收敛为前/反向各 **1 次持久核启动**，叠加 `ShortConvSiluBwd` 重写与 Dual-QP UDMA SHMEM + 片上直通 MIX Merge，实现端到端结构性加速。

### 4.2 全矩阵实测性能汇总（外部 `nn.Linear` 均不融合，单位：ms）

评估矩阵覆盖 **配置 A / 配置 B** × **`CP=1/2/4/8`** × **`save` / `recompute`** × **6 组定长/非 64 对齐变长用例**（`dense_1k/2k/4k`、`varlen_1k/2k/4k`），对标同口径 `fla_allgather` / `fla_allgather_recompute`：

#### 配置 A（标准头数配置，`save` 模式）

| CP | `dense_1k` FULL / CORE | `dense_2k` FULL / CORE | `dense_4k` FULL / CORE | `varlen_1k` FULL / CORE | `varlen_2k` FULL / CORE | `varlen_4k` FULL / CORE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CP=1** | `4.245→2.177` (**`1.95×`**) / `3.094→0.924` (`3.35×`) | `5.396→3.991` (**`1.35×`**) / `3.295→1.474` (`2.24×`) | `9.110→7.613` (**`1.20×`**) / `4.169→2.560` (`1.63×`) | `4.093→2.268` (**`1.80×`**) / `2.996→1.011` (`2.96×`) | `5.460→4.013` (**`1.36×`**) / `3.202→1.498` (`2.14×`) | `9.119→7.597` (**`1.20×`**) / `4.170→2.547` (`1.64×`) |
| **CP=2** | `5.856→2.836` (**`2.06×`**) / `5.038→1.611` (`3.13×`) | `6.612→4.797` (**`1.38×`**) / `4.740→2.346` (`2.02×`) | `10.701→8.898` (**`1.20×`**) / `6.023→3.914` (`1.54×`) | `5.994→2.718` (**`2.21×`**) / `4.792→1.498` (`3.20×`) | `6.379→4.338` (**`1.47×`**) / `4.462→1.900` (`2.35×`) | `9.959→8.116` (**`1.23×`**) / `5.326→3.143` (`1.69×`) |
| **CP=4** | `6.313→2.880` (**`2.19×`**) / `4.102→1.656` (`2.48×`) | `6.435→4.823` (**`1.33×`**) / `5.596→2.384` (`2.35×`) | `10.806→8.924` (**`1.21×`**) / `5.940→3.942` (`1.51×`) | `5.176→2.989` (**`1.73×`**) / `4.026→1.764` (`2.28×`) | `6.362→4.951` (**`1.28×`**) / `4.390→2.520` (`1.74×`) | `10.868→9.392` (**`1.16×`**) / `6.022→4.421` (`1.36×`) |
| **CP=8** | `5.367→3.105` (**`1.73×`**) / `4.129→1.819` (`2.27×`) | `6.655→4.999` (**`1.33×`**) / `4.567→2.560` (`1.78×`) | `11.026→9.145` (**`1.21×`**) / `6.193→4.137` (`1.50×`) | `5.225→3.258` (**`1.60×`**) / `4.188→1.873` (`2.24×`) | `6.602→5.122` (**`1.29×`**) / `4.566→2.698` (`1.69×`) | `11.128→9.573` (**`1.16×`**) / `6.212→4.595` (`1.35×`) |

- 配置 A `recompute` 模式全矩阵加速范围：FULL **`1.12×–2.16×`**，CORE **`1.26×–2.96×`**。

#### 配置 B（高头数大投影配置，`save` 模式）

| CP | `dense_1k` FULL / CORE | `dense_2k` FULL / CORE | `dense_4k` FULL / CORE | `varlen_1k` FULL / CORE | `varlen_2k` FULL / CORE | `varlen_4k` FULL / CORE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CP=1** | `10.150→5.532` (**`1.83×`**) / `6.738→1.850` (`3.64×`) | `15.105→10.674` (**`1.42×`**) / `7.767→3.322` (`2.34×`) | `25.670→20.895` (**`1.23×`**) / `10.943→6.198` (`1.77×`) | `10.207→5.862` (**`1.74×`**) / `6.695→2.180` (`3.07×`) | `15.516→11.006` (**`1.41×`**) / `8.194→3.664` (`2.24×`) | `26.229→21.437` (**`1.22×`**) / `11.498→6.734` (`1.71×`) |
| **CP=2** | `11.485→6.922` (**`1.66×`**) / `8.122→3.309` (`2.45×`) | `17.402→12.545` (**`1.39×`**) / `10.057→5.266` (`1.91×`) | `29.966→24.114` (**`1.24×`**) / `15.154→9.475` (`1.60×`) | `11.151→6.684` (**`1.67×`**) / `7.785→3.087` (`2.52×`) | `16.301→11.709` (**`1.39×`**) / `8.976→4.426` (`2.03×`) | `28.005→22.174` (**`1.26×`**) / `13.185→7.564` (`1.74×`) |
| **CP=4** | `11.700→7.051` (**`1.66×`**) / `8.323→3.461` (`2.40×`) | `17.676→12.674` (**`1.39×`**) / `10.272→5.420` (`1.90×`) | `30.194→24.247` (**`1.25×`**) / `15.363→9.649` (`1.59×`) | `11.629→7.345` (**`1.58×`**) / `8.251→3.764` (`2.19×`) | `17.653→13.027` (**`1.36×`**) / `10.293→5.792` (`1.78×`) | `30.413→25.261` (**`1.20×`**) / `15.587→10.685` (`1.46×`) |
| **CP=8** | `12.248→7.313` (**`1.67×`**) / `8.929→3.770` (`2.37×`) | `18.162→12.920` (**`1.41×`**) / `10.892→5.708` (`1.91×`) | `30.731→24.509` (**`1.25×`**) / `15.912→9.959` (`1.60×`) | `12.267→7.558` (**`1.62×`**) / `8.846→4.059` (`2.18×`) | `18.134→13.230` (**`1.37×`**) / `10.757→6.045` (`1.78×`) | `31.183→25.806` (**`1.21×`**) / `16.334→11.084` (`1.47×`) |

- 配置 B `recompute` 模式全矩阵加速范围：FULL **`1.16×–1.68×`**，CORE **`1.33×–2.82×`**。

### 4.3 精度与确定性校验汇总

在配置 A 与配置 B 的全部 `CP=1/2/4/8` × 6 用例 × 7 路核心输出与梯度（`out`、`dx`、`dq_proj`、`dk_proj`、`dv_proj`、`dg_proj`、`do_proj`）上，合计完成 **672 项张量级精度校验**（`save` 与 `recompute` 各 336 项）：
- **配置 A**：`ours_save` 与 `ours_recompute` 相对 L2 误差区间均为 **`0.686% – 0.825%`**（严格低于 `1.00%` 门禁）；
- **配置 B**：`ours_save` 与 `ours_recompute` 相对 L2 误差区间均为 **`0.687% – 0.820%`**（严格低于 `1.00%` 门禁）；
- **确定性**：同输入重复执行在全部单卡与分布式用例、双模式下均为 **0-ULP 逐 bit 一致**。

---

## 5. 技术风险分析与缓解措施

| 风险项 | 严重度 | 触发条件与缓解措施 | 状态 |
| :--- | :---: | :--- | :---: |
| **`causal_conv1d_bwd` 性能瓶颈与 `SyncAll` 阻塞** | 高 | 以自研 23-reg 零溢出 SIMD-Regbase `ShortConvSiluBwd` 替代，零 `SyncAll` 且提速 `1.71×` | **已解决** |
| **A5 `<0x2>`/`<0x4>` 同步语义与 A6 credit 残留** | 高 | 保持 `<0x4>` 严格 1:2 分槽，A6 退出前显式配平 `TASK_L1_FREE`/`ZB_FREE` 并执行 `PipeBarrier<PIPE_ALL>()` | **已解决** |
| **`--cce-auto-sync=off` 下向量与 MTE 管线竞态** | 高 | 将多 Rank 确定性累加循环尾 `PipeBarrier<PIPE_V>()` 升级为 `PipeBarrier<PIPE_ALL>()`，恢复全矩阵 0-ULP 一致 | **已解决** |
| **变长跨 Rank 切分与空文档状态污染** | 中 | 在 `DirectMergeMix` UB 物化阶段显式执行变长跨文档清零，并在 `CP=2/4/8` 非对齐变长全矩阵验证通过 | **已解决** |
| **二期 MXFP8 量化投影与 `dW` Stream-K 归约** | 中 | 留待二期方案 A-2 启用时专项校验 `Beta Proj` BF16 隔离与 `dW` 非 Stream-K tiling 约束 | **二期跟踪** |
