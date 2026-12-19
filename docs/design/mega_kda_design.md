# MegaKDA 设计与开发记录

本文面向需要维护、扩展或跨代迁移 MegaKDA 的开发者，系统记录基于 FlashServe 内核集成的架构设计、AIMIX 异构调度编排、外围 AIV 流水线优化、SHMEM v1.8.0 上下文并行实现、各阶段开发里程碑、缺陷定位修复以及脱敏后的精度与性能评估数据。公开接口与调用示例见[MegaKDA 特性指南](../mega_kda.md)；设备 runtime 与公共任务框架见[系统架构](../architecture.md)。

## 1. 设计目标与整体架构

MegaKDA 将 Kimi Delta Attention 核心计算流（`ShortConv1d + SiLU + Q/K L2Norm + Chunked KDA Recurrence + GatedRMSNorm`）与跨卡 Context Parallelism 通信统一编排为单次持久化 megakernel，消除离散算子发射开销与中间结果冗余 HBM 往返，并在纯向量波次期间调度空闲 AIC 执行线性投影计算以提升异构硬件利用率。

整体采用核外 L2Norm 方案（Scheme C）：KDA 核心阶段（P1–P7）关闭核内 L2Norm，将 `ShortConv1d + SiLU + Q/K L2Norm` 与 `GatedRMSNorm` 完整下沉至纯 AIV 外围内核，从而维持 P1–P7 原始高效率分块布局，同时在外围向量波次自然暴露可被 AIC 并发利用的调度窗口。

| 模块层级 | 源码位置 | 核心职责 |
| --- | --- | --- |
| Python 模块与自动微分 | `hyper_multicore/modules/mega_kda/module.py` | 公开 `MegaKda` 接口、Host 缓存管理、自动微分上下文、MatMulV3 融合回退逻辑 |
| 异构调度图编排 | `hyper_multicore/modules/mega_kda/plan.py` | 生成前反向 AIMIX 任务表、波次依赖事件、核分组映射与 CP 动态跳过策略 |
| 显存与缓存布局 | `hyper_multicore/modules/mega_kda/workspace.py`、`hyper_multicore/ops/common/mega_kda/fs_bwd_cache_layout.h` | 统一规划 `save` / `recompute` / `infer` 三态 `bwd_cache` 偏移与工作空间复用 |
| 分布式 CP 通信池 | `hyper_multicore/modules/mega_kda/cp_shmem.py`、`hyper_multicore/ops/common/mega_kda/fs_cp_shmem.h` | 基于内置 SHMEM v1.8.0 管理对称堆（64 MiB 对齐）、跨卡变长切片与 PrefixSum/SuffixSum 设备端扫描 |
| 前向持久化内核 | `hyper_multicore/ops/hyper_mega_kda/op_kernel/hyper_mega_kda.cpp`、`kda_fs_outer_fwd.h` | 调度 P1/P2/P3 核心计算、外围 AIV 卷积/归一化、`g_proj` 前向 MatMulV3 与 CP 状态扫描 |
| 反向持久化内核 | `hyper_multicore/ops/hyper_mega_kda_grad/op_kernel/hyper_mega_kda_grad.cpp`、`kda_fs_outer_bwd.h` | 调度 P4–P7 反向核心、外围 AIV 梯度与参数归约、`dW_o` / `g_proj` 反向 MatMulV3 与 CP 后缀扫描 |
| 满核 MatMul 适配 | `hyper_multicore/ops/common/matmul_task.h`、`hyper_multicore/tasks/matmul.py` | 封装 0-ULP `MatMulV3`（`ExecuteNT` / `ExecuteNN` / `ExecuteTN`）及 Host 侧 LRU Tiling 缓存 |

## 2. 异构调度编排与任务波次

在 Ascend 910C（1:2 异构配比，24 AIC + 48 AIV）上，前向与反向均通过 AIMIX 任务依赖图实现细粒度波次重叠，避免独立的清零波次与冗余全核屏障。

### 2.1 前向执行波次

```text
Wave 0+1 (并发重叠):
  - AIV (48 核): [CP>1] Conv Halo 交换 -> TASK_KDA_CONV (ShortConv + SiLU + Q/K L2Norm + g 转置)
  - AIC (24 核): [可选融合] g_out = X @ W_g^T (MatMulV3 ExecuteNT, 零前置依赖)
Wave 2 (MIX 1:2):
  - P1 (Intra-chunk WY & A_inv) -> 经 ev_p1 屏障保障 g_out 与卷积结果全局可见
Wave 3 (MIX 1:2):
  - P2 Pass 1 (局部块间状态递推与跨卡 Summary 聚合, BF16 Cube Mmad)
Wave 4 (MIX 1:2, 仅 CP>1):
  - RunFsCpScanFusedMix (SHMEM v1.8.0 Log2 PrefixSum) -> P2 Pass 2 (变长场景仅重放跨边界首文档)
Wave 5 (MIX 1:2):
  - P3 (块内注意力输出计算)
Wave 6 (纯 AIV):
  - TASK_KDA_NORM (GatedRMSNorm 输出与 rstd 缓存)
```

### 2.2 反向执行波次

```text
Wave 1 (并发重叠):
  - AIV (48 核): TASK_KDA_NORM_GRAD (计算 d_o_attn、d_g_out 及无原子 d_o_norm_w 分片)
  - AIC (24 核): [可选融合] dW_o = dY^T @ o_core (MatMulV3 ExecuteTN, mmKind=3, 零前置依赖)
Wave 2 (MIX 1:2):
  - P7 / P6 前置重算与准备（`recompute` 模式下按需恢复中间态）
Wave 3 (MIX 1:2):
  - P5 Pass 1 (反向状态梯度递推与跨卡 Suffix Summary 聚合)
Wave 4 (MIX 1:2, 仅 CP>1):
  - RunFsCpScanFusedMix (SHMEM v1.8.0 Log2 SuffixSum) -> P5 Pass 2 (变长场景仅重放跨边界尾文档)
Wave 5-6 (MIX 1:2):
  - P4 / P6 / P7 (完成 dQ、dK、dV、dG、dBeta 及 Stage12 中间参数梯度)
Wave 7 (并发重叠):
  - AIV (48 核): TASK_KDA_CONV_GRAD (L2Norm/SiLU/ShortConv 反向 + d_w_conv 归约 + 合并的 dA_log/d_dt_bias/d_o_norm_w 参数终归约)
  - AIC (24 核): [可选融合] dX_g = d_g_out @ W_g (ExecuteNN) 与 dW_g = d_g_out^T @ X (ExecuteTN)
```

### 2.3 MatMulV3 融合与零同步冲突机制

- **配置约束**：融合投影统一采用 `MM_CFG_NO_PRELOAD`（无 workspace 依赖、禁用 Split-K），以单次全核分发执行，确保与外部独立线性层 0-ULP 数值一致。
- **可见性保障**：前向 `g_out` 由 AIC 队列顺序及 `P1` 的 `ev_p1` 事件保证在 `TASK_KDA_NORM` 消费前完成落盘；反向 `dW_o` 在 Wave 1 零依赖发射，于 Wave 2 之前由 AIC 队列保序完成，不引入额外同步屏障。
- **安全回退**：Host 侧编译并 LRU 缓存 MatMul tiling，对于非 BF16 数据类型、矩阵维度非 16 对齐或需要 Split-K 的配置，自动回退至标准 `F.linear` / `torch.matmul`。

## 3. 核心与外围微架构优化

### 3.1 外围 AIV 访存合并与向量流水重构

针对 `TASK_KDA_CONV` 与 `TASK_KDA_CONV_GRAD` 存在的小突发跨步访存与串行向量屏障瓶颈，完成了两项定向重构：

- **前向 `kda_fs_outer_fwd.h`**：
  - Pass A 将单头 `256 B` 跨步读写升级为 `HT=4` 连续多头合并搬运（`1024 B` 突发），结合 `UnaryRepeatParams` 跨步 `Cast` 实现 UB 内零拷贝抽取，并以 `HardEvent` 双缓冲（Ping-Pong）实现 `MTE2 || V || MTE3` 三级流水并行，消除内循环 `PIPE_ALL` 及 `rstd` 写出阻塞。
  - Pass B（`g_in` 转置）采用 `HT_G=8`（`2048 B` 突发读取）配合 UB 跨步连续写出及 Ping-Pong 双缓冲。
  - 单波次实测收益（`S=4096`）：配置 A 耗时下降 `16.1%`（`862 -> 723 µs`），配置 B 耗时下降 `17.0%`（`2421 -> 2011 µs`）。
- **反向 `kda_fs_outer_bwd.h`**：
  - 将 `d_w_conv` 累加路径由每 32 行块 128 次串行 `Add + PipeBarrier<PIPE_V>()` 改造为 5 步向量树状归约（降至 24 次屏障）；卷积重算 `z` 与输入梯度 `dx` 累加统一替换为 `MulAddDst`。
  - 引入 `HT=2`（`512 B` 突发，在标准头数与大头数配置下均保持 100% 核间均衡）与 `x`/`dx` 双缓冲流水。
  - 单波次实测收益（`S=4096`）：配置 A 耗时下降 `25.4%`（`1769 -> 1319 µs`），配置 B 耗时下降 `27.3%`（`4869 -> 3541 µs`）。

### 3.2 CP=16 PrefixSum / SuffixSum 通信与计算优化

- **单边通信与流水化扫描**：`RunFsCpScanFusedMix` 采用 `round-outer` 方式批量发射 SHMEM `put_signal`，在通信传播期间重叠本地状态计算。
- **BF16 Cube 摘要矩阵乘**：`RunFsCpSummaryMix` 由 FP32 `Mmad` 升级为 BF16 Cube `Mmad`，直接从 GM 读取 BF16 形态的 `w` 与 `kg`，消除 FP32 转换开销与额外带宽占用。
- **反向矩阵转置消除与负载均衡**：反向扫描通过 Cube `LoadL0A_Trans_Fp32` 结合乘序变换（`recvM @ curM`）消除标量 128×128 转置；针对头数非核数整倍数的尾块场景采用 64 行 `split-tail` 负载均衡，并将单 `TPipe` 拆分为 Phase A/B 以满足 UB 预算。
- **变长单文档 Pass 2 重放**：跨卡变长序列中仅跨 rank 边界的首/尾文档依赖远端状态，前向 Pass 2 仅重放 `doc 0`（末 rank 跳过），反向 Pass 2 仅重放 `seqNum - 1`（首 rank 跳过），避免重复计算本地闭合文档。
- **SHMEM 堆对齐加固**：对称堆按 64 MiB 对齐分配，完整覆盖配置 B 及 `S=4096`（CP=16 全局 `64K`）等长序列并行训练场景。

### 3.3 波次合并与 Host 侧零冗余开销

- **反向波次合并**：移除独立的 `TASK_KDA_FS_DH0_ZERO` 清零波次；将 `FinalizeStage12`（`dA_log` / `d_dt_bias` 归约）与 `RunFsNormWeightReduceAiv`（`d_o_norm_w` 归约）合入 `TASK_KDA_CONV_GRAD`（`opKind=18`），减少 2 次整波同步屏障。
- **Host 侧全量缓存**：对设备核数（`_CUBE_CORE_CACHE`）、跨卡变长切片（`_slice_cache`）、`cu_seqlens`/`chunk_indices`（`_cu_ci_cache`）、依赖事件缓冲（`_event_cache`）及前后向调度计划（`_PLAN_CACHE` / `_BWD_PLAN_CACHE`）实施进程级缓存，同时将任务依赖轮询间隔调整为 `1 µs`。

## 4. 开发记录与里程碑提交

本特性在分支 `feat/mega-kda-flashserve`（基于 `origin/master` `36f95c1`）按阶段推进并完成 10 次功能与优化提交：

| 序号 | Commit | 开发阶段 | 核心交付与验证要点 |
| --- | --- | --- | --- |
| 1 | `532cdbb` | Phase 1 | 建立 AIMIX 1:2 异构调度器骨架，完成 FlashServe `P1` / `P3` 核心内核编译与单算子精度验证 |
| 2 | `312301a` | Phase 2 | 完成单卡前向 `HyperMegaKda`（`P1+P2+P3` + 外围 AIV 卷积/归一化）及 Stage R1 0-ULP Chunk Replay 验证 |
| 3 | `76f9ab3` | Phase 3 | 完成单卡反向 `HyperMegaKdaGrad`（`P4–P7` + 外围 AIV 梯度与参数归约），支持 `save` / `recompute` 双模式及 0-ULP 确定性 |
| 4 | `bb49968` | Phase 4 | 接入内置 SHMEM v1.8.0，实现 CP=16 前向 PrefixSum 与反向 SuffixSum 设备端状态扫描 |
| 5 | `1cbc680` | 回归扩展 | 将 CP=16 vs CP=1 等价性回归扩展至单卡 `1K/2K/4K` 定长及非 64 对齐变长序列（含局部非对齐尾块） |
| 6 | `8ba3122` | 整层基线 | 完成 CP=16 SHMEM 堆 64 MiB 对齐加固（支持大头数配置），构建整层 KDA 性能对标基准 `bench_kda_full_layer.py` |
| 7 | `709b3ff` | 调度优化 | 落地 Opt 1/2/3/5：变长单文档 Pass 2 重放、反向波次合并去屏障、流水化 split-tail CP Scan 与 Host 全量缓存 |
| 8 | `beef37b` | 异构融合 | 接入 0-ULP `MatMulV3` 融合 `g_proj` 前反向投影（AIC 与短卷积并发），并将 `RunFsCpSummaryMix` 升级为 BF16 Cube `Mmad` |
| 9 | `d43817a` | 访存与重叠 | 完成 `kda_fs_outer_fwd.h` / `kda_fs_outer_bwd.h` 合并突发与向量树归约重构，并将 `dW_o` 融合至 Bwd Wave 1 与 `NormGrad` 并发 |
| 10 | `9a6ef77` | 精度修复 | 修复 `RunFsGatedRmsNormBwdAiv` 反向投影项 `rstd^2` 遗漏一次 `rstd` 乘积及 `Brcb` 前 `PIPE_V` 屏障缺失问题，收紧测试断言至 `rel_l2 < 1%` |

### 4.1 关键缺陷分析与修复记录

在对比 CPU FP64 标杆的多尺度激活压力测试中，定位并修复了 `RunFsGatedRmsNormBwdAiv`（`kda_fs_outer_bwd.h`）中的两处缺陷（Commit `9a6ef77`）：

1. **数学公式缺陷**：RMSNorm 反向输入梯度为 $\frac{\partial L}{\partial o} = r \cdot u - \left(\frac{1}{D}\sum_d u_d o_d \cdot r^3\right) o$（其中 $r = \mathrm{rstd}$，$u = d_{\text{norm\_o}} \cdot w_{\text{norm}}$）。原实现仅执行了两次 `Mul(dotVec, dotVec, rstdVec, curR)`，导致投影项系数为 $r^2$ 而非 $r^3$。当 `mean(o^2) < rms_eps` 时投影项幅值极小，偏差被掩盖；当激活幅值处于常规训练区间（`mean(o^2) >> rms_eps`）时，投影项误差传导至上游，引发 `dq`/`dk` 相对 L2 误差达到 `4.5% ~ 29.8%`，`dbeta` 达到 `8.3% ~ 53.7%`。
2. **向量写后读同步缺陷**：`Mul(tmp1, tmp1, brcbBuf, ...)` 与紧随其后覆写 `brcbBuf` 的 `Brcb(brcbBuf, dotVec, ...)` 之间缺少 `PipeBarrier<PIPE_V>()`。

修复措施为补齐第三次 `Mul(dotVec, dotVec, rstdVec, curR)` 与对应的 `PipeBarrier<PIPE_V>()`，同步在 `tests/npu/test_mega_kda_fs_bwd.py` 中增加 `rel_l2 < 0.01` 硬性断言。修复后，同等压力用例 `dq`/`dk`/`dbeta` 相对 L2 误差收敛至 `0.52% ~ 0.74%`，且无性能回退。

## 5. 精度验证结果

以双精度计算相对 L2 误差 $\text{rel\_l2}(a, b) = \|a - b\|_2 / \|b\|_2$，在 Ascend 910C 平台上对比纯 CPU FP64/FP32 精确递推自动微分标杆及 `FLA (BF16)` 基线，全场景所有输出与梯度均满足 `< 1%`（最大 `0.828%`）：

| 验证场景（脱敏规格） | CPU 标杆精度 | `MegaKda` 最大 `rel_l2`（`save`/`recompute`） | `FLA (BF16)` 最大 `rel_l2` | 典型项（`fwd / dq / dk / dv / dbeta`） | 结论 |
| --- | --- | --- | --- | --- | --- |
| 核心算子定长（`S=256`，常规幅值） | FP64 | `0.774%` | `0.734%` | `0.68% / 0.54% / 0.54% / 0.60% / 0.60%` | 13/13 通过 |
| 核心算子定长（`S=256`，单位幅值） | FP64 | `0.774%` | `0.963%` | `0.67% / 0.60% / 0.61% / 0.60% / 0.74%` | 13/13 通过 |
| 核心算子定长（`S=1024`） | FP64 | `0.732%` | `0.830%` | `0.67% / 0.52% / 0.52% / 0.59% / 0.60%` | 13/13 通过 |
| 核心算子非对齐变长（`S=300`） | FP64 | `0.828%` | `0.821%` | `0.68% / 0.54% / 0.54% / 0.61% / 0.62%` | 13/13 通过 |
| 核心算子定长（`S=1024`，配置 A） | FP32 | `0.738%` | `0.761%` | `0.67% / 0.53% / 0.53% / 0.59% / 0.62%` | 13/13 通过 |
| 整层融合定长（`S=512`，配置 A，`fuse_g+dW_o`） | FP32 | `0.756%` | `0.772%` | `out 0.76% / dx 0.69% / dW_q 0.62% / dW_o 0.76%` | 17/17 通过 |
| 整层融合非对齐变长（`S=512`，配置 A，`fuse_g+dW_o`） | FP32 | `0.757%` | `0.772%` | `out 0.76% / dx 0.69% / dW_q 0.62% / dW_o 0.76%` | 17/17 通过 |
| `CP=16` 定长（`T_global=2048`） | FP32 | `0.667%` | — | `0.67% / 0.54% / 0.54% / 0.59% / 0.66%` | 13/13 通过 |
| `CP=16` 跨卡非对齐变长（`T_global=2048`） | FP32 | `0.666%` | — | `0.67% / 0.54% / 0.54% / 0.58% / 0.67%` | 13/13 通过 |

补充一致性验证：

- **确定性**：单卡与多卡重复运行、`save` 与 `recompute` 对比、以及 Stage R1 Chunk Replay 与全量前向对比均保持 0-ULP 或 `cos >= 0.999999`。
- **CP=16 vs CP=1 等价性**：单卡 `1K/2K/4K` 定长序列全项 `cos = 1.000000`（`rel_l2 <= 0.00006`），非对齐变长序列全项 `cos >= 0.999989`（`rel_l2 <= 0.0046`）。
- **融合等价性**：开启 `fuse_g + fuse_dwo` 与非融合路径在 CP=1 配置 A 下全部张量 0-ULP 一致，在 CP=1 与 CP=16 各配置下全部张量 `cos = 1.000000`。

## 6. 实测性能与理论边界分析

测试环境：16 卡 Ascend 910C 集群（`DAV_2201`），CANN `9.1.0`，PyTorch `2.9.0` + PTA `2.9.0.post6`，默认采用 `save_mode="save"`。下表已对具体头数与隐藏维度脱敏，以**配置 A**与**配置 B**区分两类典型头数规格。

### 6.1 定长场景（单卡 `S=4096`，CP=16 全局 `G=65536`）

| 规格与版本 | CP=1 整层（Fwd / Bwd） | CP=1 Core | CP=16 整层（Fwd / Bwd） | CP=16 Core | CP=16 峰值显存 |
| --- | --- | --- | --- | --- | --- |
| 配置 B / FLA 离散算子 + AllGather CP 基线 | `40.766 ms`（`13.04 / 27.73`） | `18.041 ms` | `53.475 ms` | `30.538 ms` | — |
| 配置 B / 原生 AscendC 版 MegaKDA（PrefixSum） | `42.655 ms`（`14.44 / 28.22`） | `20.121 ms` | `47.647 ms` | `24.909 ms` | `5513 MB` |
| 配置 B / 调度优化版（`709b3ff`） | `42.239 ms` | `19.642 ms` | `47.700 ms` | `25.081 ms` | `4813 MB` |
| 配置 B / 最终版（`9a6ef77`, `+fuse_g+dW_o`） | `35.669 ms`（`12.14 / 23.53`） | `17.839 ms` | `40.320 ms`（`14.88 / 25.44`） | `22.696 ms` | `5038 MB` |
| 配置 A / FLA 离散算子 + AllGather CP 基线 | `14.316 ms`（`4.69 / 9.63`） | `6.820 ms` | `19.830 ms` | `12.685 ms` | — |
| 配置 A / 原生 AscendC 版 MegaKDA（PrefixSum） | `15.402 ms`（`5.42 / 9.98`） | `7.923 ms` | `17.006 ms` | `9.439 ms` | — |
| 配置 A / 调度优化版（`709b3ff`） | `14.903 ms` | `7.460 ms` | `17.400 ms` | `9.992 ms` | — |
| 配置 A / 最终版（`9a6ef77`, `+fuse_g+dW_o`） | `12.708 ms`（`4.50 / 8.21`） | `6.810 ms` | `14.915 ms`（`5.73 / 9.19`） | `9.105 ms` | — |

在定长 `4K` 场景下，最终版本取得以下整层加速收益：

- **CP=1**：相对 FLA 离散算子基线加速 `1.143×`（配置 B）与 `1.127×`（配置 A）；相对原生 AscendC 版 MegaKDA 加速 `1.196×`（配置 B）与 `1.212×`（配置 A）。
- **CP=16（全局 `64K`）**：相对 FLA 离散算子 + AllGather CP 基线加速 `1.326×`（配置 B）与 `1.330×`（配置 A）；相对原生 AscendC 版 MegaKDA（PrefixSum）加速 `1.182×`（配置 B）与 `1.140×`（配置 A），同时单卡峰值显存降低 `475 MB`。

### 6.2 非 64 对齐变长场景（单卡 `2K` / `4K`，CP=16 全局 `32K` / `64K`）

| 规格与方案 | `varlen_2k` 整层 | `varlen_2k` Core | `varlen_4k` 整层 | `varlen_4k` Core |
| --- | --- | --- | --- | --- |
| CP=1 配置 B / FLA 离散算子基线 | `22.357 ms` | `9.580 ms` | `41.086 ms` | `18.374 ms` |
| CP=1 配置 B / 原生 AscendC 版 MegaKDA | `23.477 ms` | `10.958 ms` | `43.446 ms` | `21.011 ms` |
| CP=1 配置 B / 最终版（`+fuse_g+dW_o`） | `19.551 ms`（`1.144×` vs FLA） | `9.654 ms` | `36.442 ms`（`1.127×` vs FLA） | `18.718 ms` |
| CP=1 配置 A / FLA 离散算子基线 | `7.856 ms` | `3.999 ms` | `14.309 ms` | `6.712 ms` |
| CP=1 配置 A / 原生 AscendC 版 MegaKDA | `8.468 ms` | `4.533 ms` | `15.703 ms` | `8.298 ms` |
| CP=1 配置 A / 最终版（`+fuse_g+dW_o`） | `6.979 ms`（`1.126×` vs FLA） | `3.848 ms` | `12.789 ms`（`1.119×` vs FLA） | `6.949 ms` |
| CP=16 配置 B / 原生 AscendC 版 MegaKDA（PrefixSum） | `26.229 ms` | `13.703 ms` | `48.000 ms` | `25.584 ms` |
| CP=16 配置 B / 最终版（`+fuse_g+dW_o`） | `22.007 ms`（`1.192×`） | `12.183 ms` | `40.913 ms`（`1.173×`） | `23.026 ms` |
| CP=16 配置 A / 原生 AscendC 版 MegaKDA（PrefixSum） | `9.433 ms` | `5.628 ms` | `17.303 ms` | `10.054 ms` |
| CP=16 配置 A / 最终版（`+fuse_g+dW_o`） | `8.366 ms`（`1.128×`） | `5.274 ms` | `15.562 ms`（recompute） | `9.448 ms`（save） |

注：AllGather CP 参考路径在 `CP > 1` 下未支持变长切分，故 `CP=16` 变长对标以原生 AscendC 版 MegaKDA（PrefixSum）为基线。

### 6.3 910C 性能分解与极限评估

以配置 B、CP=16 单卡 `S=4096`（全局 `64K`）定长整层耗时 `40.32 ms` 为基准：

- 外部未融合线性层耗时 `15.09 ms`（占 `37.4%`），已达 BF16 Cube 算力峰值的 `75%–82%`。
- 核心 MIX 波次（P1–P6）耗时 `10.75 ms`（占 `26.7%`），处于 AIC/AIV 1:2 耦合满载状态。
- 外围 AIV 与融合 AIC 并发波次耗时 `9.83 ms`（占 `24.4%`）：其中 Bwd Wave 1（`NormGrad 1.02 ms || dW_o 1.36 ms`）已完全饱和并触及并发 HBM 带宽上限；Fwd Wave 1（`Conv 2.01 ms || g_proj 1.30 ms`）与 Bwd Wave 7（`ConvGrad 3.54 ms || g_bwd 2.67 ms`）剩余未掩盖窗口分别为 `0.71 ms` 与 `0.87 ms`。
- CP=16 增量开销为 `4.65 ms`（占 `11.5%`），接近算法必需的 Pass 2 重放、Summary 计算与 8 轮 HCCS 通信下限（约 `4.0 ms`）。

综上，单层 MegaKDA 在 Ascend 910C 架构下已达到工程理论上限的约 `90%`。

## 7. Ascend 950DT（`DAV_3510` / `arch35`）架构迁移规划

基于 `DAV_2201` 与 `DAV_3510` 的硬件规格差异（1:2 核心配比延续、核数动态化 `28/32/36 AIC`、HBM 带宽提升至 `4 TB/s`、L0C 扩容至 `256 KB`、单 AIV 独立 UB `248 KB`、SIMD-Regbase 双发向量架构与 `L0C -> UB -> L1` 片上直通），后续迁移至 Ascend 950DT 分三类策略推进：

1. **直接复用层**：AIMIX 1:2 任务图与波次依赖拓扑、Opt 1/2/3/5 调度优化、`g_proj + dW_o` 融合接口、变长切片与 SHMEM 扫描协议、以及全套 CPU 标杆精度与 CP=16 回归测试集。
2. **适配改造层**：所有核数与片上 Buffer 容量改由 `PlatformAscendC` 动态查询（消除 `24` 核与 `192 KB` 常量假设，单 AIV UB 严格按 `<= 248 KB` 预算）；底层替换 `arch35` 版 P1–P7 核心、Blaze/950 MatMul 适配器及 `arch35` SHMEM 接口。
3. **架构红利释放层**：利用 `L0C -> UB`（含随路 `FP32 -> BF16` 量化）与 `UB -> L1` 片上直通重写 `RunFsCpSummaryMix` 与 `RunFsCpScanFusedMix`，彻底消除 `myScratch` 的 GM 中转往返；采用 SIMD-Regbase 与 NDDMA 重构 `kda_fs_outer_fwd.h` / `kda_fs_outer_bwd.h`；鉴于 950DT 内存带宽与 Vector 算力增幅高于 BF16 Cube，须基于实测逐波耗时重新评估 AIC/AIV 配平，避免将额外线性投影盲目并入卷积波次导致 AIC 成为关键路径瓶颈。
