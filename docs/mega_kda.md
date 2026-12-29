# MegaKda 训练与增量推理

在 Atlas A3 系列产品上使用 `ascend910_93` 构建。启动 Python 前加载匹配的 CANN 和安装包提供的 `hyper_multicore_set_env.bash`。调用方完成投影、设置当前 NPU 并初始化 HCCL 进程组。以下示例以整个进程组作为 CP 组。

```python
import torch
import torch.distributed as dist
from hyper_multicore import MegaKda

group = dist.group.WORLD
device = torch.device("npu", torch.npu.current_device())
core = MegaKda(
    num_heads=32, cp_size=dist.get_world_size(group), cp_rank=dist.get_rank(group),
    cp_group=group, cp_mode="prefix_sum", gate_lower_bound=-5.0, device=device,
)
try:
    y = core(q, k, v, gate, beta, output_gate)
    y.backward(dy)
finally:
    core.release_resources()
```

输入为 BF16，支持 `[S_local, H*128]` 和 `[B, S_local, H*128]`。beta 的最后一维是 H。H 必须为正偶数，chunk 长度 64，卷积宽度 4。B=2 的状态传递按样本发射，各自保留反向缓存。在单样本打包场景用 `cu_seqlens` 提供全局文档边界。各 rank 按相同顺序使用共享池并释放资源。共享池首次分配或淘汰时会核对各卡容量和可回收的条目。若原生分配结果在各卡间不一致，应重启整个训练进程组。

在所有层完成最后一次反向后调用 `release_resources()`。还有待反向的计算图时，释放会报错，其他模块共享同一池时也遵循这一约束。`retain_graph=True` 会保留引用，直到最后一次反向或丢弃该图。

## 参数精度与 FLA 对照

训练时保持 `A_log`、`dt_bias` 和 `o_norm_weight` 为 FP32。用 `torch.func.functional_call` 或外部模块绑定归一化权重时，直接传入 FP32 主参数。原生路径在算子入口将归一化权重转为 BF16，反向将 FP32 梯度交给主参数。若调用方提前将权重转为 BF16，各卡的局部梯度也会先舍入到 BF16，之后改用 FP32 归约无法恢复丢失的精度。

默认 `backend="native"` 使用融合内核。短卷积、SiLU 和 Q/K 归一化连续使用 FP32，写入 Q/K/V 缓存时转为 BF16。状态递推保留 FP32。输出端将 RMSNorm 和 sigmoid 两个分支的 FP32 结果相乘，再将结果写为 BF16。反向在 FP32 中重算卷积预激活，保留门控梯度和注意力输出梯度的 FP32 中间值。对照 FLA 时，中间量的舍入位置会影响最终输出，不能假定两条路径逐元素一致。

若需要复现 FLA 的计算顺序，可显式选择以下配置。各 rank 需安装提供 Triton 卷积和 `chunk_kda` 的 Ascend FLA。本次验证使用 0.6.0。

```python
core = MegaKda(
    num_heads=96, cp_size=dist.get_world_size(group), cp_rank=dist.get_rank(group),
    cp_group=group, cp_mode="ulysses", gate_lower_bound=None, rms_norm_eps=1e-5,
    device=device, backend="fla",
)
```

该路径打包交换 Q、K、V、衰减和写入率输入，调用 FLA 卷积与递推，反向复用前向中间量，额外占用显存。输出门留在本地序列分片上，以 FP32 计算 sigmoid 和乘法。仅支持 CP1 或 Ulysses、单样本、无状态的 softplus 路径。该配置直接使用文档边界，忽略原生的逐文档对齐开关，不支持增量推理。默认路径无需安装 FLA。

## 打包文档

单样本的文档边界从 0 开始，按非降序排列，末项等于全局 token 数。重复边界表示空文档，计算前会合并。传入整数序列或一维 int32、int64 张量。若同时传入 `cu_seqlens_cpu` 和 `cu_seqlens`，优先读取前者，可避免将设备张量同步到主机。所有 CP rank 需提供相同的全局边界。

默认不开启逐文档对齐（`HYPER_MEGA_KDA_ALIGN_VARLEN=0`）。设为 1 可启用按文档对齐到 64 个 token 的路径。单卡回归覆盖 softplus 门控、跨 chunk 的文档切分、重复边界、六个输入和六个参数的梯度。在仓库根目录执行以下命令。

```bash
python -m pytest -vs tests/torch/test_mega_kda.py
```

## 路径选择与一致性

- H=32、CP16 时，`auto` 允许走 Ulysses。测试跨卡前缀扫描时显式指定 `prefix_sum`。
- 在启动进程之前设置 `HYPER_MEGA_KDA_PREFIX_REPLAY=1`。所有 rank 取值须一致，第一次解析后在进程内缓存。每个模块首次进入 CP 大于 2 的 PrefixSum 时做一次集体核对，非法或混用的取值会在启动设备确认任务前报错。未设置、空字符串和 0 关闭修正。普通前缀扫描在慢衰减输入上可能与 CP1 存在浮点舍入差异。
- 开启时，rank 0 直接发送准确末状态，rank 1 转发确认，后续 rank 对存在 FP32 差异的头重算。定长 CP16、H=32 且保存反向缓存时延后计算输出，偶数 Cube 还会沿 Value 维拆为两个 64 列分片。CP1、CP2、AllGather 跳过这组确认任务。
- 增量推理使用 CP1 的 `KdaChunkReplayEngine`，从 `hyper_multicore.modules.mega_kda` 导入。完整块与尾块采用相同的精度路径。卷积结果通过 SiLU 和 Q/K 归一化后写入 BF16 缓存，RMSNorm 与 sigmoid 在 FP32 中相乘后写出 BF16。跨设备交接时同步拷贝 h_pool、tail_qkv、chunk_cache 和 chunk_pos。复用 slot 前调用 `pool.reset_slot(slot)`。

## 运行时约束

- `gate_lower_bound` 接受有限非正数或 `None`。取 0 时指数衰减系数为 1，取 `None` 时使用 softplus 路径。
- 底层反向接口的六个激活梯度均为二维 token 矩阵，输入为 `[1, S, D]` 时返回 `[S, D]`。模块负责恢复批量维。
- MegaKDA 的 PHASE_ONLY 调度要求关闭诊断。底层接口的诊断占位张量至少包含 16 个 int32 元素。

前向、反向和 Decode 使用[静态 AIMIX 阶段](architecture.md#静态-aimix-阶段)生成共享 TaskDesc。任务通过启动参数访问张量，阶段内以原有片上标志和屏障同步。仅这些无端口、无 runtime 事件依赖的任务使用 PHASE_ONLY 读取，原有算子保留完整描述符读取。跨卡信号与 worker 本地事件各自分配。通信依赖内部 SHMEM 的对称地址及 rank 顺序，不能直接将任意子组 rank 当作已有 Root 中的 PE。

## 复测

从源码树外的工作目录执行，TEST 指向仓库的 `tests/torch/mega_kda`。测试时保持输入、驱动、CANN、Torch 和 torch_npu 一致。每次切换开关均启动新进程。

```bash
export HCCL_DETERMINISTIC=True CLOSE_MATMUL_K_SHIFT=1 HYPER_MEGA_KDA_ALIGN_VARLEN=1
export HYPER_MEGA_KDA_PREFIX_REPLAY=1
python "$TEST/cases.py"
for n in 1 2 4; do
  python -m torch.distributed.run --standalone --nproc-per-node="$n" "$TEST/extended.py"
done
for mode in on off; do
  if [ "$mode" = on ]; then export HYPER_MEGA_KDA_PREFIX_REPLAY=1; else export HYPER_MEGA_KDA_PREFIX_REPLAY=0; fi
  python -m torch.distributed.run --standalone --nproc-per-node=16 "$TEST/verify.py" "$mode"
  python -m torch.distributed.run --standalone --nproc-per-node=16 "$TEST/latency.py" \
    --label "$mode" --warmup 25 --iters 120 --output "latency-$mode.json"
done
```

`verify.py` 对所有 rank 分别记录输出、四段有效缓存和 12 个梯度的 SHA-256。单头慢衰减用 CP1 每次 64 token 的 Decode 作为对照，其他用例用 CP1 整段作为对照。开启 Prefix Replay 时要求逐位相等。整层计时含投影和反向，逐次取 16 个 rank 中的最大值。整层中位数不能用分段中位数相加来替代。

要单独测量 MegaKDA 前反向，在上面的 `latency.py` 命令中追加 `--core-only --rank-timings --fingerprints`。输入投影在计时前完成，输出投影不参与测试。脚本记录各卡耗时，并在计时结束后单独计算六个输入、输出和 12 项梯度的摘要，供版本间逐卡比对。

## 调度缓存和跨流复用

固定队列按设备编号、核数和阶段顺序缓存。序列长度、文档边界和真实 CP 拓扑仍由各次启动的 tiling 提供。只对不读写本地事件和诊断区的 KDA 阶段复用这两个预留张量。若后续启用本地事件或诊断写入，应按流隔离这些张量。SHMEM 通信计数器和反向激活缓存保持原生命周期。

同一个池依次在多个流上使用时，每次提交都记录完成事件。切换流时等待上一次完成，并在新流登记缓冲区。并发使用不同层时请设置 `share_pool=False`。下列回归逐位比较单流与双流交替执行的输出和 12 项梯度。

```bash
export HYPER_MEGA_KDA_PREFIX_REPLAY=1
for n in 1 4; do
  python -m torch.distributed.run --standalone --nproc-per-node="$n" "$TEST/streams.py"
done
```

## B=1 定长训练

状态传递模式下，CP 大于 1、本地长度为 64 的整数倍且无文档边界参数时，三维单样本输入直接交给 ACLNN。反向恢复每个输入的单样本维。二维张量与三维张量的对照用例覆盖连续切片、非零存储偏移和间隔切片。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 "$TEST/batch_axis.py"
```

## 定位 CP16 慢步

在上面的计时命令中附加 `--rank-timings --fingerprints`。前者把已收集的前向、反向和整层墙钟时间按 `[rank][step]` 写入 JSON，并记录每一步整层用时最长的 rank。后者在每组计时和显存统计结束后单独跑一步，检查输出和输入梯度为有限且非全零，再保存逐卡 SHA-256。此校验用于排除无效计时，逐项精度回归仍使用 `verify.py`。默认不启用这两项采集。

```bash
python "$TEST/analyze_latency.py" latency-on.json latency-off.json
```

分析脚本按实验标签、配置和衰减类型分组。每步使用整层最慢卡自己的前向与反向耗时，分别列出全部步骤和最慢 5% 步骤的分项中位数及慢步的 rank 分布。两个分项中位数不能相加推导整层中位数。墙钟时间含主机提交、同步和跨卡等待，定位算子执行时间需另行采集设备数据。

## 单样本训练中的流对象复用

单样本自动求导入口每次前反向都查询当前设备和流。只有设备与流标识均匹配上一次完成的提交时，才复用同一池保存的 NPU 流对象。首次提交、切换流和缺少通用流查询接口时使用原生 NPU 查询。每次算子提交后均记录完成事件，切流时仍等待上一事件并登记底层存储。CP16 的多样本状态传递仍逐样本计算。

## 单卡边界与缓存回归

以下独立回放检查未对齐文档之间的隔离、Decode 尾块的无效行、原生输入检查，以及推理后跨流复用缓存时的输出和梯度。先按上文设置 TEST 并激活已构建的算子包。

```bash
export HYPER_MEGA_KDA_ALIGN_VARLEN=0
python "$TEST/boundaries.py"
python "$TEST/input_checks.py"
python -m torch.distributed.run --standalone --nproc-per-node=1 "$TEST/packing_streams.py"
```

单卡用例 `test_mega_kda_precision` 使用相同的输入、参数和上游梯度，在 CPU 上按 Token 以 FP64 递推，检查输出与全部 12 项梯度的有限性、相对 L2 和余弦相似度。
样例使用 4 个头、192 个 Token 和 softplus 遗忘门。短序列的 1% 相对 L2 和 0.9999 余弦界限只用于发现回归，整网替换仍需结合原生基线与收敛曲线评估。
同一组输入在第 63、64、65、127、128、131 个 Token 后切换到增量解码，将拼接结果与训练前向的 BF16 位模式逐一比较。
