# B77 的 BF16 MegaMoE 路由与重算

本文对应 Atlas A3 系列产品上的 BF16 Push 训练。实验中的每个 EP rank 持有一个原属专家，最多接受一个临时专家副本。这里沿用 [HotReplica](hot_replica.md) 的权重传输和梯度回收机制。模型仍传入逻辑专家 ID、概率和原属权重。

## 接入方式

以下示例假设 EP128 进程组、设备、SHMEM 和权重均已初始化，所有 rank 使用同一配置。先单独验证规划器，再引入重算。示例中的分块大小来自 B77 的本地 8192 token 场景。

```python
from torch.utils.checkpoint import checkpoint
from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
from hyper_multicore.experimental import (
    BF16MoonEPPlanner, MegaMoeSchedulerOptions, MegaMoeTuningOptions, MergedOutput,
)

experts = MegaMoeExperts(
    hidden_size=8192, intermediate_size=3072, num_experts=128, top_k=13,
    ep_group=ep_group, precision="bf16",
    numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
    tuning_options=MegaMoeTuningOptions(
        dispatch_mode="push", dispatch_split=8192, combine_split=8192,
        scheduler=MegaMoeSchedulerOptions(batch_experts=False),
        expert_placement=BF16MoonEPPlanner(align_to_64=False),
    ),
)


def checkpoint_experts(x, ids, probs, w13, w2, shared_expert):
    saved = []

    def block(h, topk_ids, p, up, down):
        def routed():
            return experts(h, topk_ids, p, expert_weights=(up, down))

        def shared():
            return shared_expert(h)

        if saved:
            return saved[0].replay(routed, shared)
        output, record = MergedOutput.capture(routed, shared)
        saved.append(record)
        return output

    return checkpoint(block, x, ids, probs, w13, w2, use_reentrant=False)
```

每次调用都创建新的 `saved`。训练结束并完成全部反向后再关闭 `experts`。常规调用可省略 `checkpoint_experts`，直接调用 `experts`。省略 `expert_placement` 可关闭专家放置。两个新接口均在 `hyper_multicore.experimental` 下。

## 优化与适用条件

### 1. 只回放到加权激活

实验 1436 的完整前向会保留路由专家与共享专家相加后的真实输出。重算时 [BF16 执行图](../hyper_multicore/modules/mega_moe/backends/bf16/forward/graph.py) 只执行 Dispatch、第一组投影和加权激活，恢复反向所需的中间张量。第二组投影、Combine 和恢复 token 顺序的工作可以省去。所有激活任务，包括空分块，都触发同一结束事件。完整前向和回放使用独立的计划缓存，反向仍计算两组投影梯度。

- 要求架构码 2201、BF16 Push、`apply_probs_before_fc2=True`、逐专家调度和至少 2048 的中间维度。只支持开启梯度的非重入 checkpoint。不要与另一套 HotReplica 重算记录叠加。
- [MergedOutput](../hyper_multicore/modules/mega_moe/backends/bf16/selective.py) 保留连续 BF16 输出的分离视图。它延长该存储的生命周期。启用换出时，调用方负责在重算前恢复原存储及内容。版本和容量检查无法验证外部写入的字节是否正确。
- `routed` 只包含一次同一模块的调用。回放时其返回值仅供内部维持形状，不能在回调中取值或供其他算子消费。`shared` 按原顺序重算，最终返回保留的和。若自行保存合并输出，可使用 `MergedOutput.record(output)`，此时不会记录规划。
- 所有 EP 成员必须以相同顺序执行同一种回放。调用方必须保持输入、有序 Top-K、概率、参数和随机状态一致。每份记录只能回放一次。重复反向、跨步复用及重入式 checkpoint 不在支持范围内。

### 2. EP 规划一致性校验

实验 1437 将正常路径的对象收集改为一次定长张量 AllGather。[校验报文](../hyper_multicore/modules/mega_moe/hot_replica/bf16/agreement.py) 由状态、每个 rank 的一个副本 ID 和完整配额摘要组成，共 `EP + 9` 个 INT32，EP128 时每个 rank 发送 548 字节。报文长度只由通信组大小决定。所有 rank 都选择原属路由，或都得到相同的单副本规划时可以直接返回。

出现本地错误、不一致或其他副本宽度时，全组进入原有对象交换路径以报告具体原因。这些场景会多一次定长通信。传输本身失败时直接抛错。此改动仅作用于 BF16 自定义规划路径，原有 token 计数交换照常执行。

### 3. 精确均衡与 64 行边界

[BF16MoonEPPlanner](../hyper_multicore/modules/mega_moe/hot_replica/planner/bf16_moonep.py) 使用主机端来源计数，要求 `num_experts == EP` 且组内可互达。它不依赖设备端 MXFP8 Top8 内核。以下策略均按目的 rank 排列区间，再与各来源的连续区间求交。相同负载优先选择编号较小的 rank。

- `align_to_64=False` 对应实验 1431、1520 的精确均衡。优先搬运超额与缺口的较小值。若某个目的 rank 需要第二个副本，重新规划并一次填满每个缺口。
- `align_to_64=True` 为该实验类的默认值，对应实验 1523、1535 的策略。当平均负载至少为 192 行时，允许 64 行偏差，仅向下对齐内部区间边界，最后一个区间保留尾行。若没有活跃副本，重试精确均衡。该策略不保证每个 rank 严格等量。
- 实验 1523 同时设置了 `initial_capacity_factor=1.003`。这是预分配策略，实际所需容量还取决于路由变化。请结合接收峰值和重试次数评估，库的默认值保持不变。

### 4. 批量校验物理配额

沿用实验 1457 的数组校验思路，在构造只读计划前检查副本归属、空槽、INT32 上限及接收负载。把多个副本的配额加回各自的逻辑专家，逐来源逐专家与原始计数核对。总量相等仍可能掩盖来源错配。只有内置 BF16 规划器使用该路径，子类和外部规划器继续走通用校验。

### 5. 在单次 checkpoint 内复用主机规划

实验 1438 在同一次调用中复用已验证的配额。仅当内置规划器设置、槽位数、rank 和完整来源计数矩阵一致时才命中。任一条件变化都会重新规划。相同直方图允许不同的 token 排列，因此 [执行入口](../hyper_multicore/modules/mega_moe/hot_replica/bf16/resources.py) 每次仍会执行 ID 映射、映射校验、容量检查、组内一致性校验和副本绑定。缓存不持有设备张量，重算正常结束、提前停止或抛错都会清空规划记录。

## 实验数据与验证边界

下表来自历史 256 die、EP128、64K 序列的动态路由实验。步时取 Step 4–7 均值，MFU 采用同一组实验的 PaLM 口径。各行相对上一行累计优化。当前实现将实验脚本中的规划和校验逻辑移入库内，未在本分支复跑整网。

| 实验 | 变化 | 秒/步 | 相对上行节省 | MFU |
| --- | --- | ---: | ---: | ---: |
| 1431 | BF16 Push，精确均衡，完整回放 | 73.6159 | — | 19.421% |
| 1436 | 回放到激活 | 70.5387 | 3.0772 s | 20.268% |
| 1437 | 定长校验 | 64.6362 | 5.9025 s | 22.119% |
| 1438 | 复用规划及配额校验 | 62.9146 | 1.7216 s | 22.724% |

1436 相比 1431，rank 0 的 Step 8 反向窗口内 MegaMoE 累计耗时由 8.087 s 降至 4.909 s。1436、1437、1438 的路由准备窗口空闲时间依次为 9.992、2.786、1.841 s。窗口存在重叠，不能把这些时间再加到整步节省上。

**精度仍待验证。** 1438 相对 1436 的十步最大 loss 绝对差为 0.001259，抽样梯度累计相对 L2 约 29.82%，第十步约 99.21%。原因尚未定位。建议先锁定输入、权重和有序路由，逐项对照输出及各梯度，再评估动态路由重复试验和长程收敛。

另一组实验中，1520 精确均衡基线为 60.4072 s，1523 使用 64 行边界后为 60.5345 s，单次整步未加速。1535 叠加容量调整、MegaMuon 和训练框架优化后为 60.1715 s，MFU 23.760%。该组合结果无法单独归因到规划器。实验使用的外部 C++ 规划库和优化器二进制均未引入本仓。

## 验证命令

在仓库根目录运行主机测试，检查终止事件、checkpoint 生命周期、通信回退、规划守恒与缓存边界。

```bash
python -m pytest -q tests/ut/modules/mega_moe/test_bf16_activation_replay.py tests/ut/hot_replica/test_bf16_agreement.py tests/ut/hot_replica/test_bf16_moonep.py
```

双卡验证需先按 [环境准备](build.md) 配置设备和通信环境。用例比较完整执行与选择性回放的输出、输入梯度、路由概率梯度和两组投影梯度。

```bash
python -m pytest -q tests/torch/test_hot_replica.py -k bf16_moon_activation_replay
```
