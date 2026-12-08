# MegaMuon

MegaMuon 给分片 Muon 优化器提供处理完整矩阵的 owner 流水线。每张矩阵只在指定的组内 rank
计算 Newton–Schulz。通信收回当前 rank 需要的更新分片后，调用方将更新应用到本地参数。
调用方负责参数分组、分片、owner 映射、动量状态及优化器步。以下接口为实验 API。
可先运行[独立的双 rank 示例](../examples/README.md#运行-megamuon-示例)。

## 分片执行

每个组员在同一执行顺序提交匹配的 `MuonShardPlan`。每个条目给出完整张量的形状、owner
组内 rank 及切分维度。在该维度上使用按组内 rank 顺序排列的均匀、非空分片。
每个本地输入是 BF16 tensor。普通交换使用当前进程组的异步 `all_to_all_single`。
设定 `paired_exchange=True` 后，双 rank 的连续分片计划可以用一次交换携带下一批输入及上一批回包。

```python
from hyper_multicore import newton_schulz
from hyper_multicore.experimental import DistributedMegaMuon, MuonShardPlan, apply_muon_update_

plan = MuonShardPlan(group, [full_shape], owners=[0], shard_dims=[0], contiguous_shards=True)
pipeline = DistributedMegaMuon(group, paired_exchange=True)


def compute(matrices):
    return [newton_schulz(x, coefficients=coefficients, epsilon=epsilon) for x in matrices]


def apply(updates):
    apply_muon_update_(local_param, updates[0], scale, decay, alpha)


pipeline.submit(plan, [local_bf16_update], compute=compute, apply=apply)
pipeline.finish()
```

其中 `group` 是已初始化的进程组，`local_param` 是 FP32 本地参数分片。
`compute` 按 `plan.owned` 顺序接收和返回完整矩阵，只在有 owner 工作的 rank 上调用。
`apply` 按计划中的原始顺序接收本地结果。提交、回调和 `finish()` 使用同一计算流。
回调须在该流上消费借用的缓冲区。需要在之后保留回包时，先在该流上复制。

`submit_prepacked` 为连续分片计划提供可写 dispatch views。调用方可在 `prepare` 回调里把
`muon_nesterov_step(grad, state, first, second, out=destination)` 的 BF16 结果直接写入 view，
并在回调返回后释放它。动量状态和梯度使用独立的 FP32 存储。
`grad_scale` 在 FP32 中先缩放梯度，再更新动量和计算 Nesterov 输入，原梯度保留。

下一批输入还在预取时，可在同一计算流调用 `precompute_ready()`。配对流水会推进已经收齐的
owner 计算，并返回是否推进了一批。后续 `submit()` 或 `finish()` 按原顺序回传和写回。

在支持 [SHMEM](shmem.md) 的组上，还可以用 `DistributedMegaMuon.one_sided(plans)` 上下文限域创建
对称 inbox。所有组员使用同样的 inbox 容量，并通过 SHMEM 的 MTE 路径交换。

## Newton–Schulz 与写回

`newton_schulz` 对每张二维矩阵按 Frobenius norm 加 epsilon 归一化，再逐轮应用调用方
传入的系数。输入也可以是一批同形状的矩阵。满足
[MegaNS](mega_ns.md#newton_schulz_step) 条件的 BF16 NPU 输入走融合单轮算子，其他浮点输入走
Torch matmul。在 `ascend910b` 和 `ascend910_93` 上，长边达到 65536 的输入走 Torch matmul，
以避开 Cube 输入拷贝的步长表示限制。

`ascend910_9382` 的部分专家矩阵按子批复用两个方形工作区和一个临时矩形缓冲。
`reuse_input=True` 允许在支持的连续形状和迭代次数下用输入存储承载最终结果。
此选项要求输入的存储独占，在当前流分配和消费。调用方在提交后不再使用原始输入值。

`apply_muon_update_` 保留先在 BF16 中缩放更新、再累加给 FP32 参数的数值语义。
`ascend910_9382` 上符合对齐条件的张量可走融合 Vector epilogue。
`allow_strided_update=True` 允许外层专家轴有间隔、专家内行连续的 BF16 更新使用这一融合路径。
跨流交接由调用方在消费前建立流依赖。对于仅在当前流分配使用的临时更新，可以用
`update_on_current_stream=True` 减少提交队列持有的张量。
