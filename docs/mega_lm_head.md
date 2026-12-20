# MegaLMHead

`MegaLMHead` 将无偏置输出投影与交叉熵封装为一个训练用 autograd 操作。
它直接使用调用方传入的权重，参数、FSDP 分片、梯度归约和优化器状态均归调用方管理。

## 数学约定

输入为形状 `[..., H]` 的隐藏状态、`[V, H]` 的完整权重及形状 `[...]` 的 int64 标签。
标签须已按训练目标对齐，取值在 `[0, V)` 内或等于 `ignore_index`。三个 Tensor 必须在同一设备。
隐藏状态与权重同为 BF16 或 FP32。返回 FP32 标量，表示有效 token 的交叉熵之和。全部忽略时损失及梯度为零。

```python
from hyper_multicore import MegaLMHead

head = MegaLMHead()
loss_sum = head(hidden, lm_head.weight, targets, ignore_index=-100)
count = targets.ne(-100).sum()
loss = loss_sum * count.clamp_min(1).float().reciprocal()
loss.backward()
```

在 Ascend NPU 上，投影后以 FP32 计算 LogSoftmax 和 NLLLoss，沿用参考路径的归约顺序。
反向使用 TorchNPU 的 `npu_cross_entropy_loss_backward` 将 NLL 与 LogSoftmax 反向融合。
输入梯度为 `dZ @ W`，权重梯度为 `dZ.T @ X`，直接写成权重布局。仅支持一阶梯度。
前向仍产生本地完整投影，每次调用独立保留 FP32 对数概率至反向。其他设备使用 PyTorch 参考实现。
该实现由多个设备 kernel 协作，未将三个矩阵乘和损失编译成单个 MegaKernel。

## 对称内存与统计

先按[构建与安装](build.md)准备含 SHMEM 的 native 资源并初始化 HCCL。
每个 rank 设置当前设备后，在同一 stream 上按同一顺序进入和退出工作区。默认使用 WORLD。
所有成员的 `max_tokens`、`vocab_size`、进程组顺序和堆设置须一致。仅让具有相同训练步数的 DP 成员参与。

```python
import torch.distributed as dist

head = MegaLMHead(use_shmem=True)
with MegaLMHead.shared_workspace(4096, 129280, heap_size_bytes=2**31) as workspace:
    for hidden, targets in batches:
        total = head(hidden, lm_head.weight, targets)
        count = targets.ne(-100).sum()
        metric = workspace.global_mean(total, count)
        # 此例假定 WORLD 内梯度按 rank 取平均，且每步只有一个微批。
        dist.all_reduce(count)
        scale = dist.get_world_size() * count.clamp_min(1).float().reciprocal()
        (total * scale).backward()
```

每卡投影区需要 `2 * max_tokens * vocab_size` 字节，另需统计区、对齐及运行时开销。
BF16 投影覆写本 rank 的对称缓冲，下一次调用可以复用它。反向不读取此缓冲。
可选的 `global_mean` 用 SHMEM AllGather 汇总损失和有效 token 数，供监控使用，结果不参与求导。
若训练器已做全局汇总，跳过此调用。只在所有成员都需要统计时按相同顺序调用它。
如梯度归约为求和，去掉上例中的 world size 因子。已做 token 加权的训练器沿用自身的缩放逻辑。

工作区必须在销毁进程组前关闭。嵌套工作区、跨 stream 复用或容量不匹配会报错。
与 MegaMoE 共用活动运行时时，保证同一 Root 及足够的堆容量，避免在工作区存活期间重建运行时。
任一 rank 遇到未协调的训练异常时，直接传播错误，不发起可能与其他训练通信错配的集体释放。
异常、设备同步失败或通信失败后，须由启动器结束该组进程，不可继续复用未确认完成的内存。
资源协议见 [SHMEM](shmem.md)。当前验证范围为单机 Ascend 910B、BF16、动态图训练。
