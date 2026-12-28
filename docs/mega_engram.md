# MegaEngram 投影与掩码门控

`hyper_multicore.torch.mega_engram.mega_engram` 接收已查表的向量和四路隐状态，分块执行 WKV 投影，并在另一条流上计算门控、残差和掩码。调用方负责哈希、分布式查表、预取和稀疏梯度回传。重算时可以传入首次查表的结果。

## 调用示例

按[构建与安装](build.md)准备包含 `NPU_ARCH=2201` 的 PyTorch 适配器和运行环境。在 Atlas A3系列产品上选择 `ascend910_93` 构建目标。

```python
import torch
import torch_npu
from hyper_multicore.torch.mega_engram import mega_engram

b, s, k, h = 1, 1024, 384, 512
embeddings = torch.randn(b, s, k, device="npu", requires_grad=True)
projection = torch.randn(5 * h, k, device="npu", requires_grad=True)
hidden = torch.randn(b, s, 4, h, device="npu", dtype=torch.bfloat16, requires_grad=True)
weight = torch.ones(4, h, device="npu", requires_grad=True)
mask = (torch.arange(s, device="npu") % 8 != 0).view(b, s)
output = mega_engram(embeddings, projection, hidden, weight, mask, chunk_tokens=288)
gradients = torch.autograd.grad(output.sum(), (embeddings, projection, hidden, weight))
```

## 输入与输出

| 参数 | 形状 | 类型与含义 |
| --- | --- | --- |
| `embeddings` | [B, S, K] | FP32，按本地 token 顺序重排后的向量 |
| `projection` | [5H, K] | FP32，无偏置投影权重，依次产生四路 Key 和一路共享 Value |
| `hidden` | [B, S, 4, H] | BF16，残差输入 |
| `weight` | [4, H] | FP32，通常由 `q_weight.float() * k_weight.float()` 得到 |
| `mask` | [B, S] | bool 或 int32，零表示禁用该 token |

所有输入位于同一张 NPU。B、S、K、H 均为正数，B × S、K 和 H 不超过 8192，H 是 32 的倍数。输出与 `hidden` 同形、同类型。禁用位置原样返回隐状态，上游梯度直通，其他输入不接收该位置的梯度。

浮点输入须为有限值。投影及投影权重梯度的矩阵乘包含所有 token，掩码不能隔离 NaN 或 Inf。对于无效的查表位置，请在调用前将对应的 `embeddings` 填零。

## 数值与执行顺序

每个通道先对隐状态和 Key 分别计算均方根倒数，平方均值加 `eps`（默认 1e-5）后再开根。逐元素乘积 `hidden * weight * key` 的和乘以这两个倒数，再除以 √H 得到点积 d。门控对 `sqrt(max(abs(d), clamp))` 施加 d 的符号后取 sigmoid，d 为零时取正号。`clamp` 默认为 1e-6。两项参数均须为有限正数。输出为隐状态加上门控值与共享 Value 的乘积。

- `chunk_tokens` 是每块的最大 token 数，默认 2304。8192 个 token 分成 2304、2304、2304 和 1280 四块。当前流执行 FP32 投影，辅助流等待对应块投影完成后执行门控。
- 内核和校正阶段均先计算 `hidden * weight`，再乘 Key，避免改变乘法顺序导致相消行漏检。两条流汇合后，对绝对点积小于 `max(0.002, 2 * clamp)` 的有效行按 PyTorch FP32 顺序重算并更新反向统计。分块归约仍可能引入舍入差异。筛选使用 `torch.nonzero`，可能触发主机同步。
- 支持一阶反向。每次调用独立保存投影结果和五组统计量，合计占用约 `4 * B * S * (5 * H + 20)` 字节。分块不会减少这部分显存。共享 Value 和通道权重梯度使用 FP32 原子累加，结果可能存在舍入差异。

## 精度与性能验证

[CPU 单测](../tests/ut/modules/test_mega_engram.py)覆盖接口约束、校正、尾块和多次前向的状态隔离。[单卡测试](../tests/torch/test_mega_engram.py)覆盖相消、正负点积、根号下限和校正阈值两侧。按[测试指南](../tests/README.md)准备单卡环境后，在仓库根目录执行以下命令。

```bash
python -m pytest tests/torch/test_mega_engram.py -v -s
python -m tests.torch.benchmark_mega_engram
```

[独立基准](../tests/torch/benchmark_mega_engram.py)使用 B = 1、S = H = 8192、K = 6144 的合成输入和 87.5% 有效 token。单块与四块分别和完整 PyTorch 参考比较输出及四项梯度。相对 L2 误差上限为 0.003，参考全零时要求结果全零。完整参考需要额外显存。

校验通过后，交替执行两种配置，预热 5 对并记录 20 对 NPU Event 时间。JSON 输出包含各项误差、原始样本及前向、反向、合计各自的中位数。比较范围仅含投影与门控的前反向，不包含查表、预取、通信或训练整步。
