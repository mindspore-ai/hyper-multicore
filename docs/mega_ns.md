# 对称 GEMM 与单轮 Newton–Schulz

HyperMulticore 在 `ascend910b`、`ascend910_93` 和 `ascend950` 上提供两个前向算子，均在当前 NPU
流上执行。使用前请按[构建与安装](build.md)准备匹配的 native payload。

## `symm_gemm`

当乘积已知为对称矩阵时使用，例如计算 Gram 矩阵 `x @ x.mT` 或对称矩阵的平方。
支持同一 NPU 上、同为 FP16 或 BF16 的二维矩阵和三维批量矩阵。输入形状为
`(N, K)` 和 `(K, N)`，批量输入的批次大小须相同。预分配同设备、同 dtype 的连续
`(..., N, N)` 输出。输入和输出都使用普通 NPU 存储，输出使用独立存储。算子写入并返回 `out`。

```python
import torch
import torch_npu

from hyper_multicore.torch.ops import newton_schulz_step, symm_gemm

x = torch.randn((64, 128), device="npu", dtype=torch.bfloat16)
gram = x.new_empty((64, 64))
symm_gemm(x, x.mT, out=gram)
```

## `newton_schulz_step`

在 Muon 等调用方已管理输入归一化、迭代次数和每轮系数时，用它执行一轮更新。
`x` 须为非空 BF16 矩阵 `(N, K)` 或批量矩阵 `(B, N, K)`，满足 `N <= K`，
且 `N`、`K` 均为 64 的倍数。输入元素数须在有符号 32 位索引范围内，`K` 最大为 `1_048_576`。

在同一个当前 NPU 流中通过 TorchNPU 分配并使用 `x`、`gram`、`poly` 和 `out`。
四者须位于同一设备，使用连续、32 字节对齐且各自独立的普通 BF16 存储。
`gram` 和 `poly` 是形状为 `(..., N, N)` 的工作区。`out` 与 `x` 同形，算子写入并返回 `out`。
多轮调用可复用两个工作区，并在每轮后交换输入和输出缓冲区。

```python
x = (x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-10)).contiguous()
poly = torch.empty_like(gram)
out = torch.empty_like(x)
updated = newton_schulz_step(x, 3.4445, -4.7750, 2.0315, gram=gram, poly=poly, out=out)
```
