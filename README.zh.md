<!-- markdownlint-configure-file {"MD033":{"allowed_elements":["h1","picture","source","img","p","strong","a"]}} -->
<h1 id="hypermulticore" align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/hypermulticore-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/hypermulticore-light.svg">
    <img src="docs/images/hypermulticore-light.svg" alt="HyperMultiCore" width="477">
  </picture>
</h1>

<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>
<p align="center">
  <a href="#performance">性能亮点</a> &emsp;·&emsp;
  <a href="#安装">安装</a> &emsp;·&emsp;
  <a href="#快速开始">快速开始</a> &emsp;·&emsp;
  <a href="#文档">文档</a> &emsp;·&emsp;
  <a href="#技术报告">论文</a> &emsp;·&emsp;
  <a href="#引用">引用</a>
</p>

## 简介

HyperMultiCore 是面向昇腾 NPU 的 MegaKernel 编程框架。它将计算和通信融合到同一个内核中，让不同的核可以同时处理不同的数据块。

以混合专家（MoE）层为例，一批 token 到达后，专家即可开始计算，无需等待其余 token 传输完毕。

---

## 🧩 支持的 MegaKernel

下表对比 Atlas A3系列产品与 Ascend 950PR&950DT系列产品。完整的平台与精度要求见各组件指南。

| MegaKernel | PyTorch 接口 | 功能 | 支持的产品系列 |
| --- | --- | --- | --- |
| [MegaGate](docs/mega_gate.md) | `MegaGate` | 为每个 token 选择 Top-K 专家并计算路由权重。 | Atlas A3系列产品 |
| [MegaMoE](docs/mega_moe.md) | `MegaMoeExperts` | 分发 token，执行选中专家的计算并合并输出。 | Atlas A3系列产品、Ascend 950PR 和 950DT 系列产品 |
| [MegaMHC](docs/mega_mhc.md) | `MegaMhc` | 混合四路残差流，并对混合结果执行 RMSNorm。 | Atlas A3系列产品 |

---

## ⚙️ 核心设计

HyperMultiCore 将算子的计算逻辑与跨核调度分开。

- ⚡ **快速开发 MegaKernel**。开发者可以按数据依赖组合计算和通信任务，构建新的 MegaKernel，也可以复用已有任务图进行二次开发，只调整受影响的任务和依赖关系。框架负责跨核调度与同步。[开发指南](AGENTS.md)帮助开发者和 AI 编程助手查找可复用的实现、核对接口约束并选择测试用例。

- 🎯 **融合后仍可与基线逐位对齐**。不同数据块的矩阵乘法和激活计算可以交错执行，每个数据块内部仍可沿用基线的运算和舍入顺序。[8 卡 BF16 对照用例](tests/torch/_test_mega_moe_native_bitwise.py)逐位比较 MegaMoE 与 `NativeExperts` 的路由专家输出、反向梯度和 AdamW 更新结果。

- 🧩 **核内组件可插拔**。以 [BF16 MegaMoE](docs/mega_moe.md#模型数学与数值语义) 为例，构造 `MegaMoeExperts` 时设置 `activation=SiTUGLUParameters(beta=4.0)`，即可将前向和反向的激活计算从 SwiGLU 切换为 SiTUGLU，无需改动 token 分发、矩阵乘法和结果合并逻辑。

---

<a id="performance"></a>

## 📊 性能亮点

![DeepSeek-V4.1-Flash 启用 MegaMoE 后吞吐量提升 18.34%，启用三个组件后提升 26.91%。单独测试中，MegaMoE、MegaGate、MegaMHC 的前反向合计加速比分别为 1.501×、1.215×、1.365×。PanGu 16K 在 256 卡上启用 MegaMoE 后吞吐量提升 12.95%，再启用 HotReplica 后总提升为 19.13%。64 卡对照中，HotReplica 在全部 8 个负载不均衡区间均领先于 Native 和 MoonEP。](docs/images/performance.zh.png)

---

## 📣 最新消息

- **2026 年 12 月 19 日** · [HotReplica](docs/hot_replica.md) 根据路由负载，在空闲 NPU 上动态复制热点专家，分担 token 计算。
- **2026 年 11 月 24 日** · openPangu 在低精度训练中启用 MegaMoE 后，在昇腾 950 超节点上的[模型 FLOPs 利用率（MFU）达到 51%](https://mp.weixin.qq.com/s/5i5cyaUayNmtfPwQL4skQw)。
- **2026 年 10 月 30 日** · 发布 [MegaGate](docs/mega_gate.md) 和 [MegaMHC](docs/mega_mhc.md)，支持 [DeepSeek-V4.1 多模态 1M 长序列训练](https://mp.weixin.qq.com/s/2BrZTKjLDkIWmnC3cDLTiQ)。在 64 卡上同时启用 MegaMoE、MegaGate 和 MegaMHC，[训练吞吐量提升 26.9%](https://www.mindspore.cn/version-updates/zh/2_11)。

---

<a id="安装"></a>

## 🛠️ 安装

在配备昇腾 NPU 的 Linux 环境中，准备 Python 3.10 及以上版本，以及相互兼容的 PyTorch、`torch-npu`、CANN 和驱动。
在 [PyPI](https://pypi.org/project/hyper-multicore/#files) 确认有匹配 Python 版本和平台的 wheel。
激活 Python 环境后，在 Bash 中执行以下命令安装 HyperMultiCore。请将 CANN 路径替换为实际路径。

```bash
source /path/to/cann/set_env.sh
pip install hyper-multicore
source "$(command -v hyper_multicore_set_env.bash)"
hyper_multicore_build_info
```

最后一条命令检查安装包的完整性，并显示构建和运行环境信息。
每次打开新终端，请在导入 PyTorch 或 `torch_npu` 前执行上述两条 `source` 命令。

源码构建请参考[构建指南](docs/build.md#默认构建)。

---

<a id="快速开始"></a>

## 🚀 快速开始

### 单卡运行 MegaGate

为 128 个 token 各选出 4 个专家。输出依次是全部 33 个专家的 logits、路由权重和选中的专家编号。

```python
import torch
import torch_npu

from hyper_multicore import MegaGate

device = torch.device("npu:0")
gate = MegaGate(
    hidden_size=128,
    num_experts=33,
    top_k=4,
    scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.0,
).to(device=device, dtype=torch.bfloat16)
hidden_states = torch.randn(2, 64, 128, device=device, dtype=torch.bfloat16, requires_grad=True)

logits, routing_weights, expert_indices = gate(hidden_states)
print(logits.shape, routing_weights.shape, expert_indices.shape)
# torch.Size([128, 33]) torch.Size([128, 4]) torch.Size([128, 4])
```

### 双卡运行 MegaMoE

需要两张可用的 NPU 和正常工作的 HCCL 环境。wheel 不包含[示例脚本](examples/mega_moe_minimal.py)。
如果从 PyPI 安装，以下命令会在临时目录中下载并运行同版本的脚本，确保 Python 导入已安装的包。请按需调整设备编号。

```bash
(
    set -e
    cd "$(mktemp -d)"
    version=$(python -c 'from importlib.metadata import version; print(version("hyper-multicore").split("+")[0])')
    repo=mindspore-ai/hyper-multicore
    curl -fLO "https://raw.githubusercontent.com/$repo/v$version/examples/mega_moe_minimal.py"
    ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 mega_moe_minimal.py
)
```

脚本检查输出是否有限、梯度是否存在。成功时，rank 0 打印的 JSON 除以下字段外，还包含 `rank_max_fwd_bwd_ms`、`median_ms` 和 `build_info`。计时仅用于诊断。

```json
{
  "world_size": 2,
  "shape": {"tokens": 128, "hidden_size": 512, "intermediate_size": 128, "experts": 8, "top_k": 2, "warmup": 0, "iterations": 1},
  "performance_acceptance": false
}
```

### 在已有模型中接入 MegaMoE

保留原有的路由器、共享专家和可训练权重。将 MoE 层中对 `native_experts` 的调用替换为 `MegaMoeExperts`，由它分发 token、执行选中专家的计算并合并各专家的输出。

本例使用 BF16 和不截断的 SwiGLU，用路由权重对下投影的输出加权。MoE 层持有[本地专家权重](docs/mega_moe.md#输入与权重)，其中 gate 和 up 两个投影的权重存储在同一个张量中。
传入已初始化的专家并行组 `ep_group` 和全局专家数 `num_experts`。

```diff
 import torch.nn as nn
+from hyper_multicore import MegaMoeExperts

 class MoE(nn.Module):
     def __init__(self, config, ep_group):
         super().__init__()
         ...
+        self.executor = MegaMoeExperts(
+            hidden_size=config.hidden_size,
+            intermediate_size=config.intermediate_size,
+            num_experts=config.num_experts,
+            top_k=config.top_k,
+            ep_group=ep_group,
+        )

     def forward(self, x):
         _, topk_weights, topk_ids = self.gate(x)
-        routed = self.native_experts(x, topk_ids, topk_weights)
+        routed = self.executor(
+            x, topk_ids, topk_weights,
+            expert_weights=(self.gate_up_weight, self.down_weight),
+        )
         return routed + self.shared_expert(x)
```

💡 多层接入时，由模型创建一个 `MegaMoeExperts`，配置兼容且串行执行的各层共用该实例，并在调用时传入各自的 `expert_weights`。

[模型接入与权重迁移](examples/README.md#moe只替换路由专家执行)

---

<a id="文档"></a>

## 📖 文档

| 需求 | 阅读入口 |
| --- | --- |
| 选择 PyTorch 组件 | [Python 接口](src/hyper_multicore/README.md) · [各组件硬件支持](src/hyper_multicore/README.md#硬件支持) · [MegaGate](docs/mega_gate.md) · [MegaMoE](docs/mega_moe.md) · [MegaMHC](docs/mega_mhc.md) |
| SDK | [仓外开发](sdk/README.md) · [组件契约](sdk/docs/CONTRACT.md) · [可用接口清单](sdk/docs/API.md) |
| 构建和安装 wheel | [构建指南](docs/build.md) |
| 接入已有模型并复用权重 | [模型接入与示例](examples/README.md) |
| 跨卡分担热点专家的计算 | [HotReplica 指南](docs/hot_replica.md) · [设计](docs/design/hot_replica_design.md) |
| 了解多核并行与通算融合 | [系统架构](docs/architecture.md) · [技术博客](docs/blog/hyper_multicore.md) |
| 查看任务时间线与张量值 | [诊断指南](docs/diagnostics.md) |
| 参与开发并运行检查 | [开发指南](AGENTS.md) · [测试与静态检查](tests/README.md) |

---

<a id="技术报告"></a>

## 📄 技术报告

[1] Z. Jin et al., “HyperParallel-MoE: Multi-core interleaved scheduling for fast MoE training on Ascend NPUs,” 2026, arXiv:2605.23764 (<https://arxiv.org/abs/2605.23764>).

---

## 致谢

感谢 [USTC-MLSys Lab](https://ustc-mlsys.github.io) 对 HyperMultiCore 的贡献和支持。

---

## 引用

如果在研究中使用了 HyperMultiCore，请引用 [HyperParallel-MoE 论文](https://arxiv.org/pdf/2605.23764)。

```bibtex
@misc{jin2026hyperparallelmoe,
  title = {{HyperParallel-MoE}: Multi-Core Interleaved Scheduling for Fast {MoE} Training on {Ascend NPUs}},
  author = {Zewen Jin and Congkun Ai and Guangpeng Zhang and Hanbo Zhang and Haoran Wang and
            Shihan Xiao and Da Lei and Xuefeng Jin and Teng Su and Cheng Li},
  year = {2026},
  eprint = {2605.23764},
  archivePrefix = {arXiv},
  primaryClass = {cs.DC},
  url = {https://arxiv.org/abs/2605.23764}
}
```

---

## ⚖️ 许可证

[Apache 2.0 许可证](LICENSE)
