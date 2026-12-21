<!-- markdownlint-configure-file {"MD033":{"allowed_elements":["h1","picture","source","img","p","strong","a"]}} -->
<h1 id="hypermulticore" align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/hypermulticore-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/hypermulticore-light.svg">
    <img src="docs/images/hypermulticore-light.svg" alt="HyperMultiCore" width="477">
  </picture>
</h1>

<p align="center"><strong>English</strong> | <a href="README.zh.md">简体中文</a></p>
<p align="center">
  <a href="#installation">Installation</a> &emsp;·&emsp;
  <a href="#quick-start">Quick Start</a> &emsp;·&emsp;
  <a href="#documentation">Documentation</a> &emsp;·&emsp;
  <a href="#technical-report">Paper</a> &emsp;·&emsp;
  <a href="#citation">Citation</a>
</p>

## Introduction

HyperMultiCore is a MegaKernel programming framework for Ascend NPUs. It combines computation and communication
in a single kernel launch so that different cores can work on different blocks of data concurrently.

For example, in a mixture-of-experts (MoE) layer, an expert can start processing a block of tokens
while other tokens are still in transit. HyperMultiCore provides PyTorch components for
[expert routing](docs/mega_gate.md), [expert computation](docs/mega_moe.md) and
[mixing four residual streams](docs/mega_mhc.md).

---

## ⚙️ Core Design

HyperMultiCore separates what each operator computes from when and where it runs.

- ⚡ **Faster MegaKernel development.** Build a new MegaKernel by composing compute and communication tasks,
  or extend an existing one by modifying only the affected tasks and dependencies. HyperMultiCore handles scheduling
  and synchronization across cores. The [development guide](AGENTS.md) helps developers and AI coding assistants
  find reusable implementations, check interface requirements and select relevant tests.

- 🎯 **Bitwise agreement after fusion.** HyperMultiCore can interleave matrix multiplications and activations across
  data blocks while preserving the baseline’s arithmetic and rounding order within each block.
  The [eight-NPU BF16 test](tests/torch/_test_mega_moe_native_bitwise.py) checks that MegaMoE matches `NativeExperts`
  bit for bit on routed expert outputs, gradients and AdamW updates.

- 🧩 **Swappable components.** In [BF16 MegaMoE](docs/mega_moe.md#模型数学与数值语义), you can switch from SwiGLU to SiTUGLU
  by passing `activation=SiTUGLUParameters(beta=4.0)` to `MegaMoeExperts`. This replaces the forward and backward
  activation operators while reusing the same dispatch, matrix multiplication and combine operators.

---

## 📣 Latest News

- **Dec 19, 2026** · [HotReplica](docs/hot_replica.md) dynamically balances the workload by replicating busy experts on NPUs with spare capacity.
- **Nov 24, 2026** · MegaMoE helps [openPangu reach 51% MFU in low-precision training on Ascend 950 SuperPoDs](https://mp.weixin.qq.com/s/5i5cyaUayNmtfPwQL4skQw).
- **Oct 30, 2026** · [MegaGate](docs/mega_gate.md) and [MegaMHC](docs/mega_mhc.md) support [DeepSeek-V4.1 multimodal training with 1M-token sequences](https://mp.weixin.qq.com/s/2BrZTKjLDkIWmnC3cDLTiQ). With MegaMoE, they [sped up continued training by 26.9%](https://www.mindspore.cn/version-updates/zh/2_11) on 64 NPUs.

---

<a id="installation"></a>

## 🛠️ Installation

Install HyperMultiCore from [PyPI](https://pypi.org/project/hyper-multicore/) in a Linux environment with an Ascend NPU
and compatible versions of PyTorch, `torch-npu`, CANN and the driver.
Activate your Python environment and run the following commands in Bash, replacing the CANN path with your own.

```bash
source /path/to/cann/set_env.sh
pip install hyper-multicore
source "$(command -v hyper_multicore_set_env.bash)"
```

Run both `source` commands in each new shell before importing PyTorch or `torch_npu`.

To build from source, see the [build guide](docs/build.md#默认构建).

---

<a id="quick-start"></a>

## 🚀 Quick Start

Keep your router, shared expert and trainable weights. Replace the layer’s `native_experts` method call
with `MegaMoeExperts` to handle token dispatch, expert computation and result combination.

This example uses BF16, unclipped SwiGLU and routing weights applied after the down projection.
The layer owns the [local expert weights](docs/mega_moe.md#输入与权重) with gate and up packed together.
Pass the initialized expert-parallel group (`ep_group`) and the global expert count (`num_experts`).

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

💡 For compatible layers that run in sequence, create one `MegaMoeExperts` at the model level and let each layer call it with its own `expert_weights`.

[Model integration and weight migration](examples/README.md#moe只替换路由专家执行) · [Two-NPU example](examples/README.md#运行单层-moe-示例)

---

<a id="documentation"></a>

## 📖 Documentation

Most guides are in Chinese.

| Task | Guide |
| --- | --- |
| Choose a PyTorch component | [Python APIs](hyper_multicore/README.md) · [MegaGate](docs/mega_gate.md) · [MegaMoE](docs/mega_moe.md) · [MegaMHC](docs/mega_mhc.md) |
| Build and install a wheel | [Build guide](docs/build.md) |
| Integrate components and reuse model weights | [Model integration and examples](examples/README.md) |
| Share the load of busy experts across ranks | [HotReplica guide](docs/hot_replica.md) · [Design](docs/design/hot_replica_design.md) |
| Understand multicore execution | [Architecture](docs/architecture.md) · [Technical blog](docs/blog/hyper_multicore.md) |
| Inspect task timelines and tensor values | [Diagnostics](docs/diagnostics.md) |
| Contribute changes and run checks | [Development guide](AGENTS.md) · [Tests and static checks](tests/README.md) |

---

<a id="technical-report"></a>

## 📄 Technical Reports

1. Z. Jin et al., “HyperParallel-MoE: Multi-Core Interleaved Scheduling for Fast MoE Training on Ascend NPUs,” [arXiv:2605.23764](https://arxiv.org/abs/2605.23764), 2026.

---

## Acknowledgments

We thank the following partners and projects for their contributions and support.

- [Cheng Li’s Lab, University of Science and Technology of China (USTC)](https://ustc-mlsys.github.io)

---

## Citation

If you use HyperMultiCore in your research, please cite the [HyperParallel-MoE paper](https://arxiv.org/pdf/2605.23764).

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

## ⚖️ License

[Apache License 2.0](LICENSE)
