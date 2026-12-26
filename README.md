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
  <a href="#performance">Performance</a> &emsp;·&emsp;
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
while other tokens are still in transit.

---

## 🧩 Supported MegaKernels

This table covers Atlas A3 and Ascend 950PR & 950DT. See each component guide for the full platform and precision requirements.

| MegaKernel | PyTorch API | What it does | Supported hardware |
| --- | --- | --- | --- |
| [MegaGate](docs/mega_gate.md) | `MegaGate` | Selects the top-k experts for each token and computes their routing weights. | Atlas A3 Series |
| [MegaMoE](docs/mega_moe.md) | `MegaMoeExperts` | Dispatches tokens, runs the selected experts, and combines their outputs. | Atlas A3 Series, Ascend 950PR & 950DT Series |
| [MegaMHC](docs/mega_mhc.md) | `MegaMhc` | Mixes four residual streams and applies RMSNorm to the result. | Atlas A3 Series |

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

<a id="performance"></a>

## 📊 Performance Highlight

![DeepSeek-V4.1-Flash throughput rose 18.34% with MegaMoE and 26.91% with all three components. Separate component tests measured forward plus backward speedups of 1.501× for MegaMoE, 1.215× for MegaGate and 1.365× for MegaMHC. PanGu 16K throughput rose 12.95% with MegaMoE and 19.13% with MegaMoE plus HotReplica on 256 NPUs. On 64 NPUs, HotReplica led Native and MoonEP in all eight load imbalance ranges.](docs/images/performance.png)

---

## 📣 Latest News

- **Dec 19, 2026** · [HotReplica](docs/hot_replica.md) dynamically balances the workload by replicating busy experts on NPUs with spare capacity.
- **Nov 24, 2026** · [openPangu reached 51% model FLOPs utilization (MFU)](https://mp.weixin.qq.com/s/5i5cyaUayNmtfPwQL4skQw) with MegaMoE in low-precision training on Ascend 950 SuperPoDs.
- **Oct 30, 2026** · [MegaGate](docs/mega_gate.md) and [MegaMHC](docs/mega_mhc.md) support [DeepSeek-V4.1 multimodal training with 1M-token sequences](https://mp.weixin.qq.com/s/2BrZTKjLDkIWmnC3cDLTiQ). On 64 NPUs, enabling MegaMoE, MegaGate, and MegaMHC together [increased training throughput by 26.9%](https://www.mindspore.cn/version-updates/zh/2_11).

---

<a id="installation"></a>

## 🛠️ Installation

Use Linux, Python 3.10 or later, an Ascend NPU, and compatible versions of PyTorch, `torch-npu`, CANN, and the driver.
Check [PyPI](https://pypi.org/project/hyper-multicore/#files) for a wheel matching your Python version and platform.
Activate your Python environment and run the following commands in Bash, replacing the CANN path with your own.

```bash
source /path/to/cann/set_env.sh
pip install hyper-multicore
source "$(command -v hyper_multicore_set_env.bash)"
hyper_multicore_build_info
```

The last command checks package integrity and displays the build and runtime environments.
Run both `source` commands in each new shell before importing PyTorch or `torch_npu`.

To build from source, see the [build guide](docs/build.md#默认构建).

---

<a id="quick-start"></a>

## 🚀 Quick Start

### Run MegaGate on one NPU

Route 128 tokens to four experts each. The outputs are logits for all 33 experts, routing weights, and expert indices.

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

### Run MegaMoE on two NPUs

You need two available NPUs and a working HCCL environment. The wheel omits the [example script](examples/mega_moe_minimal.py).
For a PyPI install, the commands below download the matching release’s script into a temporary directory
so Python imports the installed package. Adjust the device IDs as needed.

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

The script checks for finite outputs and verifies that gradients exist. On success, rank 0 prints JSON
with the following fields, plus `rank_max_fwd_bwd_ms`, `median_ms`, and `build_info`. The timings are for diagnostics only.

```json
{
  "world_size": 2,
  "shape": {"tokens": 128, "hidden_size": 512, "intermediate_size": 128, "experts": 8, "top_k": 2, "warmup": 0, "iterations": 1},
  "performance_acceptance": false
}
```

### Integrate MegaMoE into an existing model

Keep your router, shared expert, and trainable weights. Replace the call to `native_experts` with a call to
`MegaMoeExperts`, which dispatches tokens, runs the selected experts, and combines their outputs.

This example uses BF16 and unclipped SwiGLU. Routing weights scale the output of the down projection.
The MoE layer owns the [local expert weights](docs/mega_moe.md#输入与权重) and stores the gate and up projection weights in a single tensor.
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

[Model integration and weight migration](examples/README.md#moe只替换路由专家执行)

---

<a id="documentation"></a>

## 📖 Documentation

Most guides are in Chinese.

| Task | Guide |
| --- | --- |
| Choose a PyTorch component | [Python APIs](src/hyper_multicore/README.md) · [Hardware support by component](src/hyper_multicore/README.md#硬件支持) · [MegaGate](docs/mega_gate.md) · [MegaMoE](docs/mega_moe.md) · [MegaMHC](docs/mega_mhc.md) |
| SDK | [SDK development](sdk/README.md) · [Component contract](sdk/docs/CONTRACT.md) · [SDK API inventory](sdk/docs/API.md) |
| Build and install a wheel | [Build guide](docs/build.md) |
| Integrate components and reuse model weights | [Model integration and examples](examples/README.md) |
| Share the load of busy experts across ranks | [HotReplica guide](docs/hot_replica.md) · [Design](docs/design/hot_replica_design.md) |
| Understand multicore execution | [Architecture](docs/architecture.md) · [Technical blog](docs/blog/hyper_multicore.md) |
| Inspect task timelines and tensor values | [Diagnostics](docs/diagnostics.md) |
| Contribute changes and run checks | [Development guide](AGENTS.md) · [Tests and static checks](tests/README.md) |

---

<a id="technical-report"></a>

## 📄 Technical Reports

[1] Z. Jin et al., “HyperParallel-MoE: Multi-core interleaved scheduling for fast MoE training on Ascend NPUs,” 2026, arXiv:2605.23764 (<https://arxiv.org/abs/2605.23764>).

---

## Acknowledgments

We thank [USTC-MLSys Lab](https://ustc-mlsys.github.io) for its contributions to HyperMultiCore.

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
