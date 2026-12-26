---
name: readme-performance
description: 更新 HyperMultiCore 中英文 README 的 Performance Highlight 性能图。适用于替换 DeepSeek-V4.1 或 PanGu 测量数据、调整双语图注、复用图表样式、重新导出或核对 PNG。
---

# 更新 README 性能图

使用[同一个 HTML 模板](assets/performance.html)维护两种语言。直接打开可预览英文，在地址末尾加 `#zh` 可预览中文。README 只引用 [英文 PNG](../../../docs/images/performance.png) 和 [中文 PNG](../../../docs/images/performance.zh.png)。

## 更新数据

先核对来源、基线、设备规模、路由和计时窗口。仅替换数值时，编辑模板开头的 `metrics`，沿用现有配色、布局和单位。柱高、数值标签、曲线和最右侧两项差距由模板计算。

- 左上 `components` 按 MegaMoE、MegaGate、MegaMHC 排列。使用[组件测试](../../../docs/blog/hyper_multicore.md#51-模块收益)中原生实现与各组件前反向总耗时之比。
- 右上 `deepSeek` 依次填写[整网测试](https://www.mindspore.cn/technology-blogs/zh/2026-11-17-2)中 MegaMoE、三个组件同时启用时相对 Native 的吞吐量倍数。提升 18.34% 填 `1.1834`。组件加速比不能相加推算整网收益。
- 左下 `panGu` 使用 256 卡自然路由下的两组整网吞吐量倍数。MegaMoE 和 MegaMoE + HotReplica 都与同一 Native 对照。
- 右下 `load` 使用独立的 64 卡对照。按 Native 负载 CV 每 3 个百分点分组，三条曲线使用相同的配对步骤。每行依次填平均 CV 百分数和 Native、MoonEP、HotReplica 的单卡吞吐量。吞吐量用组内总 token 数除以总秒数和卡数，保留精度到显示时再舍入。

复核两种语言的标题、图注和 SVG 描述，尤其是记录步数、末组样本数和各区间的领先情况。分组或量程发生变化时，同步调整坐标轴、分组检查和标注。同步更新 [README.md](../../../README.md) 和 [README.zh.md](../../../README.zh.md) 的图片替代文字。

## 导出和检查

在仓库根目录运行。导图环境使用 DejaVu Sans、Noto Sans CJK SC 和 Playwright 自带的 Chromium。仅首次准备独立的制图环境时安装以下工具。

```bash
pip install playwright==1.52.0
playwright install chromium
```

用[导出脚本](scripts/render.py)一次生成两张浅色、两倍分辨率的 PNG。加 `--check` 只核对图片字节和 README 中的柱状图数值。

```bash
python .agent/skills/readme-performance/scripts/render.py
python .agent/skills/readme-performance/scripts/render.py --check
git diff --check
```

在 README 显示宽度下查看两张图，核对文字、图例与标注没有重叠。仅复现已有图片时先运行 `--check`，若字节不同，先核对浏览器和字体版本。
