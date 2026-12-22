# MegaKDA 950DT 变长序列 CycleTrace

下载 [megakda_cv_offline.html](megakda_cv_offline.html) 后直接用浏览器打开。HTML 已内嵌全部数据，可切换卡号、采样轮次和激活模式，查看前反向 CP、A8 和逐核流水。

本次采集使用 `feat/mega-kda-950dt@4549ca6`，每卡 8,192 token，H32、D128、CP8，BF16，Direct AllGather。F/G 低秩投影融合，低秩维度 128。Q、K、V、逐头 β 和 O 投影在核外。全局文档边界为 `[0, 19514, 33810, 50874, 65536]`。

[原始 JSON](records/packed_fused/) 按 `模式.卡号.内容.json` 命名。模式为 `save` 或 `recompute`，卡号为 0 至 7。每组包含 6 对前反向调用。

| 内容 | 用途 |
| --- | --- |
| `task_unfenced` | 原始 Chrome Trace，可直接加载到本地时间线查看器 |
| `forward`、`backward` | 前向和反向调度计划，按 task ID 对照阶段、依赖和事件 |
| `check` | 记录数、丢弃数和采集开关前后的输出及梯度一致性 |

共 192 次内核调用、466,368 条记录，零丢弃。不同卡的时间轴分别归零。任务时间包含打点和内部同步，AG 包含对端等待。
