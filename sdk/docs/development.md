# 标准图与任务采集

先按[独立工程指南](../README.md)准备组件、Host 与 Device 入口。对已使用调度图、RuntimeConfig 和
标准 worker 记录协议的程序，用以下流程接入执行。这里的 `native` 是组件自己的框架绑定。

```python
from hyper_multicore.runtime import execute_plan, prepare_execution_plan

def build(graph, config, device, rank):
    return prepare_execution_plan(
        graph, config, kernel_name="copy_scale", parameter_count=3, device=device, rank=rank,
    )

def forward(plan, source, temporary, output, events, native):
    def submit(runtime, counters, buffer):
        return native(source, temporary, output, runtime, counters, buffer)

    return execute_plan(
        plan, submit, lambda: (source, temporary, output),
        direction="forward", event_counters=events,
    )
```

- 每份静态计划只准备一次。参数序列与任务端口的实际 ABI 顺序一致。反向传 `direction="backward"`，
  重算复用前向入口。不要在持久计划中捕获某一步的设备张量。
- `submit(runtime, counters, buffer)` 在当前流提交原生调用。关闭时 buffer 复用 counters，无计数器时复用 runtime。
  设备侧按模式判断是否写入。普通 ABI 不同的组件可提供 `ordinary()`，此时关闭路径直接返回该调用的结果。
- 若普通配置已有其他所有者，可传延迟生成计划的零参数函数，并提供 `ordinary`。
  `tags()`、`annotation_factory()` 只在采集窗口执行。自有的阶段别名、归属、额外记录容量与解码规则按需提供。
  只实现任务时间线的 ABI 传 `profile_only=True`，请求张量转储时明确拒绝。
- 进入 `submit` 后，即使回调抛错也可能已有设备写入。采集器会等待后再回收，等待失败则保留缓冲，
  下一次开窗先重试。验证时分别注入提交前错误、部分提交后的错误及连续等待失败，确认首错和存储生命周期。
- 默认不采集。使用者通过 `from hyper_multicore.diagnostics import profiler` 开启
  `with profiler.profile() as capture:`。在窗口结束后调用 `capture.export_chrome_trace(path)`。
  验证 `megaKernelCycleTrace` 中调用、方向与 rank，要求 `recordCount > 0` 且 `droppedRecordCount == 0`。
- 自定义流水需绑定图的适配器或实现相同设备协议。直接调用无打点的自定义二进制时，安装诊断工具不会自动产生任务数据。
  独立 C ABI 示例不依赖 Python 诊断包。完整、组合和单算子 Torch 包都默认携带诊断工具。

验收顺序为关闭、开启、重算、异常取消、重试、再次关闭。比较输出、梯度与逐流语义。关闭时检查
无新增设备分配、命令、回读和同步。性能基线也要关闭采集。完整规则见[开发契约](CONTRACT.md)。
