# HyperMulticore 运行包

本包已包含所选算子、原生库及诊断工具，无需安装开发 SDK。请使用干净的 shell，
先激活匹配的 Python 环境，设置 CANN_ROOT 指向含 set_env.sh 的目录。进入解压目录后执行

```bash
unpack="$PWD"
sha256sum -c SHA256SUMS || exit 1
source "${CANN_ROOT:?请指定本机 CANN 目录}/set_env.sh" || exit 1
export PYTHONPATH="$unpack/runtime${PYTHONPATH:+:$PYTHONPATH}"
source "$unpack/runtime/hyper_multicore/lib/set_env.bash" || exit 1
python -c 'import hyper_multicore as h; print(h.__file__, h.__all__)'
```

对照 `runtime/hyper_multicore/build_info.json` 的 `product`、`python_abi`、`soc_list` 和
`variants` 选择组件、硬件及 Torch 与 torch_npu 组合。同一进程只加载一套制品。
导入路径应位于当前解压目录下。诊断默认关闭，需要时使用 `from hyper_multicore.diagnostics import profiler`。
