# C 场四髋相位离线核对

报告（正式/报告.md） 对应冻结 SR9/full 的历史开发片段。复现依赖本机已有原始流、原机 URDF、SR9/full 及 s2r_rebound 固定索引。只读取上层和历史文件，仿真临时目录位于本子任务内。无需连接设备或服务。在工作树根目录执行以下命令，输出目录需为本子任务下未占用的直接子目录。

```bash
set -eu
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
p="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
a="$PWD/unit_tests/task_p30w_s2r_hipphase/gait"
"$p" -B -m unittest discover -v -s "$a"
"$p" -B -m unittest discover -v -s "$PWD/unit_tests/task_p30w_s2r_rebound/real"
d="$a/recheck-$(date +%s%N)"
"$p" -Bum s2r_hipphase.gait_run "$d"
"$p" -B "$a/核对.py" "$d"
sha256sum --quiet -c "$a/SHA256SUMS"
```

## 留证

单元记录保留在 unit_tests/tests/evidence。按记录 UTC 2026-12-14 依次为 G1 投影 8 个断言失败后 8/8 通过，G2 时钟 7 个失败后 16/16 通过，G3 周期 10 个失败后剩 1 个，测试信号末端实际还可容纳第六个穿零，将构造信号的固定延时从 50 调到 100 ms 以确保覆盖尾点截断后 29/29 通过，G4 时间映射 8 个失败后 37/37 通过。首次试算另查出跨四髋汇总 RMSE 尺度问题，增加实体轴反变换和同窗核查测试，2 个失败后改为先还原四个关节再汇总。第 003059 记录 42/42 通过，第 003100 前层回归 28/28 通过，分别 100%，无失败、错误、跳过。前层回归不重复计入新增测试。

正式下 6 CSV、1 JSON、1 报告通过本地内容检查。与重算下 7 份数据逐字节相同。核对.py 从 CSV 回读并做内存 SQLite 导入、时标核验、各轴与模式的均方关系核验，再从同刻表复算四轴汇总。试算为修复前的中间输出，探查.py、探查日志及其 npz 为首轮探索，重算为独立执行的重复数据，均无正式计分用途。SHA256SUMS 覆盖正式文件、最终源码、测试、核对脚本、计划、说明和留证。仅在历史窗口内作离线对照。
