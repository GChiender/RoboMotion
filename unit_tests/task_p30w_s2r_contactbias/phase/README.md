# 第 72 层　历史相位与长窗误差

报告（正式/报告.md） 和 [预先口径](plan.md) 分开保存。后验（后验.md） 说明了加做分析的起因。仅离线使用既有 C、D 历史片段与冻结模型。需本机原始数据、原机 URDF 和上轮完整封存。工作树根运行以下命令。新目录保留，不覆盖历史记录。

```bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
t="$PWD/unit_tests/task_p30w_s2r_contactbias/phase"
export TMPDIR="$t"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
d="$t/review-$(date +%s%N)"
"$py" -B -m unittest discover -v -s "$t" -p 'test_phase*.py'
"$py" -Bum s2r_contactbias.phase_run "$d" 8
"$py" -Bum s2r_contactbias.phase_stats "$d"
"$py" -Bum s2r_contactbias.phase_post "$d"
"$py" -B "$t/核对.py" "$d"
sha256sum --quiet -c "$t/SHA256SUMS"
```

单元测试记录放在 unit_tests/phase/evidence，按 UTC 时间排列。四轮红灯依次为 30 项中 29 条断言失败、20 条断言失败、8 条断言失败、6 条断言失败。绿灯依次合跑 30、50、58、64 项。事后分析首轮遇到 5 ms 网格复用同一 IMU 样本导致查询时标重复，保留原失败日志。改成唯一时刻查询再还原到各个采样点，未对实测包作插值。末轮单元测试 64/64、第 71 层 main、phase、speed 回归分别 38/38、55/55、37/37，均零断言失败、错误和跳过。两份计算的 7 张表和 3 份 JSON 逐字节一致。另核对了 10 份采集源哈希、228 条前层轨迹、912 行分数、原始分组和误差守恒，SQLite 内存导入 24824 行，所有正式文件通过 inspect_sim。未做在线接口或实机试验。
