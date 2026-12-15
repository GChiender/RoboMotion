# 第 73 层　跨记录时延核验

报告（正式/报告.md） · [预先口径](plan.md) · 看到主机差异后补做双订阅（双路追加.md）

从工程根按顺序运行。需本机既有采集、前层锁定文件及 p30-sim2sim 环境。调用只读，导出路径必须是新的。一次最多 4 个并行进程参与扫描。各流的第一时间列为板端发布时间，主机间隔另算。B 原始接口由 s2r_floorframe.clock_b.lateral() 返回原始字典及五个单向纯横移片段的名称、起止板时纳秒。左闭右开，关节顺序按 joint_names。每路独立采样，不要按同一行号对齐。正式下事件表单位为 ns 和 ms，双订阅表 p50、p95、maximum 为两路主机时差 ms。命名 B01 到 B08 对应第二连接段按先后排列的八次非零请求，D01 到 D06 为前六次，D1L、D1R、D2L、D2R 沿用长转称呼。整场表 R、S 分别为先前 S0、S1 的采集。

```bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
t="$PWD/unit_tests/task_p30w_s2r_floorframe/clock"
export TMPDIR="$t"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
d="$t/recheck-$(date +%s%N)"
"$py" -B -m unittest discover -v -s "$t" -p 'test_clock*.py'
for m in clock_scan clock_legacy clock_events clock_twin
do
  "$py" -Bum "s2r_floorframe.$m" "$d"
done
"$py" -B "$t/核对.py" "$d"
sha256sum --quiet -c "$t/SHA256SUMS"
```

unit_tests/clock/evidence 按 UTC 留存。三轮红灯为 15、23、6 个断言失败，另加一例速度回到旧值仍不能算三种不同读数，该断言失败后修复。末轮累计 45/45 通过。前层 contactbias/phase、wheelphase/phase、prefix/edge、station/timing 分别 64、55、9、14 项，共 142 项回归通过。最终两类测试均零失败、错误、跳过。全程无设备连接、无参数或权重修改。正式与重算的 13 份 CSV 共 1189 行、3 份 JSON 逐字节复验，SQLite 内存导入、完整性与 inspect_sim 检查见验收.log。前层文件只读。清单只收正式结果、脚本、说明、测试及日志。
