# 第 74 层　横移切换时钟离线复核

结论与范围（正式/报告.md） · [预设口径](plan.md) · 验收（验收.log）

从项目根运行，读取已锁定的本机采集与模型时间逻辑。使用原有 ROS 库编译临时整形接口，不调用硬件、不载入权重。指定新的输出路径。导出的十张表以 clip 或 group 关联。逐拍的 num 从 0 起，时刻为板时 ns，packet 为该数据块内的行序，heart 为心跳。轮位的 slot 相对腿位五包余数，4 表示提前一包。轮位匹配的 regions 为同时满足最多配对的公共余量区间，空栏表示未知。取样表中比较的基线为 fixed 的 1450 μs。

```bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
t="$PWD/unit_tests/task_p30w_s2r_firstdiv/phase"
export TMPDIR="$t"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
d="$t/recheck-$(date +%s%N)"
"$py" -B -m unittest discover -v -s "$t" -p 'test_time*.py'
"$py" -Bum s2r_firstdiv.time_grid "$d"
"$py" -Bum s2r_firstdiv.time_bound "$d"
"$py" -B "$t/核对.py" "$d"
sha256sum --quiet -c "$t/SHA256SUMS"
```

unit_tests/phase/evidence 按 UTC 依次留存。第一轮 28 个失败，随后 31 项通过。第二轮模块尚未建立，修正手算样例后确认仍为导入错误，随后 13 项通过。第三轮缺公共区间计算，3 项失败。最终 47 项通过。回归 floorframe/clock、wheelphase/phase、floorframe/main 共 45 + 55 + 20 项通过。正式和重算的 10 CSV 共 7545 行及 2 JSON 逐字节一致，SQLite 内存导入、完整性、inspect_sim 和上层摘要复查通过。初审目录仅为开发过程，清单包含正式结果、脚本、测试、说明及日志。
