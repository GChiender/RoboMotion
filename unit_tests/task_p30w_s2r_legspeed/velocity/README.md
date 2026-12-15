# 第 75 层　离线反馈核验

报告（正式/报告.md） · [预设](plan.md) · B 初查口径（口径.md） · 冻结（冻结.md） · 追加回看（追加.md） · 核验（验收.log）

从工程根运行，要求本机已封存的 P30W 实录与前层文件。读取已有板端时间。输出目录应为新路径。控制输入与检测相位不写回。逐轴表的 board 使用实录时刻，ordinal 仅按包序，full 未剔除位置有效的重复样本，clean 额外剔除各轴重复。short、slow、flat、rank、grid_edge 分别标识数量、幅值、加速度、秩、搜索边缘问题。没有角度依据时保留空值。

```bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
t="$PWD/unit_tests/task_p30w_s2r_legspeed/velocity"
export TMPDIR="$t"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
d="$t/recheck-$(date +%s%N)"
F=ea482a70b0a12356164be493e0c440522aa981c23a60cbfc054a98eb79b39f61
"$py" -B -m unittest discover -v -s "$t" -p 'test_vel*.py'
"$py" -Bum s2r_legspeed.vel_capture B "$d"
"$py" -Bum s2r_legspeed.vel_capture CD "$d" "$F"
"$py" -Bum s2r_legspeed.vel_seen "$d" "$F"
"$py" -B "$t/核对.py" "$d"
sha256sum --quiet -c "$t/SHA256SUMS"
```

unit_tests/velocity/evidence 内按 UTC 留存四轮红绿和回归。每轮先验证对应模块未实现的导入错误，再依次通过 19、22、11、9 项。最终 61 项通过，原 firstdiv/phase 和 floorframe/clock 共 92 项回归通过。两次正式计算的 14 CSV 共 15282 行、3 份 JSON 逐字节一致，核验包括 SQLite、inspect_sim、源文件和摘要检查。首轮为开发过程，清单仅收正式结果、说明、代码、测试及日志。
