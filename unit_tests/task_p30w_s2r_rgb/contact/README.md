# 轮地复核命令

工作树根目录运行。仅离线，输出最后一级须不存在。主程序依次冻结首组模拟阈值、评分并在同场记录计算。静止诊断为后续独立敏感性实验。人工撰写的轮地支撑复核.md 未由脚本生成，数值以两组无损回读为准。

~~~bash
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
l=$HOME/Workspace/RoboDog/实验
name=手动双向三圈_20261212T100859Z
a="$l/P30W_动作整理/$name/主操作段_原频率.npz"
o="$l/P30W_仿真训练/$name/原厂策略闭环"
dest="$o/轮地复核01"
z="$PWD/unit_tests/task_p30w_s2r_rgb/contact"
new="$(mktemp -d)/contact"
"$py" -B -m unittest discover -s "$z" -v
"$py" -B -m unittest discover -s unit_tests/task_p30w_s2r_cycle/fit -v
"$py" -B -m s2r_rgb.contact "$a" "$o" "$new"
"$py" -B -m s2r_rgb.contact_static "$a" "$new"
"$py" -B "$z/verify_contact.py" "$dest" "$new"
"$py" -B -m s2r_rgb.contact_report "$new"
~~~

首次用本任务 development 和结果目录作为两个新输出，7 件数值产物逐字节相同。对照原表从 NPZ 重算 360 个评分及静止高度。红绿输出保留在本目录，第一次 green.log 的查找边界错误已修正。17/17 新增单元通过，20/20 原回归通过。模拟自检和原记录分析均不提供实机轮地真值。
