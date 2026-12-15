# P30W 运动标定与坡面巡检复算

本包继续使用同一工作树的 s2r、s2r_cycle、s2r_rgb、s2r_transfer、patrol30、原机模型和既有实录。仅在本机离线重算。在工作树根执行，沿用已安装的环境，输出写到新目录。源数据准备与板端读数时差见相邻 s2r_transfer/README.md。

## 运动与汇总

~~~bash
set -eo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
checkpy="$HOME/miniconda3/envs/isaaclab/bin/python"
base="$HOME/Workspace/RoboDog/实验"
tag=手动双向三圈_20261212T100859Z
o="$base/P30W_仿真训练/$tag"
p="$o/原厂策略闭环/时钟与执行响应01"
a="$base/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/输入"
d="$base/P30W_动作整理/$tag/主操作段_原频率.npz"
j=unit_tests/task_p30w_s2r_recheck
x="$(mktemp -d)"
echo "$x"
r="$x/原厂策略闭环/髋轴与角速度01"
mkdir -p "$r"
"$py" -B -m s2r_recheck.support "$p" "$r/轮地敏感性"
"$py" -B -m s2r_recheck.resist "$p" "$r/被动阻力"
"$py" -B -m s2r_recheck.axle "$p" "$r/前髋分离"
"$py" -B -m s2r_recheck.errors "$p" "$r" "$r/角速度复核"
"$py" -B -m s2r_recheck.doubles "$p" "$a" "$r/A场连贯性"
"$py" -B -m s2r_recheck.diagonal "$p" "$a" "$r/对角支撑"
"$py" -B -m s2r_recheck.combo "$p" "$a" "$r/合并复核"
"$py" -B -m s2r_recheck.rotate "$d" "$p" "$r/原厂转向"
"$py" -B -m s2r_recheck.pressure "$d" "$r" "$r/转向阻力"
mkdir "$x/视觉"
for f in 地形复核01 坡面调速01 同刻横穿01 恢复复核01 实速回放01; do
    cp -a "$o/视觉/$f" "$x/视觉/$f"
done
"$py" -B -m s2r_recheck.registry "$x" "$r/复核索引" "$x/本轮.sqlite3"
/usr/bin/python3 -B -m s2r_recheck.diagnostic_chart "$x" "$r"
for sub in fit grade grade/learn grade/cross recover rgb rgb/live; do
    "$py" -B -m unittest discover -v -s "$j/$sub"
done
"$checkpy" -B -m unittest discover -v -s "$j/physics_check"
~~~ 

仿真用 p30-sim2sim，独立积分复核需要 SciPy，图表用含 Matplotlib 的系统 Python。逐阶段独立校验和转向复核的入口保存在 unit_tests/task_p30w_s2r_recheck 下的 physics_check/README.md 与 rotation_check/复核.md。A 场连续积分只拼接重叠值一致、三路连续的相邻窗口。A0、B6 选择参数，C79、C184、D27 用于历史回归。转向的两组来自同场，均已查看过。算法选择的等效参数禁止直接回写设备。

## 巡检与双摄

上面的汇总使用冻结巡检和图像输出。重新跑仿真时，在独立目录按以下顺序执行各报告末尾的命令，指向同一组冻结上游，并将新输出根换成空目录。不要将已发布目录当作输出参数。仿真新增 160 次，统计中保留未达到刺激条件及按设计停车的情况。

|视觉目录下的报告|复算入口|
|---|---|
|地形复核01/地形巡检复核.md|grade、grade_wait、grade_check、grade_report|
|坡面调速01/坡面调速复核.md|grade_brake、grade_brake_check、grade_brake_pairs|
|同刻横穿01/同刻横穿复核.md|grade_cross、grade_cross_check|
|恢复复核01/恢复复核.md|recover_sim、recover_audit|
|交付复核01/交付复核.md|rgb_delivery、rgb_clocks、rgb_report|
|实速回放01/实速回放.md|rgb_live、rgb_live_score、rgb_live_gap|

实速回放按归档到达时间调度 JPEG，同时记录实际处理耗时，重跑耗时随主机负载改变。运行过的输出请按 SHA 和时戳保留。相机交付时间和过期空档需一并看，首级预测只允许补充告警。仿真定位与行人由场景生成，值守确认是测试输入。

## 本机归档复验

在上面 Bash 环境中单独运行以下命令。该复验依赖本机不可变对象、指定版本清单、工作树及基准 SQLite。它只在新临时目录恢复本轮七个目录并重新建表。PostgreSQL 校验只覆盖 D 场备份。NAS 登录和只追加回读见 Tools/p30w_archive/README.md，以下复验不访问 NAS。

~~~bash
"$py" -B "$j/fit/restore_local.py" "$o/备份"
Tools/p30w_archive/p30w-backup validate
Tools/p30w_archive/p30w-backup check-all
~~~
