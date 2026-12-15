# P30W · 轮地响应与 48 种巡检布局

机器人 P30W-C0-HW0D3，本地无外设流程。使用本机工程里的原机 URDF、ONNX、MuJoCo、历史采集、巡检引擎与环境。无需机器人、网络、手柄或模型服务。先看结果与适用范围（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/跨速接触01/跨速接触与停稳.md）和总目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md）。

## 复算

脚本默认独占创建结果，示例用新目录。依赖本台完整检出、本轮代码、原始历史与已校验上游。所有序列都按归档板时复算。下方先跑数值任务再重建表。独立仿真只消费历史输入或合成观测。汇总使用已冻结的三个并行结果树，未修改其中的任何文件。

~~~bash
set -euo pipefail
cd $HOME/Workspace/RoboDog
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
w=$HOME/Workspace/RoboDog/实验
o="$w/P30W_仿真训练/手动双向三圈_20261212T100859Z"
r="$o/原厂策略闭环"
j=unit_tests/task_p30w_s2r_traction
stage="$r/轮轴响应01"
src="$stage/转向输入"
pace="$r/平动观测01"
pol="$r/指令分解01"
prev="$w/P30W_运动采集/步控_20261212T022002_376950376Z"
input="$prev/离线仿真/跨场同指令验证_01/输入"
raw="$w/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
temp="$(mktemp -d)"
base="$temp/原厂策略闭环/跨速接触01"
mkdir -p "$base"
f="$base/接触辨识/frozen.json"
for d in main speed rgb hold; do "$py" -B -m unittest discover -v -s "$j/$d"; done
"$py" -B -m s2r_traction.grid "$src" "$stage/腿轴辨识/frozen.json" "$base/接触辨识"
"$py" -B -m s2r_traction.halls "$f" "$w/P30W_Agent巡检/巡检30_20261212_01" "$base/新增巡检" "$temp/rooms"
"$py" -B -m s2r_traction.reaction "$src" "$f" "$base/轮轴反力"
args=("$src" "$raw" "$input" "$prev/自动补录" "$o/转向模型" "$pol" "$f")
"$py" -B -m s2r_traction.steer "${args[@]}" "$base/跨速积分"
"$py" -B -m s2r_traction.pair "$src" "$pace" "$f" "$base/新增巡检" "$base/综合复核"
"$py" -B -m s2r_traction.pulse "$src" "$base" "$pace" "$base/连续激励"
"$py" -B -m s2r_traction.lag "$src" "$base" "$pace" "$base/共同时序"
"$py" -B -m s2r_traction.longer "${args[@]}" "$base/整段时序"
mkdir "$temp/视觉"
cp -a "$pace" "$temp/原厂策略闭环/"
cp -a "$o/视觉/持续停稳01" "$o/视觉/交付闭环01" "$temp/视觉/"
"$py" -B -m s2r_traction.catalog "$temp" "$base/复核索引" "$temp/rebuilt.sqlite3"
/usr/bin/python3 -B -m s2r_traction.charts "$base"
echo "$base"
~~~

独立复算的边沿审查和偏移反例使用 pulse_verify/REVIEW.log（../../../unit_tests/task_p30w_s2r_traction/pulse_verify/REVIEW.log），请把该处的 rerun 换成本次新的子目录。首次试跑历史峰值脚本发现高级索引的样本维数不匹配，已修正并由 lag.increments 的分窗等值校验和独立重积分覆盖。端点用相邻两个反馈格，不跨物理重置。原始逐轴峰值表未剔除弱峰，统计应以共同时序目录的峰值筛查表为准。

## 各专项的输入与命令

- 平动观测（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/平动观测01/平动观测.md）给出 speed 系列、实录因果取样和仿真真值核对。
- 持续停稳（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/持续停稳01/持续停稳复核.md）给出 hold 系列、受力脉冲、定位漂移与清场重新计时。
- 双摄交付（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/交付闭环01/交付闭环.md）给出 rgb 系列、交付时间、全长与动态组，以及 200 ms 对照。实录的图像和模拟场景分离，不能推断现场识别。

## 查表与本地恢复

本轮数据库（../../../unit_tests/task_p30w_s2r_traction/main/本轮.sqlite3）是只读用的可重建 SQLite 衍生表。真实遥测的 PostgreSQL 批次及恢复说明见归档入口（../../p30w_archive/README.md）。在上述环境下运行下列命令，后者在临时目录中检验本轮本机对象并重建 SQLite，不写入 NAS。恢复要求本地内容对象、摘要、代码和解释器齐全。

~~~bash
"$py" -B - "$j/main/本轮.sqlite3" <<'PY'
from pathlib import Path
import sqlite3,sys
with sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+'?mode=ro',uri=True) as db:
    for query in (
      "SELECT id,model,accepted,home_error,stop_ms FROM patrol ORDER BY id,model",
      "SELECT source,model,position,speed,gyro,passed FROM shared ORDER BY source,model",
      "SELECT joint,model,status,accepted_ms FROM delay WHERE source='D2L' AND channel='velocity'",
      "SELECT id,method,max(total_ms) FROM delivery GROUP BY id,method"):
        for row in db.execute(query):print(row)
PY
"$py" -B "$j/main/restore_local.py" "$o/备份"
~~~

可按阶段筛选闭环表。closed_loop 中 phase=0 读取原时钟，phase=1 使用开场前的 MIT 相位。open_loop 采用实测 MIT，tip_s 缺失代表本次模拟结束前未越过 45°。表名 delay 对应连续变化峰关联，accepted_ms 缺失表示信号不稳定，没有启动时延的独立验收值。跨模型差异和相同时间窗不计作新的采集。

## 48 图离线图册

浏览全部 48 张轨迹（../../../unit_tests/task_p30w_s2r_traction/atlas/48图巡检轨迹.html） · 逐图原始证据与摘要（../../../unit_tests/task_p30w_s2r_traction/atlas/原始轨迹.csv）。图册含三批有不同条件的仿真，每图一条，1135 条回执已按最后 25 拍重算，其中新图使用 SR9 六条，和本轮 18 条存在重合。图册和复算代码随本地源码测试包保存，独立于已冻结的仿真版本。重建需另有上游 36 图和 6 图的轨迹。

~~~bash
view="$(mktemp -d)"
"$py" -B -m s2r_traction.atlas "$w/P30W_Agent巡检/采样时差_巡检36_01" "$o/视觉/实录巡检01" "$r/跨速接触01" "$view"
"$py" -B -m unittest discover -v -s "$j/atlas"
~~~
