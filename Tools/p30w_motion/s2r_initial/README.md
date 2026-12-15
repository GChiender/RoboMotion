# P30W 逐轴预测和 Agent 离线巡检

本轮项目目标与验证进度（项目目标.json） · 项目总目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md） · 60 图巡检图鉴（../../../unit_tests/task_p30w_s2r_initial/sites_verify/full/双模型巡检图鉴.html） · 60 图告警对照（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/整场复核01/全图告警复核.md） · 实机与仿真（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/历史初态01/历史初态与自主转向.md）

本模块只用于本机离线实验，无硬件接入、真机部署或云端推理。模型为本台原机 URDF 派生模型和现有原厂策略。手动转向按历史上层请求驱动闭环，实录 MIT 用于重建截点之前的状态及事后计分。使用开发数据复核，未取得新场次的独立迁移证据。[实验设计](../../../unit_tests/task_p30w_s2r_initial/state/plan.md)与集中待办（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/验收/下次统一汇报.md）保留当前约束。

## 查结果

- 巡检库（../../../unit_tests/task_p30w_s2r_initial/state/巡检.sqlite3） 22 表 11,942 行，另有 comparison 视图。previous 为原流程全圈，mission 为挂起版，accepted 记录接受回执，inspection 含逐站图像、时间和动作编号。trace 提供每次仿真轨迹、决策和拒绝日志的内容摘要。panel_demo、reboot、hold、drift 存放 20 次专项对照与延续结果，原始与遮挡挑战有相同动作名称，关联时须同时带上组名。巡检图鉴绘制原流程完整路线，告警版止于首次告警。
- 动力学库（../../../unit_tests/task_p30w_s2r_initial/state/本轮.sqlite3） 45 表 45,290 行。predicted 与 sided 分别为初态与分侧对照，autonomous 和 independent_axis 为整段自主逐轴，landmark 为双摄回环联表，guard 和 paired 为制动扰动。事件主键含 event、turns 和 i。变换后的字段名将下划线后负号写作 minus。artifact 中 interrupted 为未完成草案，phase_shift 为事后探索。数据库有不同层次的同源行，不能相加作为独立样本数。
- 回归汇总（../../../unit_tests/task_p30w_s2r_initial/state/summary.json）与归档复验（../../../unit_tests/task_p30w_s2r_initial/state/restore.log）列出真实覆盖范围。原始 D 场仍由项目 PostgreSQL 管理。索引库与本轮代码保留在本地工作树。源码包依赖既有项目模块、原始实录与本机运行环境。NAS 尚待登录后增量上传与回读。

~~~sql
SELECT outcome, alarm_station, count(*), sum(returned), max(hold_motion_mm)
FROM comparison GROUP BY 1,2 ORDER BY 2;

SELECT layout,model,reference_peak_nm,gap_mm
FROM comparison WHERE reference_over>0 ORDER BY layout,model;

SELECT source,tag,joint,rmse,"limit",passed
FROM independent_axis WHERE source='D2' AND history='reset' ORDER BY tag,joint;
~~~

前两条在巡检库执行，第三条在动力学库执行。历史初态库中的运动候选不能直接迁移为真机参数。

## 还原实验

从本工作树根用 Bash。恢复器核对固定清单，复制本批七棵目录到全新临时目录，回读 2,564 个文件，逐目录验证校验表，再重建两库。它只验证本机对象和数据库重建。原 48 图完整轨迹依赖前一轮[异步联调](../s2r_jointloop/README.md)，本次恢复包含原圈的关键指标和原始文件摘要。除脚本自动清理的临时恢复目录外，重算输出均另存，不能复用已有结果目录。

~~~bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
T=unit_tests/task_p30w_s2r_initial
W=$HOME/Workspace/RoboDog/实验
O="$W/P30W_仿真训练/手动双向三圈_20261212T100859Z"
V="$O/视觉"
A="$O/原厂策略闭环"
C="$W/P30W_运动采集/步控_20261212T022002_376950376Z"
X=$(mktemp -d)
sha256sum --quiet -c "$T/SHA256SUMS"
"$P" -B "$T/state/restore_local.py" "$O/备份"
"$P" -B -m s2r_initial.catalog "$O" "$X/index" "$X/initial.sqlite3"
"$P" -B -m s2r_initial.registry "$O" "$X/mission.sqlite3"
cmp "$X/initial.sqlite3" "$T/state/本轮.sqlite3"
cmp "$X/mission.sqlite3" "$T/state/巡检.sqlite3"
~~~

## 从头积分

下段沿用上一节的变量。需要上轮 SR9 轨迹、原机模型、历史实录和环境仍在。p30-sim2sim 为 Python 3.11.16，MuJoCo 3.3.7，ONNX Runtime CPU，在本机无界面运行。双摄回环用已有 isaaclab 环境，制图用系统 Python。重新压缩的 NPZ 或路径记录可能变化，应比较数值与时标。逐字节一致只用于原样恢复与固定输入的索引重建。

~~~bash
sources=("$A/轮轴响应01/转向输入" "$W/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
         "$C/离线仿真/跨场同指令验证_01/输入" "$C/自动补录" "$O/转向模型" "$A/跨速接触01/跨速积分")
for stage in state_score state_eval asym; do
    "$P" -B -m "s2r_initial.$stage" "${sources[@]}" "$X/initial"
done
"$P" -B -m s2r_initial.asym_eval "${sources[@]}" "$X/initial" "$V/转向回环01"
"$P" -B -m s2r_initial.bounded "${sources[@]}" "$X/initial"
/usr/bin/python3 -B -m s2r_initial.charts "$X/initial" "$X/initial.png"
bash "$T/autonomous/reproduce.sh" "$X/autonomous"
"$P" -B -m s2r_initial.sites_run "$X/sites"
"$P" -B -m s2r_initial.sites_check "$X/sites"
"$P" -B -m s2r_initial.matrix "$X/review"
"$P" -B -m s2r_initial.fleet "$X/review" "$V/异步联调01" "$X/sites"
bash "$T/sites_verify/reproduce.sh" "repeat_$(date +%s)"
~~~

最后一条命令从固定批次重新生成独立图鉴，另存到测试目录。整场异常策略使用隔离试验进程，替换仅在仿真进程内生效。图鉴包含按用途、异常及轮端需求查看的入口。双摄回环（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/转向回环01/转向回环.md）、专项挂起（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/告警挂起01/告警挂起.md）、制动复验（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/制动外推02/制动外推.md）末节给出更细的运行条件和命令。
