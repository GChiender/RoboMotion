# P30W · 巡检暂停、失联停稳与短时预测

项目总体目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md） · 本轮目标及进度（项目目标.json） · 交互查看 60 张图上的暂停与恢复（../../../unit_tests/task_p30w_s2r_settle/feedback/巡检复核.html） · 实机和仿真误差（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/反馈相位01/反馈相位与预测.md）

目标是由 Agent 在授权区域内调度本台 P30W-C0-HW0D3，按地图依次抵达三处巡点，采证，异常时暂停或挂起，正常结束后返航归档。目前仅离线。可用交互页按地图编号和建议路径逐条查看测试。页面不连接模型、相机或机器人。实机动力学和视觉仍待独立验证。

## 已运行的检验

|问题|本轮观察|边界|
|---|---|---|
|手动或传感器暂停后，能否用旧到位回执继续|[新适配器](../../../unit_tests/task_p30w_s2r_settle/receipt/README.md)测试了 60 张图、混合架构和 GPTAgent、正常与暂停两种条件，共 240 条任务路线。10,784 个无效窗口全挡住，5,392 个动作均凭当拍的新证明推进|只是脚本建议、模拟定位、内存任务图。原任务图保持原状。到位确认要与持续停稳的物理证明联调。授权队列还需要单独监视供应方断连|
|故障后是否一直保持静止|原有 480 条动力学试验续算 30 s（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/失联长停01/失联长停.md）。22 次首次停稳后速度再超线，8 次只在续算期间出现，全部任务一直挂起|故障不自动恢复。未验证实机急停或蹲下。停稳后仍可能累计偏移|
|实拍双摄能否确认净空|5,301 对前后图像的实录复验（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/实录通行01/实录通行.md）表明仅无告警不足以放行。独立净空检查（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/调度净空01/调度净空.md）拦截 4,800 次异常|未改权重，真实净空测距和跨场识别待验证。仿真面板只验证数据流程|
|是否接近本台实机|330 个预测窗复算（../../../unit_tests/task_p30w_s2r_settle/audit/short.md）及[126 条长转轨迹复算](../../../unit_tests/task_p30w_s2r_settle/audit/README.md)通过。D2 的 SR9 轮速 RMSE 在 100 ms 为 0.832 rad/s，整段为 2.616 rad/s|真实 D1 和 D2 同场。独立重算能验证数值与时序，独立实测才能检验泛化。保留 SR9 与 FIT1 供对照|

60 张地图为不同几何布局，有 30 个可能近义的用途标签。整圈的 MuJoCo 任务和仅考察故障分支的短程仿真分开统计。历史 120 圈与 120 次告警任务（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/整场复核01/全图告警复核.md）不与本轮脚本路线重复计数。下一步把新适配器与实际模拟定位、停稳时间窗、异步测距和虚拟双摄合并验证。继续核对接触初态、姿态和长时漂移。下次现场与 NAS 输入清单（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/验收/下次统一汇报.md）保持有效，重新确认到位还需要独立定位和真实时间戳。

## 本机恢复与交互查看

工作树根目录下用 Bash。依赖本机现有 RoboDog 模型、历史源文件和 Python 环境。离线恢复脚本核对固定的版本和清单，在新目录逐件恢复本轮五个目录，并重建 SQLite。工作树独立源码测试包另含两次暂停回执的逐动作、关键拍记录以及交互页，未打包历史工程、权重和录像。

~~~bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
T=unit_tests/task_p30w_s2r_settle
W=$HOME/Workspace/RoboDog/实验
O="$W/P30W_仿真训练/手动双向三圈_20261212T100859Z"
A="$O/原厂策略闭环"
C="$W/P30W_运动采集/步控_20261212T022002_376950376Z"
D="$W/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
U="$A/轮轴响应01/转向输入"
I="$C/离线仿真/跨场同指令验证_01/输入"
FILES=("$U" "$D" "$I" "$C/自动补录" "$O/转向模型" "$A/跨速接触01/跨速积分")
X=$(mktemp -d)
sha256sum --quiet -c "$T/SHA256SUMS"
"$P" -B "$T/feedback/restore_local.py" "$O/备份"
"$P" -B -m s2r_settle.catalog "$O" "$X/本轮.sqlite3"
"$P" -B -m s2r_settle.browse "$O/视觉/全图制动01/地图.json" "$X/本轮.sqlite3" "$T/receipt/final" "$X/巡检复核.html"
cmp "$T/feedback/巡检复核.html" "$X/巡检复核.html"
/usr/bin/python3 -B "$T/feedback/check_view.py"
"$P" -B "$T/receipt/audit.py" "$O/视觉"
~~~

## 重算实验

沿用上面的 Bash 环境。各输出使用新目录。恢复和审计直接使用既有清单。重算不改归档。图像复验可另外按本工作树的 [RGB 重放脚本](../../../unit_tests/task_p30w_s2r_settle/rgb/replay.sh)以新目录名执行，使用原场时标和离线识别记录。

~~~bash
for split in train review; do
  "$P" -B -m s2r_settle.pair "${FILES[@]}" "$X/phase" "$split"
done
for run in loop roll; do
  "$P" -B -m "s2r_settle.$run" "${FILES[@]}" "$A/双拍时钟01" "$X/phase"
done
"$P" -B -m s2r_settle.short "${FILES[@]}" "$A/历史初态01" "$X/phase"
/usr/bin/python3 -B -m s2r_settle.chart "$X/phase" "$X/预测对照.png"
"$P" -B -m s2r_settle.onset_run "$U" "$D" "$I" "$A/边沿时标01" "$A/双拍时钟01/响应" "$X/onset"
"$P" -B -m s2r_settle.onset_compare "$A/双拍时钟01/响应" "$X/onset"
"$P" -B -m s2r_settle.park "$X/park"
"$P" -B -m s2r_settle.park_report "$X/park"
"$P" -B -m s2r_settle.receipt_cases "$O/视觉" "$X/receipt"
for f in actions.csv events.csv run.json; do cmp "$X/receipt/$f" "$T/receipt/final/$f"; done
~~~

## 检索与验收

本地 SQLite（../../../unit_tests/task_p30w_s2r_settle/feedback/本轮.sqlite3） 含 38 张表，35 张源 CSV 共 125,440 行，artifacts、sources 和 fields 保留来源和字段。时间戳使用原整数。下例列出后组长转在 100 ms 各轴未通过项，以及 30 秒续算新增超线的地图。

~~~sql
SELECT axis,rmse,"limit" FROM motion_axis
WHERE source='D2' AND mode='sr9' AND horizon_ms=100 AND ok=0 ORDER BY axis;
SELECT id,label,sum(extension_lost) FROM park_cases GROUP BY id,label HAVING sum(extension_lost)>0;
~~~

测试记录（../../../unit_tests/task_p30w_s2r_settle/feedback/regression.txt）覆盖 45 组、666 项，其中 100 项为本轮。另以 Chromium 遍历交互页 60 张图和两条建议路径下的全部暂停动作。本机恢复记录（../../../unit_tests/task_p30w_s2r_settle/feedback/restore.log）对应仿真版本 6dfb91f1…，1,491 个文件包含五份 SHA256SUMS。独立 PostgreSQL COPY 回读见实录核验（../../../unit_tests/task_p30w_s2r_settle/feedback/postgres.log）。工作树运行 Tools/p30w_archive/p30w-backup 的 validate、sim-index、check-all 三项。15 组本地清单共 63,109 条，包含历史版本重复对象。本轮未接入 NAS，不能据本机通过推断远端已存。
