# P30W 由 Agent 调度的离线巡检

项目总目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md） · 阶段与验收口径（项目目标.json） · 交互查看地图和到位误差（../../../unit_tests/task_p30w_s2r_dispatch/mission/巡检轨迹.html） · 主报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/全身调度01/全身调度复核.md） · 地图数据（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/全身调度01/地图.json）

项目目标是让 Agent 根据授权的区域和任务调度这台 P30W-C0-HW0D3，依次检查三个点位，保留图像与状态证据，正常返航归档。遇到临时遮挡，先停稳，持续确认净空和当前定位后才恢复同一动作。感知过期、通信丢失或点检告警都需挂起复核。本轮只运行离线实验，保留原机 URDF 转换模型与原厂 ONNX 权重，未控制设备或调用在线模型。

## 看结果

打开交互页，先选地图，再切换 SR9 与 FIT1 两种候选动力学，逐步查看路线、到位距离、朝向和停稳记录。图上的数字是模拟机身到任务目标的偏差，不能用来说明仿真与真机相差多少。页面显示主试验结果。P38 三轴附加试验另表保存。

|检验|结果|解释|
|---|---|---|
|全身巡检（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/全身调度01/normal-a/任务.csv）|60 个不同平地布局，按用途分为 30 组。两套动力学和两条建议路径共 240 次，均完成三站巡检并返航。5,392 次动作确认，720 次点检，240 次途中恢复|混合架构模拟本地超时后切换备用建议，GPTAgent 模拟直接提供建议。LangGraph 任务与物理仿真实际运行，两条路径用相同脚本建议，每对物理轨迹一致，共 120 条不同轨迹|
|故障（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/全身调度01/fault-a/任务.csv）|4 图、7 种异常、两模型和两条路径共 112 次，全部挂起。没有挂起后继续请求非零速度的记录|56 条不同轨迹。范围限于定向故障。定位与测距共用模拟几何，双摄用合成面板和灯号|
|到位和恢复（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/全身调度01/fine/全部.csv）|2,696 个到位窗和 120 个恢复窗按 0.5 ms 回算。按原判据均通过。最大到位误差 46.80 mm、4.64°|到位要求连续 500 ms，20 ms 采样含首尾为 26 点。水平速度上限 10 mm/s，机身 z 轴角速度上限 0.05 rad/s。全部恢复还要求持续净空至少 2 s|
|接入本机实录（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/全身调度01/long/复验.csv）|六个历史双摄片段共接入 48 次。接入后 0 或 20 ms 撤销运动许可。到原观察终点 44 次停稳，延长后 48 次均在末 2 s 保持静止|撤销许可和机身停止相隔一段时间。约 10 Hz 的真实图像不能满足每 20 ms 都有新结果的要求。实录接入不能证明现场能自主通行|
|失联后姿态（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/失联姿态01/失联姿态.md）|离线重建坐下参考后，48 次仿真中平移约 294–303 mm，全部未通过巡检约束|未测得现场平移。失联时保持挂起复核，未接入自动坐下或自动恢复|
|本台运动初速（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/运动初速01/运动初速.md）|330 个短窗比较 25 组初态。100 和 200 ms 的复验中，原版和候选各有 0/12 个轮轴比较项达到 0.15 rad/s。保留原基线|3 组 × 4 轮。历史 C 场低速试次中止，D1 和 D2 同场。新参数未能跨速度改善。没有完成真机标定或新策略训练|

## 三轴附加试验

旧版时间窗复核（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/到位不确定性01/到位不确定性.md）找到 P10 的首端判定问题，主试验已使用完整时间窗。主试验后另问一个问题，若要求机身三轴角速度的模长也不超过 0.05 rad/s，会有多少次不满足。

复算 60 图（../../../unit_tests/task_p30w_s2r_dispatch/spin/baseline.csv）沿用已封存的 120 条轨迹，覆盖 3,298,816 个时点。2,695/2,696 个到位窗和 120/120 个恢复窗符合额外要求。唯一超限是 P38 的 SR9 第 17 步。20 ms 采样的峰值 0.050144，0.5 ms 子步峰值 0.050304 rad/s。没有其他窗口因提高检查频率而改判。

加严后的配对记录（../../../unit_tests/task_p30w_s2r_dispatch/spin/experiment/三轴.csv）使用滞后 5 ms 的三轴模拟观测，每 20 ms 更新，连续 26 拍达标才继续。第 17 步从 205.8 s 推迟到 206.0 s 确认，窗口内峰值降至 0.02836 rad/s。200 ms 是确认时间变化。四次完整复跑全都返航，两条不同轨迹。96 条确认逐个复算（../../../unit_tests/task_p30w_s2r_dispatch/spin/verify.csv）均过，最大值 0.03849 rad/s。此项是看到异常后的局部复验，未对其余地图重新运行加严控制，也未改写原成绩。

## 复现

在 patrol-import 的 RoboDog 工作树根目录运行。需要本机现有工程、原机资源、历史数据、浏览器和 p30-sim2sim 环境。以下先查源码与证据，再从本机归档向临时目录恢复，核对数据库和页面。复验包只含本轮源码、测试、索引、页面和三轴补充证据，不含全部历史模型及图像。

~~~bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
T=unit_tests/task_p30w_s2r_dispatch
O=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
V="$O/视觉"
M="$V/全图制动01/地图.json"
D="$V/本台图像时序01"
X=$(mktemp -d)
sha256sum --quiet -c "$T/SHA256SUMS"
"$P" -B "$T/mission/restore_local.py" "$O/备份"
/usr/bin/python3 -B "$T/mission/check_view.py"
~~~

以下接续上述终端。新运行写在 X 指向的临时目录内，不修改已封存版本。全量复跑需数 GB 空间。先运行主试验和异常任务，再复算计时窗口，汇总表与人工研判报告分开。

~~~bash
"$P" -B -m s2r_dispatch.mission "$M" "$X/full" normal 16
"$P" -B -m s2r_dispatch.mission "$M" "$X/fault" fault 4 P01 P35 P46 P69
"$P" -B -m s2r_dispatch.fine "$M" "$X/full" "$X/fine" 3
"$P" -B -m s2r_dispatch.audit "$M" "$X/full" "$X/normal-a" normal
"$P" -B -m s2r_dispatch.audit "$M" "$X/fault" "$X/fault-a" fault
"$P" -B -m s2r_dispatch.tape "$D" "$M" "$X/tape"
"$P" -B -m s2r_dispatch.extend "$D" "$M" "$X/tape" "$X/long"
"$P" -B -m s2r_dispatch.collate "$X" "$V/整场复核01" "$X/汇总"
cp -rn "$X/long" "$X/汇总/"
"$P" -B "$T/spin/baseline.py" "$X/汇总" "$X/baseline.csv"
"$P" -B -m s2r_dispatch.spin "$X/汇总" "$X/spin"
"$P" -B "$T/spin/verify.py" "$M" "$X/spin" "$X/verify.csv"
~~~

## 索引、备份和下一步

测试记录（../../../unit_tests/task_p30w_s2r_dispatch/mission/regression.txt）覆盖 50 组 729 项，新加 63 项。浏览器在桌面与移动宽度各查看 60 图和 2,696 步。本机恢复（../../../unit_tests/task_p30w_s2r_dispatch/mission/restore.log）验证版本 9f02aeba… 的四个新增目录，共 3,383 个文件。重建本轮 SQLite（../../../unit_tests/task_p30w_s2r_dispatch/mission/本轮.sqlite3）的 46 张表和交互页后，文件均与原件逐字节相同。PostgreSQL 回读（../../../unit_tests/task_p30w_s2r_dispatch/mission/postgres.log）检查 D 场记录、关节、IMU、事件。16 组本机清单 76,105 条包括历史版本重复。P38 后续复跑和三轴复算随本地复验包单列。NAS 尚待本机 DSM 登录会话，未完成远端追加与回读。

下一轮先验证异步感知的有效期与停车距离，预先固定三轴标准，在留出地图及不同地面复验。按集中待办（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/验收/下次统一汇报.md）补两场各至少五组实测并提供独立位姿，第二场封存。还需核对真实巡检对象、模型端到端延迟、在线建议与人工接管。实测误差达标后再验收运动策略训练与现场闭环。

