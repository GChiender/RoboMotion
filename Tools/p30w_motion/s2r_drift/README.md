# Agent 巡检项目目标与 70 张地图的滑移检查

项目总目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md） · 阶段及验收状态（项目目标.json） · 70 张地图和巡检轨迹（../../../unit_tests/task_p30w_s2r_handoff/main/巡检复验.html） · 查看滑移轨迹（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/滑移复核.html） · 逐图统计（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/full/环境复核.csv）

**让 Agent 调度 P30W-C0-HW0D3，在授权区域内依次到达三个巡检点、识别目标并留证，遇阻停止，异常或失联时挂起复核，正常完成后返航归档。** 两条决策路径保留混合架构和 GPTAgent。现阶段只做离线研究，使用 LangGraph 和脚本模拟建议。本轮只检查混合路径，未调用在线模型、未接管设备、未改变原厂权重。

## 目前能确认什么

累计 70 个不同占用布局，去除了旋转和镜像重复。包含前台、仓储、冷库、展廊、循环水槽间等简化室内环境。地面、速度、故障和动力学变化均不另计新地图。历史整圈的任务口径见[前一阶段](../s2r_handoff/README.md)。本轮重点检查停车后定位冻结时，调度会不会在坡面滑移后错误恢复。

|固定观察方向的测试|核验结果|
|---|---|
|70 个布局 × 2 种动力学 × 2 种低摩擦时段|共 280 次，包含 28 条此前试验的逐值重跑。进入滑移的 264 次覆盖 66 图，按机体及关节整段数据去重为 240 条。16 次启动前被拒，单列|
|告警与恢复|264 次进入测试的任务均在摩擦变化后 60–160 ms 挂起。告警时偏离 0.20–1.49 mm。之后速度请求和命令保持零，没有再次起步|
|仿真车身位移|264 次中 262 次在告警后仍滑出 80 mm，最坏 169.88 mm。告警只阻止调度继续，物理停车仍未达标|
|启动前拒绝|P24 回字内廊、P25 丁字支路、P47 冷库前室、P66 孵化循环水槽间。首帧 372 个有效点只约束同一方向，另一方向为 0。均未提交运动请求|
|事后斜向复验|只把滑移检查用的虚拟深度相机相对机身转 45°，原导航检查、触发条件和阈值保持不变。4 张图的 16 次均进入滑移并在 80–100 ms 挂起，最坏偏移 174.73 mm。尚未验证这种布置下的完整任务|

第一批 60 图（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/layouts/check.csv） · 另外 10 图（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/repeat/check.csv） · 第一帧几何诊断（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/geometry.csv） · 事后复验（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/diagonal/check.csv） · 汇总校验（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/index70.log）。在 −2.25° 虚拟坡面上，第一次等待开始 2 秒后把摩擦系数调至 0.02 持续 1 秒或 0.04 持续 2 秒，位置、信标和几何来源同时冻结，时间戳仍然更新。IMU 使用模拟加速度和姿态叠加 D 场静止片段。每 20 ms 采样位移，以改变摩擦时的坐标为原点。延迟从改变摩擦算到挂起，和电机响应时延分开记录。这里的故障试次不计整圈返航。

## 为什么改动

- 三轮原始检查（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/独立滑移01/独立滑移.md）共 294 次，去重后 130 组完整记录、99 条机体和关节序列。逐数组对照（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/consistency.log）显示新旧固定条件的物理状态在判定分歧前一致。未限轮角的正常组和上轮渐变制动一致，限制轮角后轨迹改变，三轮受限正常组共同的 20 条则逐值一致。
- 位置共同冻结时，原方法在已滑移约 125–130 mm 后误恢复。初版 IMU 检查在上层撤回停稳标志时也清空了历史。新版在每段零速命令下，一旦观察到停稳，就持续检查至下一条非零命令。预热末 1 秒估计固定偏差，400 ms 窗内累计水平速度变化超过 20 mm/s 就挂起。已有前置窗口，所以告警可以早于 400 ms。不能识别所有匀速漂移，尚未验证时变偏差、丢帧和未出现停稳标志时的滑移。
- 新版开发和复验共 66 次。34 次滑移均挂起，26 次正常和 6 次仅带固定偏差的任务全部完成。图表选取三轮中共同冻结且轮角受限的 52 条，包含旧版漏报、迟报和新版告警。固定观察方向的全图统计另算，不能简单相加。
- 航向候选（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/航向余量01/航向余量.md）把 P84 第三站净余量从 −0.0745° 提高到 +0.1134°，开发组 39/40 提至 40/40，跨图组维持 24/24。另一条下坡路线新增 280 ms 短时超速。该候选尚未与本轮滑移监测合并。
- 驱动复核（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/驱动复核01/驱动复核.md）中 D2 首拍轮速 RMSE 从 0.3372 降至 0.3331 rad/s，两个低速段没有改善。维持现有基线，重点核对接近地面且载荷代理较高的 87/316 个轮窗，它们贡献约 59.4% 的首拍平方误差。
- 双摄复核（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/平移观测01/平移观测.md）有 37 个可评分单圈回访，辅助判据标记 14 个。整圈主机 IMU 无缺口仅剩 2 个，均未标记。人工整体平移 8 像素的对照 32 个全漏。双摄目前只用于提示复核。双向深度扫描为仿真观测，尚无同等硬件证据。

## 索引、恢复与复算

本轮 SQLite（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/本轮.sqlite3）收录四目录 48 张原表共 21,166 行、来源和字段映射，另有三个视图。环境复核 SQLite（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/full/环境复核.sqlite3）含 sites、fixed、posthoc、geometry，保留全部拒绝。原始板时由 PostgreSQL 管理。恢复记录（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/restore.log）显示本机仿真增量 b78b9df5… 的四目录 4,663 份文件能从空目录重建，两项产物为本轮 SQLite 和滑移交互页，均逐字节一致。70 图补充试验及其独立库另随工作树测试包保存，不在该版仿真增量中。本机预检 19 组清单 126,363 项，含跨版本重复，未上传 NAS。

测试汇总（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/summary.json） · 前后差异复核（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/consistency.py） · 本地清单预检（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/check-all.log）。在当前工作树根执行，复用原始数据、已有依赖及工程。源目录和旧试验均只读。复跑约需数 GB 临时空间，输出到新目录。各专项报告末尾列有各自的还原步骤。

~~~bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
O="$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z"
A=unit_tests/task_p30w_s2r_drift/main
H="$O/视觉/动静切换01"
D="$O/视觉/本台图像时序01"
I="$O/备份/全场母源.npz"
R="$(mktemp -d)"
"$P" -B "$A/restore_local.py" "$O/备份"
"$P" -B -m s2r_drift.park "$O/视觉/静立扰动01" "$R/长停"
"$P" -B -m s2r_drift.run "$H" "$D" "$R/联调" 13
"$P" -B -m s2r_drift.inertial "$I" "$H" "$D" "$R/惯性"
"$P" -B -m s2r_drift.recheck "$I" "$H" "$D" "$R/惯性" "$R/持续检查"
"$P" -B -m s2r_drift.audit "$R" "$D" "$H"
"$P" -B "$A/consistency.py" "$R" "$H"
for N in layouts repeat ; do
  SCRIPT=layout_check
  if [ "$N" = repeat ]; then SCRIPT=repeat; fi
  "$P" -B "$A/$SCRIPT.py" run "$I" "$H" "$D" "$R" "$R/$N"
  "$P" -B "$A/$SCRIPT.py" review "$H" "$D" "$R/$N"
done
"$P" -B "$A/geometry.py" "$R/layouts" "$H" "$R/geometry.csv"
"$P" -B "$A/diagonal.py" "$I" "$H" "$D" "$R/layouts" "$R/diagonal"
"$P" -B "$A/index70.py" "$H" "$R" "$R" "$R/full"
~~~

## 待集中处理

继续离线检查长停漂移、时变偏差和斜向视场在完整巡检时的退化，再验证航向改动是否导致额外超限。真实图像交付仍未达到连续通行条件，仿真使用 10 Hz 双路合成画面、30 ms 收齐和服务时间缩短 20% 的假设。需要实测证据后才能验收新策略和现场视觉闭环。

- 同平地、同载荷两场各至少五组。每组起身、静立五秒、坐下，前后各保留两秒。第二场封存到参数冻结。保留板端 IMU、16 轴反馈、MIT、仲裁与手柄、双摄和断流记录，补未截顶轮角、独立侧视和俯视、地面及载荷数据。
- 记录双路曝光、出队、收齐及识别交付时标，提供现场目标和遮挡标注。新增实测与设备操作另行安排。
- NAS 使用本机 DSM 交互登录。只在授权的数据归档目录内新增、回读、核验恢复。未取得会话前保留本机副本。

