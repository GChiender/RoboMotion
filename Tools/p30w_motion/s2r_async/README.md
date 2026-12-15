# P30W · 双摄时效、地面巡检和轮轴误差

交互查看 60 图及坡面漂移（../../../unit_tests/task_p30w_s2r_async/main/巡检复验.html） · 项目目标与阶段（项目目标.json） · 主报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/异步感知闭环01/异步感知闭环.md） · 本地数据库（../../../unit_tests/task_p30w_s2r_async/main/本轮.sqlite3）

本轮在模拟器中把双摄证据和 50 Hz 控制周期分开，沿用原机策略，测试 4 个新布局、5 类地面和失联处置。全项目已有 64 个不同几何布局。硬件仍用 P30W-C0-HW0D3 这一台的历史记录做对照。巡检调度是离线 LangGraph 和脚本建议，未调用线上模型或控制设备。

|问题|当前证据|下一步|
|---|---|---|
|当前摄像头能支持连续行进吗|原帧时标（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/图像交付核对01/图像交付核对.md）显示 5,300 段衔接均有缺口。20 个起始相位，无持续许可。两镜头要各自找 IMU 样本|单独测每路曝光、出队、收齐和实际推理。检查 10 Hz 模式约一个周期的等候来自哪里|
|加速后是否可行|假设时序（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/异步感知闭环01/recorded/预算.csv）取较早侧到主机 30 ms，后处理时间为原来的 80%。60 图两模型共 118/120 返航，原始时间序列用尽导致 P11 两次挂起，P71 一次有短暂超限，严格通过 117/120|当前硬件尚未证明这个时序。补跑 P11、P71 均未回填。把到位观察余量在其他场景预注册后再复测|
|对新布局是否稳健|留出测试（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/地面留出01/地面留出.md）沿用原有 50 Hz 模拟画面，两种判据各过 32/40，下坡有航向余量不足和启动拒绝。8 条压力测试另计|交叉检查地面和异步视觉。不能把地面成绩合并到不同视觉条件的返航比例中|
|停下后能否守住原位|静立复核（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/异步感知闭环01/静立/静立.csv）中，10 个组合的 30 s 最大漂移，原版 321.58 mm，增加阻尼 147.94 mm，固定轮轴参考 10.94 mm。最后一项的末 10 s 最大漂移 0.81 mm|固定轮角只在静立模型中测试，尚不能用于现场。以后还要核验编码器、载荷、切换过程、独立定位和实际轮地接触|
|轮轴模型适合训练验收吗|分解实验（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/轮轴误差归因01/轮轴误差归因.md）有 330 个窗口和 19 个条件。D2 右转首拍目标近乎相同，轮速仍有 0.984 rad/s 的差距。100 和 200 ms 的三种自主候选各 0/12 轮达到 0.15 rad/s|先保留 SR9。实录 MIT 驱动的条件预测与自主反复更新的轨迹须分列。独立标定和盲测仍需两场新数据|

## 时间余量怎么读

余量复核（../../../unit_tests/task_p30w_s2r_async/main/时延余量.csv）独立重算五种收齐与后处理组合的每个间隔，连同原始启动空档保留。取较早图像的主机估计标时，加上 250 ms，扣除转换余量、20 ms 反应周期以及下一对的预计完整交付时刻，余数为可用时间。以 D 场已记录的标时间隔和收齐后服务时间计算，后处理缩短 20% 后，去掉首个启动空档的 5,299 段中，能覆盖全部相位的最大固定收齐时间为 37.324 ms。目标 30 ms 只剩 7.324 ms。另加 5 ms 后仍全部衔接，加 10 ms 后有一段不能覆盖。最紧的一段从第 2775 对到 2776 对，序号从 0 起。这是工程测时目标，不包含真实曝光偏差的保证，也不解决首对超龄、遥测故障或占道问题。

## 复核和恢复

在工作树根目录用 Bash。依赖本机原有工程、模型、历史记录和 p30-sim2sim。版本 b19ef2b8… 中的四个本轮目录由本机恢复脚本逐文件核对，临时重建 60 表 SQLite 和自包含 HTML。仓库中的源码与测试包单独留存，未把整套历史工程或原始影像打入其中。

~~~bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
T=unit_tests/task_p30w_s2r_async
A="$T/main"
O=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
V="$O/视觉"
M="$V/全图制动01/地图.json"
D="$V/本台图像时序01"
sha256sum --quiet -c "$T/SHA256SUMS"
"$P" -B "$A/restore_local.py" "$O/备份"
/usr/bin/python3 -B "$A/check_view.py"
~~~

### 离线复跑

接续上面的环境。将数 GB 的结果写入全新目录。既有留出地图与时标、初态和回放输入见三份专项报告中的复算命令。full 为 120 条主路线，compare 与 failure 分别是 40 条时延对照和 56 条定向试验。首次调用旧版记录器时，拒绝启动分支无模型字段的错误保存在 speed 目录及 speed.log（../../../unit_tests/task_p30w_s2r_async/main/speed.log）。下列调用已处理该分支，原失败目录无需重建。P11 时钟用尽后的检查以 async.npz 的 capture 为准，不能将 trace.npz 的重复显示值当作新观测。

~~~bash
X=$(mktemp -d)
"$P" -B -m s2r_async.route "$D" "$M" "$X/full" 16 full
"$P" -B -m s2r_async.cold "$D" "$M" "$X/compare" 7 speed
"$P" -B -m s2r_async.cold "$D" "$M" "$X/failure" 7 fault
"$P" -B -m s2r_async.recorded "$D" "$M" "$V/全身调度01/long" "$X/recorded"
"$P" -B "$A/budget_review.py" "$D" "$X/recorded" "$X/时延余量.csv"
"$P" -B -m s2r_async.tail "$D" "$M" "$X/full" "$X/tail"
for g in full compare failure tail; do
  "$P" -B -m s2r_async.assess "$D" "$M" "$X/$g" "$X/核对-$g" "$g"
done
"$P" -B "$A/physics.py" "$M" "$X" "$X/物理子步.csv"
"$P" -B "$A/margin.py" "$D" "$M" "$X/三轴余量"
"$P" -B -m s2r_async.preflight "$V/地面留出01" "$X/启动跟踪"
"$P" -B -m s2r_async.grade_stand "$X/启动跟踪" "$X/静立"
~~~

### 数据表和证据

测试日志（../../../unit_tests/task_p30w_s2r_async/main/regression.txt）中 54 组共 793 项，新增 64 项。保留启动拒绝检查（../../../unit_tests/task_p30w_s2r_async/main/preflight.md）、静立设计（../../../unit_tests/task_p30w_s2r_async/main/hold.md）、浏览器检查（../../../unit_tests/task_p30w_s2r_async/main/browse.log）、PostgreSQL 回读（../../../unit_tests/task_p30w_s2r_async/main/postgres.log）和本机恢复（../../../unit_tests/task_p30w_s2r_async/main/restore.log）。本机恢复的是四个目录的 3,128 份文件，57 张数据表共 110,827 行，另有 3 张来源与字段索引。以下 SQLite 查询查看短时越线和各地面静立表现。

~~~sql
SELECT site,model,"index"+1 AS step,ms,peak_xyz,sample_xyz
FROM motion_substeps WHERE part='full' AND pass_xyz=0;
SELECT surface,model,mode,peak_mm,last10_mm,final_continuous
FROM motion_stand ORDER BY surface,model,mode;
~~~

本机归档工具的 validate、sim-index、check-all 只验证本地状态。NAS 远端追加、读回以及新实测列于集中清单（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/验收/下次统一汇报.md）。两场各至少五组，封存第二场。补采双侧独立时标和机身位置后再确认跨场轮速、姿态、时延及视觉闭环。

