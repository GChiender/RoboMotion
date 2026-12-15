# P30W · 60 图 Agent 巡检、故障制动和真实转向对照

项目总目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md） · 当前目标进度（项目目标.json） · 本轮 60 图制动对照（../../../unit_tests/task_p30w_s2r_clock/brake/巡检60图.html） · 原始三点巡检与返程（../../../unit_tests/task_p30w_s2r_initial/sites_verify/full/双模型巡检图鉴.html）

用本地 LangGraph 分派经过检查的动作，MuJoCo 和原机策略执行，按实际观测决定后续许可。混合架构与 GPTAgent 的在线建议均未接入。所有结果限离线历史回归和合成环境。没有实机下发、远程登录、训练部署或自动解锁入口。故障注入只更改仿真进程内的虚拟消息。

## 证据入口

- 首段制动和故障（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/全图制动01/巡检制动与失联.md）。新增 600 次短窗，复用已验证的 60 个平面几何布局。此前有 [120 圈路线和 120 个告警任务](../s2r_initial/README.md)。[原版力矩逐步核查](../../../unit_tests/task_p30w_s2r_clock/sites/README.md)、[120 对横穿制动](../../../unit_tests/task_p30w_s2r_clock/clean_check/README.md)、[480 例故障](../../../unit_tests/task_p30w_s2r_clock/loss_check/README.md)各有独立复算。
- 真实板时、时延和逐轴对照（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/双拍时钟01/时钟与响应.md）。[取帧与信息边界](../../../unit_tests/task_p30w_s2r_clock/prefix/README.md)、[响应配对](../../../unit_tests/task_p30w_s2r_clock/pairs/README.md)、[仿真重算复核](../../../unit_tests/task_p30w_s2r_clock/audit/README.md)。未获得额外整场实机留出。按已知更新时刻和反馈复现原厂策略与自主预测分开评分。
- [双摄时移](../../../unit_tests/task_p30w_s2r_clock/image/README.md)、[挂起长停](../../../unit_tests/task_p30w_s2r_clock/hold/README.md)、[两路共同偏差](../../../unit_tests/task_p30w_s2r_clock/margin/README.md)。光流匹配不单独决定曝光时间。未知同偏界时保持复核，仿真通过不产生恢复许可。
- 集中待办（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/验收/下次统一汇报.md）。下一步需隔离两场各至少五组实测，核对接触初态、轮速、支撑、定位和视觉误差。当前不按这一批实录更换控制参数。

## 从本机快照恢复

在本工作树根用 Bash 运行以下命令。依赖既有工程与本机软件。恢复程序按固定版本核对沙箱外的本机备份清单，在全新的临时目录重建本次 6 个目录的 1,513 个文件、两份 SQLite 和交互页，逐字节核验。包括 600 个新增仿真档，旧对照由已封存的上一版本提供。原始 D 场另用项目 PostgreSQL 恢复检查。源码包包含本轮模块、测试和结果索引，不含全部原始录像、模型权重、旧工程代码或临时试算目录。NAS 尚无本次云端回读凭证。

~~~bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
T=unit_tests/task_p30w_s2r_clock
L=unit_tests/task_p30w_s2r_initial/sites_verify/full
W=$HOME/Workspace/RoboDog/实验
O="$W/P30W_仿真训练/手动双向三圈_20261212T100859Z"
A="$O/原厂策略闭环"
C="$W/P30W_运动采集/步控_20261212T022002_376950376Z"
D="$W/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
U="$A/轮轴响应01/转向输入"
I="$C/离线仿真/跨场同指令验证_01/输入"
X=$(mktemp -d)
sha256sum --quiet -c "$T/SHA256SUMS"
"$P" -B "$T/brake/restore_local.py" "$O/备份"
"$P" -B -m unittest discover -s "$T/update" -v
~~~

## 从零重跑物理

下列入口接续上面的环境，输出必须另存。裸时钟、前史取帧、条件化单步预测和同段 MIT 比较分别由不同程序完成。交互报告读取封存的全图制动目录及独立复算表。故障和横穿仿真每个案例保留原始 trace.npz 与 review.json。

~~~bash
"$P" -B "$T/brake/replay.py" "$L" "$O/视觉" "$X/clean" 120
"$P" -B "$T/brake/fault.py" "$L" "$X/loss" 60
"$P" -B "$T/brake/catalog.py" "$O/视觉/全图制动01" "$X"
"$P" -B "$T/sites/check.py" "$O/视觉"
bash "$T/edge/reproduce.sh" "$X/edge"
FILES=("$U" "$D" "$I" "$C/自动补录" "$O/转向模型" "$A/跨速接触01/跨速积分")
for split in train review; do
  "$P" -B -m s2r_clock.assess "${FILES[@]}" "$A/历史初态01" "$X/clock" "$split"
done
"$P" -B -m s2r_clock.sense "${FILES[@]}" "$X/clock"
"$P" -B -m s2r_clock.select_frame "${FILES[@]}" "$X/clock"
"$P" -B -m s2r_clock.onset "$U" "$D" "$I" "$A/轮轴响应01/轮轴辨识/frozen.json" "$A/边沿时标01" "$X/clock"
/usr/bin/python3 -B -m s2r_clock.charts "$X/clock" "$X/时钟对照.png"
"$P" -B -m s2r_clock.catalog "$O" "$X/index" "$X/时钟.sqlite3"
~~~

## 查数据库

巡检库（../../../unit_tests/task_p30w_s2r_clock/brake/巡检.sqlite3）里的 runs 视图按文件及制动方案关联每次故障和独立复核。crossing 与 crossing_audit 存放首窗及延长后的时间。地图的输入见 sites，旧版超限详情见 limit_events。

~~~sql
SELECT mode,brake,count(*),sum(withdrawn),sum(still_broken),max(from_reference_mm)
FROM runs GROUP BY 1,2;
SELECT id,model,mode,brake,settle_ms,final_confirmation,final_pad
FROM runs WHERE final_pad=0 ORDER BY 1,2,3,4;
~~~

时钟与视觉库（../../../unit_tests/task_p30w_s2r_clock/update/本轮.sqlite3）含 56 张表，52 个 CSV 共 139,401 行。sources 与 fields 给出原表、原列以及路径。motion_response 使用每轴每个采样区间，先按原始边沿配对，缺测不可当作零。审计和多模型结果不能相加作为独立测次。

~~~sql
SELECT model,n,paired,feasible,mean_abs,worst FROM motion_response_summary
WHERE age=100 AND cohort='both';
SELECT source,mode,mae,miss,extra FROM motion_review_clock WHERE age=0;
~~~
