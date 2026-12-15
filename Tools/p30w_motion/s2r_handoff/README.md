# RoboDog 项目目标与巡检复验

查看 70 张地图和本轮任务（../../../unit_tests/task_p30w_s2r_handoff/main/巡检复验.html） · 项目目标（项目目标.json） · 逐图清单（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/动静切换01/全部环境.csv） · 本批 SQLite（../../../unit_tests/task_p30w_s2r_handoff/main/本轮.sqlite3） · 测试结果（../../../unit_tests/task_p30w_s2r_handoff/main/summary.json）

**让 Agent 调度本台 P30W-C0-HW0D3 接收巡检任务、逐站到位、采集可核实的证据、异常停车并交由人工复核，最后返航归档。** 本台动力学和双摄时序需要先在独立场次通过，之后才验收仿真训练、视觉闭环与受控实机。保留混合架构和 GPTAgent 两条路径。当前仍在离线阶段，用本地 LangGraph 运行任务逻辑，采用脚本模拟建议方和超时。本轮只复验混合路径，未调用线上 GPT、接管设备或更新原厂权重。

## 怎么看结果

打开交互页可选任一环境，P81–90 还可以切换地面、模型和三种停车方式，拖动时间轴查看实跑仿真轨迹及回执。左上角的环境编号保留历史空号。P01–48、P65–76 展示原有规划。历史 60 图的实跑证据见[异步感知复验](../s2r_async/README.md)。本轮增加 P85–90，按空间占用过滤旋转和镜像重复后累计 70 张。它们是不同的简化布局，未把不同速度、材质、模型或策略算成新环境。

|检验|可复核的结果|判断|
|---|---|---|
|任务执行（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/动静切换01/动静切换.md）|204 次常规和跨带任务中 189 次完成。原制动 57/68，立即固定轮角 65/68，渐变固定 67/68。6 个新布局三组各 24/24|新图参数在开跑前冻结。只有此前的开发布局拉开差距。P84 下坡 SR9 拍了三站，第三站航向加定位余量超过 5°，只签收两站|
|同一运动状态下停车（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/动静切换01/同状态/停车.csv）|52 个相同起点，渐变固定将确认后漂移中位数从 3.62 降到 1.83 mm，最大值从 14.77 降到 7.12 mm。最坏停稳确认耗时从 2.20 增到 2.24 s|最坏初次否决后位移均为 41.29 mm。渐变有 2 次短暂再超限，原制动没有。保留渐变作研究候选|
|失联与再超限（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/动静切换01/再超限.csv）|安排 24 次模拟失联，2 次未启动。行进中的 22 次均进入人工复核，速度请求立即撤销，实际速度命令仍按原有斜坡减速 9 拍，180 ms 归零|机身停稳时间另计。没有自动蹲下。全部 2,400 段运动后零速中有 26 段在首次确认后又超限，203 拍未请求或命令移动，轮轴仍有保持作用|
|坡面长停（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/静立扰动01/静立扰动.md）|共 58 次仿真。固定轮角把 16 组配对中的全程保持从 4 组提高到 8 组。在 −2.25°、摩擦系数 0.040 时末段速度合格，位置仍偏离约 470–757 mm|需要独立位置依据。不能把轮轴不转、末段速度低当作全程不动|
|轮速观测（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/轮速观测01/轮速观测.md）|D2 右转首拍，即使事后选择最近 8 ms 最有利平滑值，SR9 和 fit1 轮速 RMSE 下界仍约 0.951、0.208 rad/s，超过 0.15 rad/s|保留 SR9 基线。0.5 ms 只是板端观测间的候选相位，无法证明电机响应时延。实机轮角存在截顶|
|双摄与陀螺（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/双摄旋转01/双摄旋转.md）|D2 后半段 238 对画面，图像速度外推与陀螺补偿的转角增量 RMSE 为 1.556° 和 0.605°。补偿后仍有 28 对超过 1°|同场后段的相对一致性。补偿不能生成新画面或续期原有图像。没有独立绝对航向依据|

实际 D 场视觉时标未达到连续通行要求。物理任务中 10 Hz 双侧合成画面假设较早侧至收齐 30 ms、服务时间缩短 20%，定位和测距依赖同一仿真环境。点检为合成面板。未取得真实环境可运行结论。长期目标仍须完成跨场验证、新运动策略训练和真实图像闭环。

## 证据和使用范围

228 个任务键、226 个不同 trace 文件。两对重复来自原版尚未启动的正常组与失联组。2756 次回执和 198 次恢复均以 0.5 ms 物理子步核验，包含 500 ms 或 2500 ms 窗口的两个端点。比较首次停稳时刻则取最近 25 个完整 20 ms 区间内的子步，左开右闭。另将左端纳入，66 个零速区间的首次确认时刻发生变化，26 个再超限区间仍全部存在。边界复查（../../../unit_tests/task_p30w_s2r_handoff/main/verify.log）和恢复校验（../../../unit_tests/task_p30w_s2r_handoff/main/restore.log）可复算。启动前首次几何检查发现 P87 第二点净空不足，先将点移到满足原规划条件的位置再冻结，见 transfer.md 和 new.log。

SQLite 的 routes 包含 228 次任务，arrivals、inspections 和 resumes 分列回执、面板、恢复。motion_sites 含全部 70 图。以 site、model、surface、rule、case 加 step 识别单步，action 在不同试次间会重复。sources 对应每张原表和路径，artifacts 保存散列，fields 可还原原始列名。独立数据库只收录四个新增目录。原始板时数据由既有 PostgreSQL 管理。

~~~sql
SELECT site, model, surface, rule, reason, photos, points, rejected_deg, pad_deg
FROM routes
WHERE "case" = 'normal' AND strict = 0
ORDER BY site, model, surface, rule;
~~~

### 用本机证据重建

依赖本机工程、原机模型、历史录制与原有模拟环境。源码和本轮测试另包留在工作树。下列命令在工作树根执行。检查 SHA256SUMS 时会读取大文件。

~~~bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
T=unit_tests/task_p30w_s2r_handoff
A="$T/main"
O=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
V="$O/视觉"
D="$V/本台图像时序01"
sha256sum --quiet -c "$T/SHA256SUMS"
"$P" -B "$A/verify_runs.py" "$V/动静切换01"
"$P" -B "$A/restore_local.py" "$O/备份"
/usr/bin/python3 -B "$A/check_view.py"
~~~

### 全身巡检复跑

另用空目录，保留原有试验。最后一步汇入全部历史布局并核查同状态分支。新图复算由 unseen 调用专用矩阵，不能用开发集矩阵验收新图。复跑时 NPZ 封装时间可能变化，逐值比较数组。双摄、长停与轮速的独立输入和命令在上述三份专项报告末尾。

~~~bash
R="$(mktemp -d)/动静切换"
"$P" -B -m s2r_handoff.routes "$V/地面留出01" "$D" "$R" 16
"$P" -B -m s2r_handoff.score "$R" "$D"
"$P" -B -m s2r_handoff.unseen "$R" "$D"
"$P" -B -m s2r_handoff.split "$R"
"$P" -B -m s2r_handoff.inspect_runs "$R"
"$P" -B "$A/verify_runs.py" "$R"
~~~

## 下次统一处理

- 需要同载荷、同平地的两场各至少 5 组起身、静立 5 秒、坐下，动作前后各留 2 秒，B 场在模型和阈值冻结后再打开。同步保留 IMU、16 轴反馈、MIT、仲裁命令和双摄，标出断流。补不截顶轮角、独立侧视与俯视位姿、地面及轮胎状态。
- 记录两路各自曝光、缓冲出队、收齐和识别交付的时标。跨光照和场地保留有标注的通道、遮挡与点检目标。
- 本机归档入口（../../p30w_archive/README.md）使用交互式 DSM 会话。当前只完成本地暂存、恢复和预检。NAS 仍待现场登录，只在项目指定的数据归档目录下新增和回读，不接受聊天凭据。
