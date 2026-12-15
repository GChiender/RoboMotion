# P30W 的 Agent 巡检对照

项目总目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md） · 当前机器可读目标（项目目标.json） · 打开交互页（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_corridor/main/视场巡检.html） · 70 种布局清单（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_drift/main/full/环境复核.csv） · [上轮基准](../s2r_drift/README.md)

目标是在授权区域内按任务到达三站、识别与签收证据、异常挂起、正常返航并归档。P30W-C0-HW0D3 只进行离线试验。LangGraph 混合架构使用脚本建议和模拟时钟，本轮没有调用在线 GPT、切换实机设置或向机器发送动作。

## 这次改动带来的收益和代价

从已有布局按占用几何去重得到 70 种，超过至少 30 种的目标。全部是简化场景，已经用于开发。保留相同的 −2.25° 坡面、摩擦带、行人脚本、物理检查和验收门限，只改变停车滑移检查所用的虚拟双向深度观察方向。导航、到点、恢复定位保持原样。每站通过位置、朝向、连续停稳和合成面板识别复核，并返回起点，才计为完整巡检。原始方案（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_corridor/main/plan.md）及路线审核（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/视场巡检01/视场巡检.md）可复核。

| 模型和范围 | 0° 完成 | 45° 完成 | 用途 |
|---|---:|---:|---|
| SR9 全部 70 图 | 58/70（82.9%） | 63/70（90.0%） | 同条件主对照 |
| fit1 限 P24、25、47、66 | 0/4 | 4/4 | 复核原预热失败，未增加场景数 |

新增完成 P24、25、33、36、47、66，失去 P42。共 74 对、148 次任务，87 条不同的全身状态序列。复核 2,810 条步骤回执和 140 次恢复。407 张模拟面板照片中 401 张签收，6 张保留未签收状态。配对结果（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/视场巡检01/路线审核/配对.csv）和点检记录（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/视场巡检01/路线审核/点检.csv）分别保留结局与证据。41 次任务超过同场 293.48 秒静止 IMU 噪声的长度并循环使用。双侧合成画面 10 Hz、相差 4 ms、收齐 30 ms，处理耗时按原来的 80% 假设。现有实机双路 RGB 的时序和深度能力仍待验证。

| 斜向未完成布局 | 原因 | 下轮复验 |
|---|---|---|
| P42 | 真位移 29.67 mm。斜向估计加余量后上界 51.39 mm，超过 50 mm。原视场上界 38.10 mm | 固定两帧重投影（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/视场巡检01/成像对照.csv）另测 32 组噪声，斜向 14 组触发，原方向 0 组。优先改善几何约束 |
| P04、P19 | 航向回摆、停车位移超限 | 核对接触状态、姿态和轮轴积分，保留保护 |
| P31、46、69 | 到位复核失败 | 分开检查终点位置、朝向和停稳余量 |
| P11 | 可用图像时序耗尽 | 需要更长的连续记录，禁止补帧计为通过 |

## 动力学和异常处置

- 接触与轮载（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/接触载荷01/接触载荷.md）沿用原机 URDF 与原厂 ONNX，330 窗历史开发与复算。静立外参候选使 D2 全轮 20 ms 轮速 RMSE 从 0.337 降至 0.269 rad/s，100 ms 却从 0.706 升至 0.721，且 CR1 首拍变差。保留 fit1 基准和 SR9 对照。需要分离安装误差与地面倾角，尚未达到 0.15 rad/s 的初筛目标。
- 轮速积分（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/视场巡检01/增量审核/任务.csv）两种方法均为 7/10，改善 P19 但丢失 P38。途中低摩擦（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/视场巡检01/途中横穿/复核.csv）共 16 次，60–100 ms 内全部挂起且未重启，仍全部滑出 80 mm。告警时间与停车距离分开验收。
- 时变倾角（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/时变偏差01/时变偏差.md）在 +Y 向 6 秒斜坡偏差 0°、0.12°、0.125° 下，误警依次为 0、2、4 次，每组 312 例。只能解释为复用噪声的压力测试。靠站再超限（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/航向再超限01/航向再超限.md）局部减速消除 P84 一处 14 拍超限，全局使用引入两处新问题，暂不采用。

## 本机复验

在本工作树根目录执行。第一条 Python 命令把本轮四个目录恢复至临时目录，核对哈希并重建数据库和交互页。后面的命令在新目录按原方案重跑主对照和轮速试验，依赖本机原项目、已有数据、模型及环境。时变倾角的独立测试用 isaaclab 环境中的 SciPy。命令不访问实机或 NAS。

~~~bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
O="$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z"
A=unit_tests/task_p30w_s2r_corridor/main
H="$O/视觉/动静切换01"
D="$O/视觉/本台图像时序01"
B="$O/视觉/独立滑移01"
I="$O/备份/全场母源.npz"
R=$(mktemp -d)
echo "$R"
"$P" -B "$A/restore_local.py" "$O/备份"
"$P" -B -m s2r_corridor.routes "$I" "$H" "$D" "$B" "$R/双向对照" 18
"$P" -B -m s2r_corridor.score "$R/双向对照" "$H" "$D" "$R/路线审核"
"$P" -B -m s2r_corridor.projection "$R" "$H" "$R/成像对照.csv"
"$P" -B -m s2r_corridor.increment "$I" "$R/轮速积分"
"$P" -B -m s2r_corridor.ablation "$I" "$H" "$D" "$B" "$R/轮速对照"
"$P" -B -m s2r_corridor.compare "$R/轮速对照" "$H" "$D" "$R/双向对照" "$R/增量审核"
"$P" -B -m s2r_corridor.late "$I" "$H" "$D" "$B" "$R/途中横穿"
~~~

单元回归（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_corridor/main/summary.json）共 66 组 940 项，含本轮 46 项。单元结果与巡检成功率分开。可在本轮 SQLite（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_corridor/main/本轮.sqlite3）查询 sites 与 unsigned，或按索引关联（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_corridor/main/related.log）查原始文件。PostgreSQL 回读（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_corridor/main/postgres.log）核对原采集表。恢复记录（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_corridor/main/restore.log）覆盖新增 3,093 个文件，重建 SQLite 和 HTML 字节一致。本地备份回执（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份/仿真增量/f807783dcf8bab8fba424feb26b984cecb9c19bbb03aacc4e7d13e59f0d85e98/本地只增回读.json）覆盖仿真版 30,864 个源文件、20,300 个唯一对象。NAS 尚未上传或回读。

下次集中处理两场各至少五组同地同载起身、静立 5 秒、坐下，前后各 2 秒。第二场封存至参数固定。同步独立侧视、转向俯视、地速和触地参照、未截顶轮角与真实曝光时标。独立实测、真实视觉闭环、联网模型和受控验证均未通过。NAS 需在本机已有有效 DSM 会话后，仅在指定目录新增并回读。

