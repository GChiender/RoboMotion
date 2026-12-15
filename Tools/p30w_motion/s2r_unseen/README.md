# P30W 新地图巡检与实机转向复验

打开交互地图（../../../unit_tests/task_p30w_s2r_unseen/main/陌生地图.html） · 实验结论（../../../unit_tests/task_p30w_s2r_unseen/main/陌生地图.md） · 自由预测（../../../unit_tests/task_p30w_s2r_unseen/cadence/正式/报告.md） · 本轮目标（项目目标.json） · [上一版](../s2r_still/README.md)

目标是由 Agent 调度本台 P30W-C0-HW0D3 执行巡检。当前只支持本机离线仿真，使用原机 URDF、SR9、MuJoCo、脚本提案与本地 LangGraph。命令不能向机器狗发动作。没有运行在线模型、替换模型权重或修改真机配置。

## 先看结果

在交互地图选择 Z401 至 Z432，切换空场、前方横穿或后向预警。时间轴只驱动冻结方案轨迹，紫色虚线是 Z426 失败后追加的东廊试验。每 0.5 秒取一个积分位置，保留起终点。逐拍数据见数据库指向的 trace.npz 文件。

- 32 张新图的 96 次冻结试验严格通过 93 次，31 张图三项全过。Z426 在第 2 站后均等待超时。对照三次从初始位置重跑，柜体不变，东侧绕行均完成。未证明从超时状态自主重新出发。
- 新图含 8 类中央布局、每类 4 种东侧通道。与先前 396 张图（../../../unit_tests/task_p30w_s2r_lighting/main/巡检环境.html）合并共 428 张不同地图、115 个类别。不同版本的结果分开统计。
- 相位分解（../../../unit_tests/task_p30w_s2r_unseen/phase/正式/报告.md）、双摄对齐（../../../unit_tests/task_p30w_s2r_unseen/optic/正式/报告.md）、MIT 输入对照（../../../unit_tests/task_p30w_s2r_unseen/clock/正式/报告.md）与策略调用节拍（../../../unit_tests/task_p30w_s2r_unseen/cadence/正式/报告.md）使用历史开发段。只改调用节拍能够改善 D12 的部分指标，但在第二次右转与 C184 中仍有退化。当前保留 SR9。

## 调度程序

在当前工作树使用本机已有的 p30-sim2sim 和 isaaclab 环境。前四条查看命令读取本地记录。run 和 queue 都会从头运行物理仿真并核对签收。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_unseen/rerun.sh
"$p" summary
"$p" fleet
"$p" inspect 空场/Z426
"$p" verify
"$p" run 后向/Z432
"$p" queue 单穿/Z431 后向/Z432
```

queue 仅支持互不重复的已登记仿真。先验证整个队列，再按顺序运行。成功时状态为 COMPLETED 并返回 0。用下面的反例检查是否停止调度。第一条应转 REVIEW 并返回 3，第二条应保留在 remaining。东廊方案只用于探索性对照，不能替代失败记录。

```bash
"$p" queue 空场/Z426 单穿/Z431
```

## 离线重算

```bash
"$p" coverage 8
"$p" check 16
"$p" simulate 12
"$p" phase verify
"$p" optic verify
"$p" clock verify
"$p" cadence verify
u=unit_tests/task_p30w_s2r_unseen
bash "$u/main/regression.sh" current
sha256sum --quiet -c "$u/SHA256SUMS"
```

coverage 重建新图并与历史指纹库比较。check 从已存记录重新绘制画面、还原各拍腿部目标和停车、重验 96 次冻结试验及 3 次补测。simulate 使用临时目录全量重新积分，须有原始数据、上游仿真工程、同版本求解器、模型与工具链。日常检查可以只用 verify 和指定的单条 run。完整检查结果见验证汇总（../../../unit_tests/task_p30w_s2r_unseen/main/summary.json）。

## 数据与恢复

本地巡检库（../../../unit_tests/task_p30w_s2r_unseen/main/巡检.sqlite3） · 地图指纹（../../../unit_tests/task_p30w_s2r_unseen/main/试验/核验/布局.csv） · 冻结任务（../../../unit_tests/task_p30w_s2r_unseen/main/试验/核验/路径.csv） · 另列补测（../../../unit_tests/task_p30w_s2r_unseen/main/试验/核验/补测.csv） · 本地备份目录（../../../unit_tests/task_p30w_s2r_unseen/main/备份目录.json） · 恢复回执（../../../unit_tests/task_p30w_s2r_unseen/main/回读.json） · 复验源码与测试（../../../unit_tests/task_p30w_s2r_unseen/复验源码和测试.tar.gz）

用 SQLite 只读方式查询。unseen_worlds 合并历次地图，unseen_fleet 只统计本轮冻结任务，unseen_patrol 和 unseen_stations 用 variant 区分试验与东廊。利用 source 或 path 定位原始记录。unseen_axes 含使用实机 MIT 的干预，unseen_rate_axes 才是只给上层指令的节拍试验。

```sql
SELECT COUNT(*), COUNT(DISTINCT family) FROM unseen_worlds;
SELECT site, label, passed, bad FROM unseen_fleet WHERE passed < 3;
SELECT variant, cohort, qualified, reason, path FROM unseen_patrol WHERE site='Z426' ORDER BY variant, cohort;
SELECT sequence, arm, rmse FROM unseen_rate_axes WHERE axis='RR_foot_joint' ORDER BY sequence, arm;
```

完整工程根目录下运行 `Tools/robodog_lab/lab find '陌生地图01' --limit 3`。实验目录是 `实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/陌生地图01`。本层新增 3,047 个路径。调用 `"$p" restore` 可从本地备份在临时目录中逐层重建并核对数据库与页面，不改写原件。43 层恢复 148,499 个路径，重建 26 个页面。本轮源码包包含代码、报告、哈希及测试，需另保留语料、上游程序、原始实录、权重与仿真备份对象。

当前未上传 NAS。待本机交互认证后，只在授权的数据归档目录及子目录新增和回读。实测仍需不同场次各至少 5 组、外部位姿和轮载、镜头外参与板端时标，保留第二场至预设模型与标准冻结。
