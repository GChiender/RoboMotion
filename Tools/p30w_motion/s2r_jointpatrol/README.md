# 用 Agent 离线调度 P30W 巡检

打开 32 图交互复盘（../../../unit_tests/task_p30w_s2r_jointpatrol/view/正式/联合巡检.html） · 项目目标（项目目标.json） · 结果与边界（../../../unit_tests/task_p30w_s2r_jointpatrol/main/联合巡检.md） · 396 图环境索引（../../../unit_tests/task_p30w_s2r_jointpatrol/main/环境索引.csv） · 自动核验记录（../../../unit_tests/task_p30w_s2r_jointpatrol/main/summary.json）

Agent 选择路线，依次到三处工位拍照、核实每次签收并返航。遇到异常，撤销速度授权，停车和转人工复核。使用本台 P30W-C0-HW0D3 原机 URDF，在 MuJoCo 中以 SR9 和 LangGraph 运行。混合架构和 GPTAgent 由本地脚本提供提案，没有在线模型、外部告警、实机连接或控制。现场部署保持 REVIEW。

本版组合在 32 张新图完成 32 次空场、30 次单穿。32 次折返均暂停超时，8 次面板异常中 6 次正确拒签，2 次故障绿灯误签。新图来自 8 类工位。396 图来自 107 类历史标签，跨多个版本，每图按路径排序选一条有原始文件和哈希的示例，保留失败。不同布局没有自动代表不同物理材质或真实设备。

## 本机复验

在当前工作树运行。最先查看 W107 的三种任务、W105 的单穿拒签和 W109 的故障误签。复盘页显示仿真位置、暂停时刻和面板证据，不含实机录像。

```bash
r=$HOME/Workspace/RoboDog/Tools/p30w_motion/s2r_jointpatrol/rerun.sh
"$r" fleet
"$r" inspect 新图 W107
"$r" run 新图 W107 guard_once_late_forecast
"$r" run 新图 W105 guard_once_late_forecast
"$r" run 新图 W112 guard_return_late_forecast
"$r" run 面板 W109 guard_test_stuck
```

|入口|行为|
|---|---|
|`fleet`、`inspect 组名 图号`|验证冻结设计和回执摘要，查询已有结果|
|`run 组名 图号 批次`|在临时目录重新积分一个已登记任务，核对轨迹、回执、图像和评分|
|`coverage`|逐一核验 396 张布局的代表轨迹 SHA256|
|`verify`|核查 174 条轨迹、输入、复跑结果、页面和数据库，依赖当前本机证据|
|`check 8`|8 进程从原始轨迹重算全部评分并与封存表逐文件比较|
|`simulate 8`|从头重做八组物理模拟，再重算评分，耗时较长，依赖冻结的开发记录与模型|
|`view verify`、`frames verify`|重建交互页并核实 5 种屏宽，复查合成画面时钟与像素|
|`turn verify`、`optic verify`|重算本机历史转向、双摄和 IMU 对照|
|`arrival verify`、`terminal verify`|复查首站横差、末段停稳与拒签原因|
|`restore`|从本机只追加备份恢复到临时目录，逐层重建数据库并校验页面，需足够临时磁盘|
|`prior`|转到上一版预警撤权实验，不能混用两个版本的成绩|

新图 W101 至 W132 各有 `guard_empty_clear_forecast`、`guard_once_late_forecast`、`guard_return_late_forecast`。其他可用组合见 旧图（../../../unit_tests/task_p30w_s2r_jointpatrol/main/核验/旧图.csv） 与 面板（../../../unit_tests/task_p30w_s2r_jointpatrol/main/核验/面板.csv）。命令只接受已冻结的组合，无任意目的地或设备接口。

输出末行 JSON 的 `reproduced` 表示记录一致。即使重现误签也会为真。`outcome` 记录状态机的实际结束状态，`screen` 为原筛查结果，`patrol_ok` 还要求三个站点正确签收、调度及预警计时合格、实际入区时五层停车合格。`authorized` 恒为假，`full_rgb_archive` 仅指曝光时隙归档完整。20 秒后前后摄都是固定背景，无法验证真实环境视觉。故障真值只用于事后评分。

## 数据与恢复

巡检数据库（../../../unit_tests/task_p30w_s2r_jointpatrol/main/巡检.sqlite3）用 SQLite 只读打开。下列查询可定位三种常见失败，`path` 与 `photo` 基于本台设备的实验根目录（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z）。

```sql
SELECT site, batch, reason, signed, steps, graph_span_ms, local_span_ms, path
FROM jointpatrol_patrol WHERE cohort='new' AND complete=0 ORDER BY site, batch;
SELECT cohort, site, station, truth, vote, accepted, photo
FROM jointpatrol_stations WHERE alarm_signed=1 OR pending=1;
SELECT site, batch, saved_pairs, pending, observed, post20_nonbg, archive
FROM jointpatrol_video WHERE site='W105';
```

恢复回执（../../../unit_tests/task_p30w_s2r_jointpatrol/main/回读.json） · 备份清单（../../../unit_tests/task_p30w_s2r_jointpatrol/main/备份目录.json） · 本版源码与测试包（../../../unit_tests/task_p30w_s2r_jointpatrol/复验源码和测试.tar.gz）

本地 39 棵实验树分两阶段恢复。上版 38 棵恢复到临时目录，保留已验证的 SQLite，再恢复本层 4,990 个路径，重建库与页面。累计 134,015 个文件、3,220,098 行来源数据。源码包带本层代码、HTML 模板、证据表和运行记录，不含原始大轨迹、数据库、上游源码、权重、环境。复验依赖现有工作树、p30-sim2sim 与 isaaclab 环境。NAS 的历史回执覆盖 12 月 10 日的 1,061 个文件，本批仍仅有本机副本，未在 NAS 上验证。
