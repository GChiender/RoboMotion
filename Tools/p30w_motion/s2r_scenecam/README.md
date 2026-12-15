# 让 Agent 调度本台 P30W 巡检

项目目标（项目目标.json） · 打开双摄复盘页（../../../unit_tests/task_p30w_s2r_scenecam/view/正式/双摄场景.html） · 读结果（../../../unit_tests/task_p30w_s2r_scenecam/main/双摄场景.md） · 看三组任务（../../../unit_tests/task_p30w_s2r_scenecam/main/调度.json）

本阶段验证巡检调度能否从三站取证、暂停与恢复走到返航。只用本台 P30W-C0-HW0D3 的原机 URDF、SR9 和 MuJoCo 运行离线任务。既有混合架构和 GPTAgent 用两个脚本提供任务提案，各运行 48 条。LangGraph 处理状态、许可和签收。没有调用线上模型，未向实机发指令。两组所分地图不同，不能据此对模型能力排名。

## 怎么看结果

已有 396 张几何布局，107 类，逐图代表轨迹和散列见环境索引（../../../unit_tests/task_p30w_s2r_jointpatrol/main/环境索引.csv）。历史实验使用不同版本。当前从中选取 8 类 32 图，复用上版同一组任务，增加全程前后镜头和后方横穿。93/96 条完成，15/96 条通过本轮筛查，三组同时通过的地图 0/32。合成红标、合成面板和场内虚拟定位各有明确边界。

1. 打开复盘页，选择 W101 后向，跳到后摄红标，比较 35.8 和 35.9 秒的双摄画面、已读帧和速度。单镜预告先于双摄配对，撤权发生在 35.88 秒。100 ms 关键帧间隔会跳过这个控制周期。
2. 看 W101 空场 445 秒，后摄把墙面判为无效。再看 W116 单穿，误停反复出现后进入复核。像素归因与反例（../../../unit_tests/task_p30w_s2r_scenecam/edge/正式/报告.md）给出六行检查和全列检查的差异。
3. 看 实机镜头核对（../../../unit_tests/task_p30w_s2r_scenecam/intrinsic/正式/报告.md）和连续转向复核（../../../unit_tests/task_p30w_s2r_scenecam/coast/正式/报告.md）。镜头视场有改进，外参未定。长转右后轮仍退化。保留 SR9 full 和原停车保护。

## 从工程根复跑

```bash
p=Tools/p30w_motion/s2r_scenecam/rerun.sh
"$p" fleet
"$p" inspect 单穿 W116
"$p" run 后向 W101
"$p" coverage
"$p" verify
```

run 只允许空场、单穿、后向和选定的 W101 至 W132。它在临时目录重新运行一条完整物理任务，回读对应的空场对照，核验轨迹、原图、时钟与签收。输出 reproduced 为真表示完整复现，patrol_ok 才是本条筛查结论。入口没有真实运动或部署选项。

```bash
"$p" check 24
"$p" simulate 8
"$p" intrinsic verify
"$p" coast verify
"$p" edge verify
"$p" view verify
"$p" restore
```

check 从磁盘逐帧重绘并重算 96 条评分。simulate 则从头积分并逐组比对回执，会占用更多时间和临时空间。本轮首次全量积分后独立重跑 6 条，包括 3 条失败样本。已验证全量 check。restore 在临时目录按层重建，依赖本地历史备份、上游代码、模型、p30-sim2sim 与 isaaclab 环境，以及 g++。复盘页可离线打开，无需这些依赖。

## Agent 顺序调度

```bash
"$p" queue 后向/W101 空场/W102
"$p" queue 空场/W101 空场/W102
```

队列预检所有组别与地图，逐条调用新的仿真进程。每条都要对回冻结结果、重积分成功、通过筛查并核对三站照片后才会进入下一条。第一条命令验证连续执行（../../../unit_tests/task_p30w_s2r_scenecam/main/顺序调度.json），返回码 0。第二条验证停止队列（../../../unit_tests/task_p30w_s2r_scenecam/main/暂停调度.json），空场 W101 出现误停，返回 REVIEW 和退出码 3，remaining 中的 W102 未运行。每条都是从固定起点开始的独立仿真，不串接上次终态。仅使用声明的离线输入，不下发设备动作。

## 查证据和恢复

SQLite 目录（../../../unit_tests/task_p30w_s2r_scenecam/main/巡检.sqlite3）有 29 张本层数据表和 5 个本层视图。路径相对完整工程中的 实验/P30W_仿真训练/手动双向三圈_20261212T100859Z。用 cohort、site、trace 区分同图多次执行，空场与后向使用相同 batch。只读查询示例

```sql
SELECT cohort, site, reason, qualified, unknown, restarts, path, frames_path
FROM scenecam_patrol WHERE qualified=0 ORDER BY site,cohort;
SELECT site, exposure_ms, tip_ms, seen_ms, paired_ms, cmd_zero_ms, quiet_ms
FROM scenecam_back WHERE rear_check=0;
SELECT site, cohort, station, accepted, pending, photo FROM scenecam_stations WHERE pending=1;
SELECT site, cohort, previous_complete, complete, previous_restarts, restarts
FROM scenecam_matched WHERE previous_complete<>complete;
```

测试与运行摘要（../../../unit_tests/task_p30w_s2r_scenecam/main/summary.json） · 本机恢复回执（../../../unit_tests/task_p30w_s2r_scenecam/main/回读.json） · 备份目录（../../../unit_tests/task_p30w_s2r_scenecam/main/备份目录.json） · 本层源码和测试包（../../../unit_tests/task_p30w_s2r_scenecam/复验源码和测试.tar.gz）

恢复时先核对旧 39 层，另恢复本层新增 2842 个文件，核对数据库和复盘页的哈希。源码包包含本层代码、模板、表和运行记录。原始轨迹、数据库、上游工程、环境和权重要配套保留。报告中的跨工程链接依赖本机路径。NAS 尚未回读本批，本地恢复成功不能证明在另一台主机上可以恢复。
