# 用 Agent 调度 P30W 巡检

项目目标（项目目标.json） · 四张新图与恢复时间（../../../unit_tests/task_p30w_s2r_earlystop/view/正式/新图巡检.html） · 逐站面板与历史制动（../../../unit_tests/task_p30w_s2r_earlystop/view/正式/面板复核.html） · 实验报告（../../../unit_tests/task_p30w_s2r_earlystop/main/预警撤权.md） · 完整结果（../../../unit_tests/task_p30w_s2r_earlystop/main/summary.json）

由 Agent 选择路线、依次完成三个检查站、核对每步回执并返航，遇到异常先停车并复核。本阶段使用本台 P30W-C0-HW0D3 的原机 URDF、SR9、MuJoCo 和 LangGraph，只运行离线仿真。GPTAgent 与混合架构的提案由脚本提供，无在线调用，无真机控制。实验分支维持 REVIEW。

**32 张标准图的 96 条任务全部通过，签收 3243/3243。** 新图 32 条动态任务原先全部未通过。增加半秒净空观察后，单穿通过 6/8，折返 0/8。停车、路口和面板策略分别测试，尚未合并验收。当前不能据此自动部署。

## 从一条巡检开始

在本机 RoboDog 工作树的终端执行。默认读取结果。standard 与 run 会在临时目录从头仿真一条，随后核对轨迹、图像和回执。每条任务只接受冻结的站点和条件。最后一行 JSON 中 reproduced 表示与历史证据一致，screen 表示任务筛查结果，authorized 始终为 false。异常灯按签收是否正确单独评价。

```bash
r=$HOME/Workspace/RoboDog/Tools/p30w_motion/s2r_earlystop/rerun.sh
"$r" fleet
"$r" standard U808 clear
"$r" inspect 新图 V909
"$r" run 净空 V909 once_early_forecast
"$r" run 新图 V909 return_early_direct
"$r" run 面板 V905 guard_falsegreen
```

| 入口 | 可用条件 |
|---|---|
| standard | U801 至 U832，clear、left 或 right，对应空场或横穿目标来向 |
| run 原段、run 短段 | V901 至 V908，early_forecast、late_forecast 或 clear_forecast |
| run 突现 | U801、U826、U812、U825，forecast900 或 forecast1800 |
| run 新图、run 净空 | V909 至 V912，先 inspect 查看该图的单穿、折返、空场和时机 |
| run 面板 | V901、V905，先 inspect 查看 20 种组合，guard_stuck 是显示仍为正常时误签的反例 |

## 如何读结果

- 标准图用首拍陀螺选择停车过渡。64 条有动态目标的标准任务未实际入区。96 条中仍有 43 条余转峰值高于固定 12 拍。停车对照（../../../unit_tests/task_p30w_s2r_earlystop/split/正式/报告.md）与32 图汇总（../../../unit_tests/task_p30w_s2r_earlystop/split/正式/逐图.csv）列出各组结果。
- 原段与短段各有 13/16 个动态用例实际入区。V901 至 V903 早段按计划边界检查。首次暂停可能来自本地合成 RGB 联锁，local_hold_ms 与深度 near_ms 是不同信号。新图两种预警模式 16 对轨迹一致。新图和净空组 48 条动态任务均由 RGB 先触发暂停，比宽视场深度报警早 80 至 180 ms。净空单穿早段 4 条暂停前已经静止，晚段 4 条覆盖运动中停车。6/8 的改善仅支持净空观察的作用。同图已用于开发，下一次要换未见地图。
- 152 次任务中合成双路 RGB 每路 10 Hz，只覆盖前 20 秒或提前结束。127 条未覆盖全程。路口深度以 50 ms 周期覆盖轨迹，站点图单列。STOP、ALERT 与 REVIEW 表示图内事件，外部报警送达和人工处置未经验证。故障画面仍显示正常时 2 次误签，需要独立设备读数。
- 实机历史 8 次制动（../../../unit_tests/task_p30w_s2r_earlystop/turn/正式/陀螺.csv）中，+100 ms 用板端已收到的三轴陀螺做一次校正，400 ms 绝对转角误差有 6 次改善。CL3 和 CR2 分别增大 0.054° 与 0.147°。尚未证明这项修正能用于新场次、不同速度或巡检闭环。

## 索引、验证与恢复

本地 SQLite 索引（../../../unit_tests/task_p30w_s2r_earlystop/main/巡检.sqlite3）覆盖 364 张布局。可只读执行以下查询。阶段、适用范围和未通过原因必须一起保留。

```sql
SELECT site, family, label, split_reason, split_peak_deg
FROM earlystop_parking WHERE kind = 'avoid_left' ORDER BY site;
SELECT cohort, site, batch, reason, graph_span_ms, local_span_ms, passed, graph8
FROM earlystop_patrol WHERE site = 'V909' ORDER BY cohort, batch;
SELECT site, batch, station, truth, vote, photo FROM earlystop_stations
WHERE alarm_signed = 1 OR normal_blocked = 1;
```

`"$r" check 7` 从已存轨迹重算 152 条任务，`"$r" simulate 8` 从头积分同一组后重算。`"$r" split verify` 复算 96 条标准任务对照。`"$r" verify` 核查本地轨迹、计时和索引。`"$r" restore` 从备份逐层恢复 38 棵实验目录并比对数据库，`"$r" pages` 从本批备份重建两个复盘页，`"$r" routes` 和 `"$r" view verify` 做离线浏览器核查。

本地恢复记录（../../../unit_tests/task_p30w_s2r_earlystop/main/回读.json） · 两页回读（../../../unit_tests/task_p30w_s2r_earlystop/main/复盘回读.json） · 备份批次（../../../unit_tests/task_p30w_s2r_earlystop/main/备份目录.json） · 本层源码和测试（../../../unit_tests/task_p30w_s2r_earlystop/复验源码和测试.tar.gz）。复验依赖本机 p30-sim2sim 环境及历史模型和数据，源码包不含大体积轨迹、历史代码、模型权重或数据库。NAS 旧回执仅覆盖 12 月 10 日的 1061 个文件。本轮本机备份尚未上传，须在本机登录并核对授权目录后只追加和回读。
