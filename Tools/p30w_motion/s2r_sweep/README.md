# P30W 巡检的调度、仿真与复盘

项目目标（项目目标.json）是让 Agent 安排本台 P30W-C0-HW0D3 巡检，按顺序到达三站，验证照片与位置，遇阻或失联停止，返航并保留可核查记录。当前为离线仿真。使用 LangGraph 和两种脚本化提案，真实云端 Agent、实机执行和自动蹲下均未启用。一次回执不合格，整张路线保留复核。

## 查看环境和任务

- 288 图布局目录（../../../unit_tests/task_p30w_s2r_sweep/atlas/巡检布局.html）可搜索行业、编号和场景。共 107 个已有类别。32 张新增图各有原带和宽带两套计划，另 256 张保留静态地图。规划图不含实际运动结果。
- 256 次三站任务复盘（../../../unit_tests/task_p30w_s2r_sweep/view/巡检复盘.html）查看新增布局的仿真结果。机身轨迹来自积分，横穿目标及相机观测均为仿真。
- 实机对照和巡检结果（../../../unit_tests/task_p30w_s2r_sweep/main/真实对照与转向.md）按固定线与临时突现分列。只有入区事件才能检查入区前是否停稳。另见初态与接触（../../../unit_tests/task_p30w_s2r_sweep/seeded/正式/初态与自由积分.md）、时钟（../../../unit_tests/task_p30w_s2r_sweep/clock/正式/切换时钟与轨迹.md）及双摄复测（../../../unit_tests/task_p30w_s2r_sweep/eyes/正式/结论.md）。
- 逐图调度结论（../../../unit_tests/task_p30w_s2r_sweep/main/汇总/路线.csv）由 7 项完整证据决定。默认只读，不从未来轨迹选择本次速度或方向。原带空场单独对照，不作为绕过检查的候选。

## 本轮定量检查

任务共 256 次，184 次通过单次检查，246 次完整返回，点检签收 766/768。固定通道两速两向通过 122/128。64 次首段突现时，目标首次出现在预警区内，撤销许可迟于入区 20–99 ms。第二次入区时已停稳。没有一个布局同时通过全部 7 项。真实识别与仿真感知另行评价。

10 次到点复核（../../../unit_tests/task_p30w_s2r_sweep/main/到点复核.csv）的距离余量都大于 28 mm。全部是航向估计加不确定度后超过 5°，超出 0.018° 至 0.690°。按仿真机身实际航向，指令归零时偏差 0.645° 至 1.272°，到点检查时 4.677° 至 5.383°。S620 的第 25 步七次都未通过。先查回零后的余转与轮速，不提高容限。两类失败在 S620 有两项重叠。使用 margins 命令可从轨迹和原始回执再算一次。

## 离线复验

在工作树根目录执行。dispatch 的三个数依次是地图中的起点 x、y 米和相对 +X 的朝向度数。仅核对提案和归档证据，未向任何设备或服务发请求。返回 3 表示需复核，未知点位与缺回执也拒绝。

```bash
r=Tools/p30w_motion/s2r_sweep/rerun.sh
"$r" list
"$r" routes
"$r" dispatch S601 1.8 5.6 0
"$r" check 8
"$r" margins
"$r" view
"$r" repeat 3
"$r" seeded
"$r" clock
"$r" eyes
"$r" envelope
"$r" atlas
```

check 用原始 256 条轨迹重算各时刻的安全判断、签收、站点和汇总。repeat 对 6 个历史转向片段重算 30 次指令重放。simulate 会在临时目录重新做 256 次完整仿真，耗时较长。之前完成的 165 组回归可用 bash unit_tests/task_p30w_s2r_sweep/main/regression.sh 运行，复盘页附带独立检查。

## 恢复和检索

主库（../../../unit_tests/task_p30w_s2r_sweep/main/巡检.sqlite3）是只读分析快照。sweep_worlds 按 site 检索全部环境，sweep_runs、sweep_cases、sweep_routes 分别保存当前批次的轨迹、调度回执和整图判定。sweep_forced、sweep_seeded 对应历史实机驱动实验。sweep_joints 和 sweep_window 记录分轴误差。按以下查询比较两套计划。仿真数据源路径相对实验根目录。驱动试验中记录脚本摘要和对照组名称的配置 JSON 只保存在本地复验包。

```sql
SELECT plan,phase,COUNT(*) AS n,SUM(strict) AS returned,SUM(chosen) AS passed
FROM sweep_runs GROUP BY plan,phase ORDER BY plan,phase
```

运行 "$r" restore 会在独立临时目录从本地只增对象和历史清单重建索引并对比 SHA-256，完成后释放临时目录。恢复回执（../../../unit_tests/task_p30w_s2r_sweep/main/回读.json）与本地备份目录（../../../unit_tests/task_p30w_s2r_sweep/main/备份目录.json）分列。复验还依赖本机历史代码、原始采集目录、模型与 Python 环境。增量源码与测试（../../../unit_tests/task_p30w_s2r_sweep/复验源码和测试.tar.gz）包含这轮代码、图表和测试，需配合前版和对象库使用。NAS 未取远端回执，禁止覆盖或删除。

## 下一轮

保留策略反馈，按轮地接触和机身初态分开做短时预测与完整自由积分。对突现目标，先检查进入预警区时刻相对最早观测的余量。首次可见已在区内的场景需要更早覆盖或静止等候。不得用横穿时间表驱动控制器。继续使用不同布局和完整独立场次做判断，维持原有时效与停车标准。
