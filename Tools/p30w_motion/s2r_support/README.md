# P30W 巡检调度和仿真验证

项目目标（项目目标.json） · 环境地图（../../../unit_tests/task_p30w_s2r_gapstudy/main/巡检地图.html） · [本轮验收](../../../unit_tests/task_p30w_s2r_support/main/验收.md) · 切换六类反馈（../../../unit_tests/task_p30w_s2r_support/main/信号对照.html） · 动力学诊断（../../../unit_tests/task_p30w_s2r_support/main/闭环复核.md）

最终目标是由 Agent 为本台 P30W-C0-HW0D3 排单、行进、到站取证、复核异常与返航。现有入口只运行本机仿真，保留混合架构和 GPTAgent 两条脚本提案路径。地图间分别初始化。现有 532 种不同布局，其中 V701 到 V732 有本轮物理复跑。V701、V707、V719、V721 仍限离线对照。可排单的 28 张图各有三个站点。所有结果都不授权实机。

## 开一组模拟工单

在本工作树根目录运行。第一条查询场地，第二条读取正常回执。第三条从 MuJoCo 重算，仿真中先完成 V702 三站，在 V703 行进时加入一次 IMU 时间异常，V704 应仍待办。

```bash
p=Tools/p30w_motion/s2r_support/replay.sh
"$p" site V702
"$p" sequence V702=pauseC V703=pauseC
"$p" dispatch "$HOME/巡检模拟-$(date +%s%N)" V702=pauseC V703=drive V704=pauseC
```

每张图每批只排一次。请核对 JSON 中的 state、results、terminal、pending 和 error。返回 0 表示模拟工单全部完成，3 表示进入复核，2 或其他非零值也可能来自校验或参数错误。工单后缀决定试验条件。

|条件|适用范围|
|---|---|
|native|复用实机双摄到达时延。首张图因图像超时进入复核|
|pauseC|假设以前摄时标为准，20 ms 内收齐双摄。横穿后静止等新图，满足条件才恢复|
|drive|在 pauseC 的前进行程中插入板端 IMU 时标异常|
|imuGap、mitGap、rxGap|开场约 8 秒分别插入 IMU 板时、MIT 板时、IMU 收包间隔异常|

## 分开复算

- `"$p" patrol "$HOME/巡检32-$(date +%s%N)" 8` 用 8 个并行任务从头计算 32 个独立场景，输出目录须为新路径。这是物理评测入口。只选择符合受理条件的场地进入业务排单。
- `"$p" audit-orders` 从存档复算 142 组派单，核对每次调用顺序、故障编号、轨迹摘要、未执行任务及调度数据库。该项使用回执。
- `"$p" check` 复算反馈替换、时序和连续四转，逐文件比较。另可用 `"$p" contact verify`、`"$p" short verify`、`"$p" torque verify`、`"$p" output verify` 分别查模拟接触、短窗、条件读数、自主读数。
- `"$p" diagnose` 复算 D12 事后挑选的四个取样点。只用于解释已知记录。正式配对仍见整段条件（../../../unit_tests/task_p30w_s2r_support/main/整段/条件.csv）。
- `"$p" verify` 校验测试日志、归档、双摄与命令摘要及数据库。`"$p" restore` 从已经检查过的第 55 层本地检查点恢复第 56、57 层，核对索引和交互页面。需要原工作树、备份对象和本机运行环境。未做空白机器恢复。
- `"$p" prior check` 重评前版 128 回合故障试验。历史项目入口见[前版说明](../s2r_gapstudy/README.md)。

## 数据位置

巡检数据库（../../../unit_tests/task_p30w_s2r_support/main/巡检.sqlite3）包含布局、旧试验和本次姿态分析。查 spt_missing 可得标定后仍未解释的更新，spt_response 可得逐轴结果。本轮调度数据库（../../../unit_tests/task_p30w_s2r_support/main/调度复核.sqlite3）另存这次复跑场地、站点照片摘要、派单及其来源。它可由复算表重建。两库以 site 和 shape 或轨迹摘要关联。本机备份目录（../../../unit_tests/task_p30w_s2r_support/main/备份目录.json）只反映已清点对象。

```sql
SELECT site, label, mode, eligible, checked, round(home_mm, 2) AS return_mm
FROM patrol ORDER BY home_mm DESC LIMIT 8;
SELECT * FROM stops ORDER BY profile;
```

每次使用本项目自带的 p30-sim2sim 环境。新的运动或识别权重需按实验组确认。原厂模拟策略和双摄到达时间假设仍有实测验证缺口。
