# P30W 巡检调度与时间异常复核

项目目标（项目目标.json） · 交互地图（../../../unit_tests/task_p30w_s2r_gapstudy/main/巡检地图.html） · 复核报告（../../../unit_tests/task_p30w_s2r_gapstudy/main/项目复核.md） · 三单执行结果（../../../unit_tests/task_p30w_s2r_gapstudy/main/整单.json）

目标是让 Agent 根据巡检任务安排这台 P30W-C0-HW0D3 依次行进、到站取证、复核异常与返回。现阶段只在本地 MuJoCo 中运行。地图可切换到全部 532 张、复测 32 张和静止后再次超限的 3 张。选择 V730 查看首次停止与末次超限的差异，V721 查看本次前进中最大余移。页面完全离线。

## 从本工作树根目录启动

```bash
p=Tools/p30w_motion/s2r_gapstudy/replay.sh
"$p" site V730
"$p" sequence V702=pauseC V703=drive V704=pauseC
"$p" dispatch "$HOME/巡检模拟-$(date +%s%N)" V702=pauseC V703=drive V704=pauseC
```

site 读本地索引。sequence 调用已核验回执，dispatch 在新目录从物理引擎启动，另外检查回执能否重现。三单实跑时，第一张图完成三个站点，第二张图在 30.76 s 发生注入的 IMU 时间异常，代理停止后续工单，第三张图待办。地图间独立初始化。V7 组沿用前版可排单名单，已经复核保留的 V701、V707、V719、V721 不可通过本入口排单。它们仅参与离线故障矩阵。每张图最多一单。返回 0 表示所有模拟任务完成，3 表示进入复核，2 表示执行链错误，参数不合法或校验错误可直接以非零状态退出。先检查 JSON 中的 state、error、pending 和 terminal。

|条件|用途|
|---|---|
|native|历史双摄时延，默认状态下首单开场复核|
|pauseC|假设双摄在前摄标时后 20 ms 内收齐。上版静止后等新画面的正常回归|
|drive|近似直行时，按 D1 第一对 IMU 板时异常撤销权限|
|imuGap / mitGap / rxGap|8 秒附近分别放置 IMU 板时、MIT 板时、IMU 收包间隔|

`"$p" schedule native` 检查原始时延条件，`"$p" schedule pauseC` 复核 28 张模拟地图，`"$p" schedule drive` 检查前进时异常。正常结果复用已封存的上版。所有故障任务只控制模拟器。两条 LangGraph 路径使用脚本提案，未接入在线模型。不能用假定到达时间或单次静止结果批准真机运动。

## 复算和恢复

- `"$p" check` 按证据重评 128 回合和 532 张图的几何。用 `"$p" simulate "$HOME/巡检全批-$(date +%s%N)" 8` 从头重跑 128 回合，目录必须不存在。前进组重用现有仿真对照的速度窗口。
- `"$p" clock verify` 核对原包，`"$p" motion verify` 和 `"$p" isolate verify` 复算腿轮分组，`"$p" real verify` 读取历史双摄核验重编码。参考分组替换（../../../unit_tests/task_p30w_s2r_gapstudy/isolate/正式/报告.md）与成像限制（../../../unit_tests/task_p30w_s2r_gapstudy/real/正式/报告.md）。
- `"$p" verify` 校验测试日志、轨迹与回执、SQLite 索引和备份目录，`"$p" atlas` 重建并比对地图。工作树内另可执行 `sha256sum --quiet -c unit_tests/task_p30w_s2r_gapstudy/SHA256SUMS`。
- `"$p" restore` 在临时区从先前核验过的第 54 层检查点恢复第 55 和 56 层，核对索引摘要与页面。依赖原始备份对象、历史工作树、仿真环境、策略文件及采集原件。未做空白机器恢复。源代码和测试压缩包保存在本任务目录，不在设备上。
- 巡检.sqlite3（../../../unit_tests/task_p30w_s2r_gapstudy/main/巡检.sqlite3） 中 gap_layouts 记录全部环境，gap_stop、gap_recurrence、gap_provenance 分别查本轮工单、停稳后再动和原始时序，gap_legs、gap_axes、gap_packets、gap_vision 查分支与实录。历史任务与本轮场景总数不可相加。本机清单（../../../unit_tests/task_p30w_s2r_gapstudy/main/备份目录.json）与恢复证明（../../../unit_tests/task_p30w_s2r_gapstudy/main/回读.json）只覆盖本机。NAS 远端未验证。

```sql
SELECT site, label, zero_ms, quiet_ms, round(travel_mm, 2) AS peak_mm
FROM gap_recurrence ORDER BY quiet_ms DESC;
```
