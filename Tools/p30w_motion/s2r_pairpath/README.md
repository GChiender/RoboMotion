# Agent 调度 P30W 巡检

项目目标（项目目标.json） · 交互巡检地图（../../../unit_tests/task_p30w_s2r_pairpath/main/巡检地图.html） · 测量与失效分析（../../../unit_tests/task_p30w_s2r_pairpath/main/双摄链路.md） · 核验结果（../../../unit_tests/task_p30w_s2r_pairpath/main/summary.json）

以本台 P30W-C0-HW0D3 为对象。Agent 规划巡检顺序，逐站提交照片、位姿及设备回执，遇到风险或证据不全时停止，完成后返航归档。项目要求至少 30 种环境，历史索引有 532 个不同几何布局。本轮用其中 32 张室内图检验时钟和故障。接入的混合架构、GPTAgent 都使用固定的离线提案。没有调用在线模型、变更权重或连接实机。

## 在当前工作树根目录运行

每条命令可独立执行。默认演示使用上一版真实时延。出现 REVIEW 会以退出码 3 结束，后续站点或任务不自动继续。

```bash
p=Tools/p30w_motion/s2r_pairpath/replay.sh
"$p" summary
"$p" verify
"$p" prior replay-queue native V702 V703
```

下面用三种假设核对任务。第一条在原相位完成两单。第二条把整组拍摄时刻相对控制周期移动 14 ms，第一张图超时，V703 保留。第三条理想化出队时间，仍有超时，只在 V701、V702、V704、V709、V718、V730 六张图运行。前两条的 20 ms 从前摄时标算起，均保留 D 场的实际处理用时。

```bash
"$p" replay-queue rx20 V702 V703
"$p" replay-queue rx20p14 V702 V703
"$p" replay-queue zeroDQ V702 V704
```

`replay-queue` 用现有记录重新渲染，核对图像、16 轴、位姿、许可、站点与返航。V701、V707、V719、V721 保留 1.40 m 横穿复核。28 张通过的场景仅供原相位演示。全相位、历史实测时延、实机放行都没有通过。输入未测组合直接拒绝。

```bash
"$p" dispatch "$HOME/P30W-offline-$(date +%s%N)" rx20 V702
"$p" check
"$p" atlas
```

- `dispatch` 从空目录重新启动模拟器，结果还须与登记试次逐项一致。首次 V702 验证时批量结果表尚未生成，返回复核。两个独立目录中的仿真输出均与原档一致，表齐备后命令通过。
- `check` 重建 70 个物理回合的评分和时间预算。`simulate 新目录 8` 从零跑全组再比较三份 CSV。`atlas` 重建并核对离线页面。滑条按历史数据重算预算，移动滑条不会改变已经运行的物理轨迹。
- `link verify` 重算跨机打点。 `cadence verify` 复核 IMU 与实机运动。 `outage verify` 检查 36 次主试验和 12 次延长试验。 `content verify` 复核连续相同画面的只读告警。详见 内容核验（../../../unit_tests/task_p30w_s2r_pairpath/content/正式/报告.md）。
- 同一段实拍原图上的 ABBA 测速保留了每轮分段时刻和判定摘要。`check` 复核以上历史测量，重新推理的耗时取决于工作站负载，不能要求逐纳秒相同。

## 用同一张任务表批量复核

环境清单（../../../unit_tests/task_p30w_s2r_pairpath/main/环境清单.csv）按厘米网格和几何摘要分别去重，含 532 个布局、123 个分类标签。当前 32 张图覆盖 8 类布局，每类 4 个变体。空值表示当前条件没有测试，0 表示未通过，1 表示通过。排单只按前一版复核名单选择，固定按编号顺序，不能按本次结果重新挑图。每张图独立初始化，不涉及环境之间的移动。

| 离线回放命令 | 首个结果 | 队列 |
|---|---|---|
| `"$p" schedule`（../../../unit_tests/task_p30w_s2r_pairpath/main/排单-native.json） | 实录时序在 140 ms 中止 | 27 单待办 |
| `"$p" schedule rx20`（../../../unit_tests/task_p30w_s2r_pairpath/main/排单-rx20.json） | 原相位通过 | 28 单，84 站 |
| `"$p" schedule rx20p14`（../../../unit_tests/task_p30w_s2r_pairpath/main/排单-rx20p14.json） | 推后 14 ms 在 278.100 s 中止 | 27 单待办 |

## 索引和本机恢复

打开 本地 SQLite（../../../unit_tests/task_p30w_s2r_pairpath/main/巡检.sqlite3）。用 `aisle_worlds` 查全量环境，`pairpath_patrol` 关联本轮与父版，`pairpath_visits` 查签收照片，`pairpath_review` 查复核项，`pairpath_fault` 查六图故障，`pairpath_capture` 查原时序及跨钟证据。路径相对完整工程的手动双向三圈训练目录。

```sql
SELECT site, profile, visits, pending_station, reason, fault_ms, quiet_ms, full_path
FROM pairpath_patrol WHERE site='V706' ORDER BY profile;
```

本机恢复凭据（../../../unit_tests/task_p30w_s2r_pairpath/main/回读.json）记录本层摘要。此次验收从本机第 51 层已核对的检查点复建第 52 和 53 层，再核对当前数据库与交互地图。`"$p" restore` 可从本地历史归档开始逐层复建，耗时较长。源码和测试（../../../unit_tests/task_p30w_s2r_pairpath/复验源码和测试.tar.gz）是增量复验包，依赖父版源码、历史记录及本机已有环境。没有把本地副本计为 NAS 备份。

## 下一次集中补齐

1. 补双摄分段打点、跨机校时和独立位姿测量。静止纹理、单摄卡帧和重复编码下复核内容告警。在未参与开发的地图复验延时、识别及返航。
2. 固定地面和载荷，独立开机两场，每场至少五组起身、静立五秒、坐下，前后各保留两秒。第二场封存至参数与门槛锁定。侧视相机校核高度、俯仰和滑移，转向补俯视。关节启动 4 ms 初筛须另有可辨识的指令边沿与驱动时间。
3. 在上述条件具备后复核运动训练、实际模型调度和失联处置。远端备份需在本机完成 NAS 登录，限定 CV 部授权目录，只追加与回读。
