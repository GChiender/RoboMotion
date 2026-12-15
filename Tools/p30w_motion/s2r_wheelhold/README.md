# P30W 巡检调度与轮轴标定

项目目标（项目目标.json） · 500 张地图目录（../../../unit_tests/task_p30w_s2r_station/main/环境目录.html） · 32 张图逐站复核（../../../unit_tests/task_p30w_s2r_wheelhold/main/巡检地图.md） · 16 轴交互对照（../../../unit_tests/task_p30w_s2r_wheelhold/main/轮速保持.html） · 本轮分析（../../../unit_tests/task_p30w_s2r_wheelhold/main/轮速保持.md）

目标是让 Agent 按工单调度 P30W-C0-HW0D3，依次取证、识别异常、停车复核、返航和归档。当前只在本地 MuJoCo 中执行。保留原版 SR9 作为开发基线。新候选 C05_v100 在横移起动时序上有改善，但仍有 58/64 个轴次明确超过 ±4 ms，同图巡检从 32 张通过降到 29 张。不得据此放行真机。

## 运行一次巡检

在当前工作树执行。使用现有 p30-sim2sim 环境和本机实验目录。所有指令均不连接机器人或在线模型。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_wheelhold/replay.sh
"$p" replay-queue K601 K614
"$p" dispatch K601 K614
```

第一条先从原始仿真轨迹复核，第二条从初态逐图重新积分。按输入顺序运行 K601–K632 中不重复的图号。沿用每张图原有的混合架构或 GPTAgent 分支，用确定性脚本提供模型提案、正常模拟接点与合成画面。每次均重新验证三站许可、运动轨迹、原始图像和任务回执。两图分别使用两个分支。只在本图完整通过并且与冻结结果一致后才启动下一图。终端打印可保存的 JSON，进度写到标准错误。已冻结的历史记录不会被改写。

```bash
"$p" replay-queue K603 K614
"$p" replay-queue K615 K614
"$p" replay-queue K610 K614
```

以上三行是独立的失败测试，分别返回 REVIEW 与退出码 3，K614 留在 pending。K603、K615 在第二站提前申请，timing 给出在两份样本已知时算出的有效时段。这个字段只用于诊断。失败后不会自动重试或分别改动样本时间。K610 虽然完成行程，但前摄有 3 帧无法判读且额外重启一次。由调度器阻止下一图。可将 replay-queue 换成 dispatch 从初态重算。缺失记录或不一致同样转人工复核。

## 对照与复验

```bash
"$p" prior demo-route K601 K632
"$p" prior queue hybrid K601 K614
"$p" verify
"$p" motion 8
"$p" encoder verify
"$p" mitplant verify
"$p" check 8
"$p" simulate 8
"$p" witness audit
"$p" witness verify
```

- prior 进入[上一版](../s2r_station/README.md)。demo-route 用原版正常接点。queue 默认接点缺失，第一站拒签，预期退出码 3。
- verify 比较四组队列和记录、数据库、16 轴页面与 42 次巡检。motion 重算原厂策略、横移、转向与时序对照，encoder 检验量化与时钟，mitplant 固定实录 MIT 做换源对照。
- check 从传感器轨迹重新评分。simulate 完整重算 42 次试验，耗时较长。并行数为 1 到 16，默认 8。witness audit 从另 8 条整图运行重算独立转速判定，verify 还会重新物理积分。这项试验假定被检设备真实失驱动，仍在旋转的故障可能漏报。
- 统计单位分开。环境总数按布局坐标和栅格去重。42 次包括 32 张变速摩擦、8 张固定摩擦和 2 张原版重复对照。重跑和故障注入不增加地图总数。

## 查询和恢复

本地巡检库（../../../unit_tests/task_p30w_s2r_wheelhold/main/巡检.sqlite3） · 备份目录（../../../unit_tests/task_p30w_s2r_wheelhold/main/备份目录.sqlite3） · 回读记录（../../../unit_tests/task_p30w_s2r_wheelhold/main/回读.json） · 汇总（../../../unit_tests/task_p30w_s2r_wheelhold/main/summary.json）

```sql
SELECT site, label, provider, reason, complete, qualified, unknown, full_path, full_frames
FROM wh_patrol WHERE arm='C05_v100' AND qualified=0 ORDER BY site;
SELECT clip, arm, real_ms, wheel_ms, error_ms, real_first, sim_first, misses
FROM wh_motion ORDER BY clip, arm;
SELECT clip, channel, error_ms, lo_ms, hi_ms, screen4
FROM wh_edges WHERE arm='C05_v100' AND channel LIKE '%_joint' ORDER BY clip, channel;
```

wh_gate 可按 arm、site 关联逐站证据。wh_turn、wh_mit、wh_quant、wh_interlock 分别提供转向、换源、量化与独立转速试验。station_worlds 保留完整几何索引。数据库里的文件路径相对于本机完整检出的 实验/P30W_仿真训练/手动双向三圈_20261212T100859Z。新增证据子目录为 视觉/轮速保持01。来源摘要与原始步数另存，本机完整输入路径清单留在试验工作树。

```bash
sha256sum --quiet -c unit_tests/task_p30w_s2r_wheelhold/SHA256SUMS
"$p" restore
```

restore 在临时目录从本地备份链复建，要求历史层、原始依赖、源码和仿真环境可访问。当前恢复验收从已核对的第 44 层检查点开始，重建第 45、46 层，检查数据库和页面字节摘要。源码测试包只含本轮增量、测试、日志和小型结果。完整原始轨迹、相机和旧版依赖需另保留。远端备份仍待 NAS 本机认证后在授权目录新增并回读。

## 下次统一补充

两场同地同载荷，各至少 5 组起身、静立 5 秒、坐下，动作前后各留 2 秒。第二场在模型与阈值冻结后再打开。侧视标尺、轮载或触地、外部位姿、镜头同步和真实设备接点是独立验收依据。转向再补俯视。实际模型服务调用、故障恢复与真机验证需另行安排。
