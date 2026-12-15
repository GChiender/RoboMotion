# 到站后等候与巡检签收

项目目标（项目目标.json） · 逐站时间线和 K610 画面（../../../unit_tests/task_p30w_s2r_waitstation/main/到站等候.html） · 对照报告（../../../unit_tests/task_p30w_s2r_waitstation/main/到站等候.md） · 500 张环境地图（../../../unit_tests/task_p30w_s2r_station/main/环境目录.html） · [上一版](../s2r_wheelhold/README.md)

目标为 Agent 按工单调度本台 P30W-C0-HW0D3，巡检三个站点，核验设备状态，处理异常并返航。当前所有任务均为离线仿真。混合架构与 GPTAgent 由脚本提供提案，使用已有的 LangGraph、原机 URDF 和原厂策略，未接模型服务或真机。C05_v100 是本轮动力学压力测试候选，SR9 仍是开发基线。

## 首次运行

在当前工作树执行。继承本机的 p30-sim2sim 环境、工程依赖和实验目录。第一条任务从存档重放，第二条从初态重新积分，按顺序巡检两张图。两条均会核对双摄、位置、签收、接点、受检轴和原始轨迹。标准输出为 JSON，仿真进度输出到标准错误。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_waitstation/replay.sh
"$p" replay-queue K603 K615
"$p" dispatch K603 K615
```

支持 K601 至 K632 的不重复地图列表。任务限模拟环境，使用正常模拟接点和转速计。正常完成返回 COMPLETED，复核返回 REVIEW 与退出码 3，后续任务留在 pending。没有自动恢复或真机指令。以下四条为分别执行的异常复验。

```bash
"$p" replay-queue K610 K603
"$p" fault cut K615 K603
"$p" fault-replay copy K603 K615
"$p" fault-replay retag K603 K615
```

故障组仅在 K603、K615 登记，fault 从初态重算，fault-replay 重放证据。missing 缺一包，old 过期，copy 跨票，late 末包晚到，trip 跳闸，cut 表示受检轴失驱动，retag 表示转速证据也伪装成正常。前六类在第二站拒签。retag 在站内误签，事后用故障真值评分才转为 REVIEW，不能把最后停止派发解释成当时识别出了报警。

## 验证

```bash
"$p" verify
"$p" check 10
"$p" sign verify
"$p" load verify
"$p" edge audit
"$p" edge verify
"$p" simulate 10
```

- verify 复核队列、站点记录、试验矩阵和 SQLite。check 由 51 条轨迹、曝光和传感器重算原评分。simulate 重建全部 51 次任务，耗时较长。并行数 1–16，默认 8。原始输入不改写。
- 方向和模式（../../../unit_tests/task_p30w_s2r_waitstation/sign/正式/报告.md） 通过 sign 验证 12 次自由运行与静默对照。四段实机横移都用于过开发，192 个事件涵盖三个模型，独立场验证仍未完成。
- 轮地接触（../../../unit_tests/task_p30w_s2r_waitstation/load/正式/报告.md） 通过 load 重算 28 次仿真。偏载和姿态变化有时使轮速跨过测量阈值。不能仅凭越线时间调整全局延迟。
- 视觉对照（../../../unit_tests/task_p30w_s2r_waitstation/edge/正式/报告.md） 通过 edge 复核。改变光源只算环境敏感性。渐变挡片仅在影子对照追加保守否决，在线策略不受影响。底层试验设计保持冻结，复跑影子组使用 s2r_waitstation.optics 启用独立像素评分。最初的旧版评分器在该组出现 RGB 不一致，保留原始日志和修正后从初态重算的校验记录。

## 索引和恢复

巡检数据库（../../../unit_tests/task_p30w_s2r_waitstation/main/巡检.sqlite3） · 本地备份目录（../../../unit_tests/task_p30w_s2r_waitstation/main/备份目录.sqlite3） · 回读记录（../../../unit_tests/task_p30w_s2r_waitstation/main/回读.json） · 验收数据（../../../unit_tests/task_p30w_s2r_waitstation/main/summary.json）

```sql
SELECT site, label, old_pass, qualified, retries, full_path, full_frames
FROM ws_patrol WHERE arm='ok' AND (qualified=0 OR old_pass=0);
SELECT site, station, previous_ms, delay_ms, drift_mm, receipt_mm, snapshot
FROM ws_stations WHERE arm='ok' AND site IN ('K603','K615') ORDER BY site, station;
SELECT clip, axis, real_direction, sim_direction, mode_match, error_ms, strict
FROM ws_calibration WHERE arm='C05_v100' ORDER BY clip, axis;
```

ws_loads、ws_masks、ws_cameras 分别提供轮载、遮挡、历史画面记录。station_worlds 为累计去重的环境目录。文件路径相对完整检出的 实验/P30W_仿真训练/手动双向三圈_20261212T100859Z。增量为 视觉/到站等候01。本轮程序和测试位于当前工作树。

```bash
sha256sum --quiet -c unit_tests/task_p30w_s2r_waitstation/SHA256SUMS
"$p" restore
```

restore 在临时目录从本机备份链复建，需要完整历史依赖。验收从已验证的第 45 层检查点重建第 46、47 层，逐字节比对数据库和离线页面。本次增量的审核程序、源数据和索引分开保存。复验源码包不含大型原始影像、数据库、历史权重和旧包。没有上传或远端回读。NAS 待本机认证后仅向授权目录追加和回读。

下一步以新增独立场、外部位姿、轮载和镜头时间为准。真实接点周期与转速计存在性都需核实。真实设备、模型服务与人员保护另行验证。
