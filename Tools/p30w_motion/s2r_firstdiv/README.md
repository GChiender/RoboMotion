# P30W 巡检调度与控制器复验

项目目标（项目目标.json） · 交互复盘（../../../unit_tests/task_p30w_s2r_firstdiv/main/首帧与冗余.html） · [本次验收](../../../unit_tests/task_p30w_s2r_firstdiv/main/验收.md) · 566 个环境布局（../../../unit_tests/task_p30w_s2r_hipphase/main/环境索引.csv） · 环境地图册（../../../unit_tests/task_p30w_s2r_endtour/main/环境地图册.html）

本台 P30W-C0-HW0D3 的长期目标是由 Agent 分派巡检任务，逐站取证，识别异常，返航或停止并归档。当前使用 LangGraph 的离线脚本、MuJoCo、既有 C05_v100 巡检策略和本地识别流程。另用本台原厂 ONNX 与原机 URDF 对应的 SR9 模型校验动作。混合架构和 GPTAgent 的在线提供方、实机、真实双摄端到端时限和异地视觉泛化仍待验。未更新模型权重。

## 本机启动

每条 patrol 都在独立的本机临时目录重跑并自动核对冻结结果。要保留自选路径，可加 `--out` 和尚未创建的本地绝对目录。故障撤单后不自动续发。没有控制硬件的入口。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_firstdiv/replay.sh
"$p" patrol auto --workers 8
"$p" patrol P75 --case single_clear
"$p" patrol all --workers 16
```

- auto 按单路缺测且有低障时的停车请求时间、峰值位移选出 P74，复跑该场八项。P75 示例检查净空单路丢束，all 在 33 类、34 场复算 272 单。以前的多站调度和新场地复验见[上游指南](../s2r_hipphase/README.md)。
- 可选工况为正常 clear、低障 low、净空或低障的单路丢束 single_clear 与 single_low、净空或低障的两路丢束 common_clear 与 common_low、过期读数 stale、交错丢束 split_low。
- 结果目录的「正式」含工单、分组、压力回放、报告和摘要。存在停车时另有制动表。「实跑」中保留每场轨迹、扫描掩码、识别图像及任务日志。撤单需查看事件和制动状态。

```bash
"$p" summary
"$p" view
"$p" check 12
"$p" restore
"$p" verify
```

依次打印每段命中数、检查并给出复盘页路径、复算七组主线数据并复核所有巡检、从第 72 层检查点临时重建 73 和 74 两批、检查结果与数据库。依赖同机的原始归档、既有工作树、本地检查点和 p30-sim2sim 环境。转向另见[转向复跑](../../../unit_tests/task_p30w_s2r_firstdiv/long/replay.sh)。本地恢复依据（../../../unit_tests/task_p30w_s2r_firstdiv/main/回读.json）包含批次、前序摘要和重建结果。NAS 暂无本轮回执。

## 检索

用只读连接打开巡检与动力学 SQLite（../../../unit_tests/task_p30w_s2r_firstdiv/main/巡检.sqlite3）。下面三条查询分别取横移指令命中数、同一初态下的 480 ms 反馈误差和巡检对照。

```sql
SELECT clip,n,prior,period FROM firstdiv_ranges;
SELECT * FROM firstdiv_controls WHERE ms=480;
SELECT "case",original,outcome,count(*) FROM firstdiv_recovery GROUP BY 1,2,3;
```

prior 和 period 分别对应取样提前 1.45 与 2 ms。两组都使用实测历史。时延指标仅在独立可辨的同一边沿上另验。
