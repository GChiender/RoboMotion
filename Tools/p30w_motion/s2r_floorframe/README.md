# P30W 巡检调度与实机对照

项目目标（项目目标.json） · 交互复盘（../../../unit_tests/task_p30w_s2r_floorframe/main/坡度与遮挡.html） · [本次验收](../../../unit_tests/task_p30w_s2r_floorframe/main/验收.md) · 566 个布局（../../../unit_tests/task_p30w_s2r_hipphase/main/环境索引.csv） · 环境地图册（../../../unit_tests/task_p30w_s2r_endtour/main/环境地图册.html）

目标是让 Agent 在本台 P30W-C0-HW0D3 上完成派单、逐站取证、报告异常、返航和归档。当前只验证仿真。场景库含 123 类、566 个平面布局，本轮复用 33 类的 34 个场地，每场跑六种条件。任务调度沿用 LangGraph 的离线脚本，巡检、识别与制动在本机运行。混合架构和 GPTAgent 的在线服务、跨地图连续通行及实机部署仍待验证。本轮复用已有 C05_v100、SR9 和原机模型，未更新权重。

## 本机执行

在工作树根执行。每条 patrol 命令各建一个临时结果目录，完成后和冻结工单逐行比较。需要长存时用 `--out` 指定一个尚未创建的绝对目录。程序没有实机操作入口。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_floorframe/replay.sh
"$p" patrol P75 --case clear
"$p" patrol auto
"$p" patrol all --workers 18
```

- 第一个命令完成 P75 的三个站点并返航。第二个按冻结的停车响应时间、峰值位移选出 P74，重跑六种工况。第三个覆盖全部 204 单。
- 可指定 `--case low`、`drift`、`glare`、`stale` 或 `empty`，分别检查低障、配准误差、丢束、旧帧和净空丢束。看到 `no_anchor` 时应核对撤单事件、制动记录和最终状态，禁止仅凭该字段计为完巡。故障不自动解锁。
- 交互页可切换场地、停车原因、时间和横移对照。查看其他场地与多站流程可沿用[上游调度入口](../s2r_hipphase/README.md)。

```bash
"$p" summary
"$p" view
"$p" verify
"$p" check 16
"$p" restore
```

按顺序输出切换时刻统计、校验并打印页面路径、核验现有结果、复算主线动力学和逐单审核、从第 71 层检查点在临时目录重建后两批。需要原机模型、既有本地归档、前序工作树和 p30-sim2sim 环境。回读检查包括数据库和页面摘要。本地回读（../../../unit_tests/task_p30w_s2r_floorframe/main/回读.json）给出对象版本和前序摘要。源码测试包只包含本轮复验材料。NAS 尚无此轮远端回执。

## 数据检索

以只读模式打开项目 SQLite（../../../unit_tests/task_p30w_s2r_floorframe/main/巡检.sqlite3）。首句按工况统计，跨工况去重后共 68 份轨迹。后两句对应相同初态的电机指令替换试验、历史横移的 480 ms 短窗。

```sql
SELECT "case",outcome,count(*),count(distinct trace)
FROM floorframe_chain GROUP BY 1,2;
SELECT * FROM floorframe_intervention WHERE ms=480;
SELECT * FROM floorframe_cohorts
WHERE "window" IN ('walk','CD') AND shift=0 AND ms=480
  AND arm IN ('half','mix') AND cohort='pure';
```

数据库中的时间和距离单位见各表列名。实机启动时延、仿真模式切换和仿真制动计时各有独立的时钟和观测条件，不能混用。
