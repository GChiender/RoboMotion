# P30W 由 Agent 调度的离线巡检

项目目标（项目目标.json） · 交互复盘（../../../unit_tests/task_p30w_s2r_contactbias/main/轮缘与观测.html） · [实验结论](../../../unit_tests/task_p30w_s2r_contactbias/main/验收.md) · 566 个已建平面布局（../../../unit_tests/task_p30w_s2r_hipphase/main/环境索引.csv）

目标是让 Agent 根据巡检任务派单，完成到站、取证、识别、返航或异常停车，并保留每个判断所用的证据。当前入口只在本机离线运行。沿用冻结的任务图、脚本决策、原巡检控制器及 MuJoCo。GPTAgent 与混合架构未连接在线提供方，未通过真实网络中断、实机执行或硬件感知验收。标定实验单独使用本台 P30W-C0-HW0D3 的 C、D 历史记录和原机 URDF 对应模型。没有把实验性初态修正写入巡检策略。

## 跑一组对照

在本机的 bash 中执行以下命令。auto 按锁定结果选出低障停车请求最迟的 P75。目标目录为新建的本机临时目录。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_contactbias/replay.sh
"$p" inspect auto
"$p" view
```

inspect 生成一对并行工单，clear 为正常三站巡检，range 为模拟双路视觉均漏报并由独立测距停下。结果.json 中 same 为真，表示测距摘要、工单和制动表与封存证据一致。view 打印本地交互页路径。使用浏览器直接打开，可选择场地、故障和动作窗口。每次错误撤回后均保持取消。

|操作|本机命令|
|---|---|
|一米高障碍与正常任务配对| `"$p" inspect P74 --mode high` |
|全部 34 场，20 厘米低障与正常工单| `"$p" inspect all --mode low --workers 16` |
|自动选择图像故障后偏移最大的场地| `"$p" patrol auto` |
|仅测试副路补报| `"$p" patrol P104 --case second_close`，另可选 late_close、pause、frozen |
|全量图像故障撤单仿真| `"$p" patrol all --workers 16` |
|复跑此前的新增环境和路径重规划| `Tools/p30w_motion/s2r_hipphase/replay.sh patrol new --workers 16` |
|从实录重新积分、复核 204 次停车| `"$p" check 18` |
|复核归档、逐工单证据、视图和测试| `"$p" verify` |
|从已验的第 70 层本地检查点重建最近两层| `"$p" restore` |

依赖本机 p30-sim2sim 环境、前层工作树、原始记录、既有模型和锁定的场景。恢复会在临时目录中重建并比对数据库及页面。场地几何引用第 70 层的固定输入，页面生成后可离线单独查看。真实硬件、外部凭据和网络输出都不属于此入口。

## 查数

增量 SQLite（../../../unit_tests/task_p30w_s2r_contactbias/main/巡检.sqlite3） 以只读方式打开。sources 提供表与来源文件映射，fields 标明列名。以下查询按场地和工况汇总结果，第二条显示半量修正的相对筛查。

```sql
SELECT branch, outcome, count(*) AS jobs, count(DISTINCT trace) AS trajectories
FROM contactbias_chain GROUP BY branch, outcome;

SELECT shift, ms, left, right, max_other, passed
FROM contactbias_screen WHERE arm='half' ORDER BY shift,ms;

SELECT site, high_ms, low_ms, high_m, low_m
FROM contactbias_paired ORDER BY low_ms DESC;
```

逐次追溯用 contactbias_record 中的 sealed 与 files.sha256 对照，同时按场地和分支限定路径。相同运动可能对应不同故障原因。逐轴看 contactbias_limits，逐窗口配对看 contactbias_aligned。shift 是取样网格偏移，ms 是切点后累计时长，均以毫秒计。传感器、地图、巡检速度和场地范围均沿用本次设定。
