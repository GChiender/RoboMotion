# Agent 调度 P30W 巡检的离线验证

交互地图（../../../unit_tests/task_p30w_s2r_foresight/main/巡检预判.html） · 各组证据与结论（../../../unit_tests/task_p30w_s2r_foresight/main/巡检预判.md） · 项目目标（项目目标.json） · [上版](../s2r_unseen/README.md)

目标是用 Agent 调度 P30W-C0-HW0D3，按指定路线到站检查、发现异常停车复核、保留证据并返航。当前程序只能在本地 MuJoCo 中使用原机模型、SR9、合成双摄和脚本提案。没有硬件命令、在线推理或部署权限。

## 先看三个例子

1. 地图默认 J533，原路在第二站后等待超时。绿色线为出发前选定的东侧绕行，橙色虚线保留原路。拖动时间轴可看两条仿真轨迹从何时开始分开。
2. 选择 J536。相机预判有风险，备选路线未通过核验。图中只有原路对照，调度时不启动此项。
3. 选择 J504 或 J506 后切到前方横穿。原路线抵站时姿态合格，驻停检查时超差。到点补测（../../../unit_tests/task_p30w_s2r_foresight/main/判读/进站.csv）保持角度上限 5°，加长进站直线后两次完成。原成绩不变。

本轮 32 张新图和 8 张定向压力图各运行 3 种场景。原路 94/120，加入预判后 112/120，36 图三项全过。提升均来自定向压力组。首批 32 图的原路和预判均为 94/96。累计 468 张几何布局，按原标签统计 115 类。环境复用同一套机器人、站点图像规则和渲染管线，实地迁移仍待检验。

## 在当前工作树运行

使用本机已有的 p30-sim2sim 环境。入口只接收已登记的地图和事件。可选事件为“空场”“单穿”“后向”，地图为 J501 至 J540。按传入顺序处理，失败立即停止并保留后续任务，本次不自动重开。下方每一行可独立运行。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_foresight/rerun.sh
"$p" summary
"$p" fleet
"$p" inspect 单穿/J504
"$p" queue 空场/J536 单穿/J533
"$p" queue 空场/J533 单穿/J501
"$p" demo 空场/J533 空场/J501
"$p" demo-trip 空场/J535 空场/J501
```

- `fleet` 输出逐图路线、证据摘要和导航分。先按地图重新计算决定，再核对已登记的评分表。`inspect` 还会核对选中轨迹、日志和照片。
- `queue` 默认无接点。净空未通过时不运行，导航可运行时先在临时目录独立复算整条轨迹、逐项比对原回执，再用站点证据检查是否可以派发下一任务。无接点时应返回 `REVIEW` 和退出码 3。
- `demo` 显式模拟正常接点。`demo-trip` 在第二站模拟跳闸。成功的队列返回 `COMPLETED` 和退出码 0。两者都保持 `device=false`、`authorized=false`。当前独立接点检查位于离线任务之间，不能承担现场急停。两路证据同时误报仍可能漏检。
- 调度四例（../../../unit_tests/task_p30w_s2r_foresight/main/完成.json）另有无接点（../../../unit_tests/task_p30w_s2r_foresight/main/无接点.json）、跳闸（../../../unit_tests/task_p30w_s2r_foresight/main/跳闸.json）、净空不足（../../../unit_tests/task_p30w_s2r_foresight/main/净空.json）。

## 复验和恢复

```bash
"$p" coverage 6
"$p" verify
"$p" check 14
"$p" simulate 12
for part in phase contact panel localize arrival; do "$p" "$part" verify; done
"$p" restore
```

`coverage` 核对冻结地图，`verify` 检查任务、照片、回执、数据库和页面。两者不会重新训练。用 `check` 从物理记录和图像重建全部评分，用 `simulate` 从初始状态重新积分全部 140 条并对照已归档回执，耗时较长。五个专项依次为换向节拍、轮轴接触、独立接点、单张后摄定位和到点检查。

`restore` 在空白临时目录按顺序读回本地历史增量，核对底层文件、恢复数据库与页面并验证摘要。需要当前工作树、历次封存代码、本机原始实验目录和既有仿真环境。成功后临时副本清理，不覆盖工作数据。回读凭据（../../../unit_tests/task_p30w_s2r_foresight/main/回读.json）与本地备份清单（../../../unit_tests/task_p30w_s2r_foresight/main/备份目录.json）记录版本及覆盖范围。源码测试包保存在本地，未上传 NAS，也没有做异机裸机恢复。

## 查询本地索引

SQLite 实验索引（../../../unit_tests/task_p30w_s2r_foresight/main/巡检.sqlite3）中，foresight_worlds 按物理形状追溯全部地图。foresight_selected 保留 120 项决策，包括无合格路线的 6 项。foresight_patrol 包含 140 条实际积分记录，补测单列。files.path 相对于实验根目录，站点图由 foresight_stations 关联。

```sql
SELECT COUNT(*), COUNT(DISTINCT family) FROM foresight_worlds;
SELECT site,decision,passed,withheld FROM foresight_fleet WHERE passed<3;
SELECT site,scenario,selected_reason,path FROM foresight_selected WHERE selected=0;
SELECT site,variant,reason,trace,frames_path FROM foresight_patrol WHERE site='J504';
SELECT sequence,arm,rmse FROM foresight_wheel WHERE axis='RR_foot_joint';
```

完整检出根目录执行 `Tools/robodog_lab/lab find '巡检预判01' --indexed-only --limit 3` 可查共享索引。下一轮优先看进站裕量能否推广、接点复核能否在仿真单站及时中断、同图两种架构是否一致。统一待补项包括两场新实测与外部定位、双摄与轮载标定、独立设备状态和 NAS 认证。
