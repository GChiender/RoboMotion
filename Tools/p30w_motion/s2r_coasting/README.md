# P30W Agent 离线巡检

打开 352 张地图（../../../unit_tests/task_p30w_s2r_coasting/main/巡检布局.html） · 查看停车复盘（../../../unit_tests/task_p30w_s2r_coasting/view/停车复盘.html） · 查看本轮报告（../../../unit_tests/task_p30w_s2r_coasting/main/停车响应.md） · 项目目标（项目目标.json）

目标是让 Agent 为本台 P30W-C0-HW0D3 安排巡检、核实三站证据，在失联或缺少通行证据时停止并保留复核记录。当前只运行离线 LangGraph、平面运动模型及原机衍生的 SR9 MuJoCo 模型。提案使用固定的离线输入，不调用在线大模型、设备传输或真机。部署权限为关闭状态。

## 在工作树根目录复验

使用本机已有环境。下列每行可单独执行。模拟失联、复核和验收未通过时退出码为 3，脚本不会向硬件发送任何消息。

```bash
r=Tools/p30w_motion/s2r_coasting/rerun.sh
"$r" atlas
"$r" routes
"$r" patrol U801 nominal
"$r" patrol U801 link
"$r" dispatch U801 1.8 5.6 0
"$r" one U801 clear
"$r" one U801 right
```

|命令|实际工作|适用范围|
|---|---|---|
|atlas、list、routes|图册复算、布局清单、路线审核|全图册共 107 类，审核表仅本轮 32 张 U 图|
|patrol|在临时目录执行 Agent，核对状态、点检图、轨迹摘要和任务回执|U801 至 U832，nominal 为正常，link 在 1.8 秒失联|
|dispatch|检查模拟起点 x、y 米和航向度数，按封存证据返回审核状态|不会启动任务。32 张当前均为 REVIEW|
|one|重新积分同一图相同事件的基线及过渡方案，再核对原迹|32 张均支持 clear。U801、U809、U817、U825 另有 left、right、plusslow、minusslow、plusfast、minusfast|
|check 8|从本地原迹复算 190 项并比对表格|需保留上版原始证据和本轮试验目录|
|simulate 8|在临时目录从头重跑全批并重算验收|耗时长，保留原工作区证据|
|queue verify|还原 64 项平面巡检附件和数据库|重演与回读（../../../unit_tests/task_p30w_s2r_coasting/queue/重演说明.md）|
|inspect、brake、change、vision、clock、view|分别复查余转、轮阻、髋目标、双摄提示、时序和复盘页面|证据与脚本都在同名测试子目录，GPU 推理沿用本机模型|

本版地图采用平面障碍和站点，仅覆盖图中标明的路线与测试条件。平面调度的完成状态不能抵消三维入区测试失败。U801 的右侧突现复跑会有三次点检签收，仍因入区后 36 ms 才撤权而失败。实际巡检不应依赖此模拟停距。

## 已核对的结果与恢复

- 汇总（../../../unit_tests/task_p30w_s2r_coasting/main/summary.json）来自 180 组自动测试和本地核验。调度明细（../../../unit_tests/task_p30w_s2r_coasting/main/汇总/调度.csv）记录 28 张仅空场、4 张有突现失败。上一版 320 张的平面任务留在[原入口](../s2r_coast/README.md)。
- 巡检 SQLite（../../../unit_tests/task_p30w_s2r_coasting/main/巡检.sqlite3）中 coasting_worlds 对照地图，coasting_queue 对照本轮平面任务，coasting_runs 关联 190 条物理轨迹，coasting_review 关联 134 对基线和候选。实验根目录为 `$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z`，本批为其下的 `视觉/停车响应01`。
- `"$r" restore` 在临时目录从本机只增对象恢复历版并重建索引。见恢复回执（../../../unit_tests/task_p30w_s2r_coasting/main/回读.json）和页面回读（../../../unit_tests/task_p30w_s2r_coasting/main/复盘回读.json）。本次另用恢复件重建了 64 个平面任务对应的记录。页面回读取新批次和已保留的父批次基线。运行需要工程及对应环境、原机模型、旧版本与本地对象。
- 本机备份目录（../../../unit_tests/task_p30w_s2r_coasting/main/备份目录.json）有 42 批。NAS 需在本机登录并核对唯一授权目录后再只增上传、回读。没有远端回执。增量源码与测试（../../../unit_tests/task_p30w_s2r_coasting/复验源码和测试.tar.gz）另存，供与既有工程、实验树配合复验。

```sql
SELECT site, kind, chosen, reason, signed, overlap_ms, path
FROM coasting_runs WHERE phase='unmarked' AND strategy='long'
ORDER BY site, kind;
```
