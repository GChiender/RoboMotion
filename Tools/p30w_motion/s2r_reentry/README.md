# P30W 的 Agent 巡检

项目目标（项目目标.json） · 40 张巡检地图（../../../unit_tests/task_p30w_s2r_reentry/view/正式/巡检地图.html） · 转向对照（../../../unit_tests/task_p30w_s2r_reentry/view/正式/转向复盘.html） · 本轮报告（../../../unit_tests/task_p30w_s2r_reentry/main/转向再入.md） · 核验摘要（../../../unit_tests/task_p30w_s2r_reentry/main/summary.json）

以 Agent 调度本台 P30W-C0-HW0D3 完成巡检为项目目标。LangGraph 调度离线任务，检查路线、三站取证、动作回执、停车和返航。混合架构与 GPTAgent 使用脚本提案。仅连接本地 MuJoCo，未接入在线 GPT、未授权真机部署。涉及危险或未经验证的状态保留人工复核。

## 查看路线和复跑一条任务

地图总览点选 U801 至 U832 或 V901 至 V908，切换目标来向和时刻。拖动时间条查看机身轨迹，右侧始终显示全程结果。默认 U808 空场展示 12 拍停车版本的新增中止，切换 U812 左侧查看原中止恢复。新图 V905 早段是任务完成但提前量不够的例子。三站的 390 张面板均为模拟正常灯。转向对照另列四图 24 对轨迹。两个页面都可本机离线查看。

在本工作树根目录运行。fleet 和 inspect 查已核验数据。standard 和 run 分别在临时目录启动单次仿真并对比存档。仅接受已定义组合。left 和 right 表示目标来向。

```bash
cd $HOME/Workspace/RoboDog
r=Tools/p30w_motion/s2r_reentry/rerun.sh
"$r" fleet
"$r" standard U812 left
"$r" standard U808 clear
"$r" inspect V905 留出
"$r" run V905 right early_forecast 留出
"$r" run U801 left forecast900
"$r" run U801 left forecast1800
```

- standard 支持 U801 至 U832，每图 left、right、clear 三项。执行固定 12 拍停车过渡候选。全组对照（../../../unit_tests/task_p30w_s2r_reentry/brake/正式/全量对照.csv）有 95/96 通过，扩展组新增一次失败。没有按结果逐图切换控制器。
- run 按地图、方向、试验名称、分组选择。默认分组为三维。主组 U801、U826、U812、U825 的组合见主组表（../../../unit_tests/task_p30w_s2r_reentry/main/核验/主组.csv），留出组取新图表（../../../unit_tests/task_p30w_s2r_reentry/main/核验/留出.csv）中的 site、kind 去掉 avoid_ 前缀、batch 以及分组名留出。另有短段、突现两个开发组。这些任务沿用原停车过渡，不能与 standard 拼为同一策略的成绩。
- reproduced 为 true 表示原始轨迹、关键决策及判定吻合。复现中止时同样返回成功，是否通过看 screen。所有 deployment 均为 REVIEW，device 和 authorized 均为 false。限制说明见支撑估算（../../../unit_tests/task_p30w_s2r_reentry/support/正式/报告.md）和可见范围（../../../unit_tests/task_p30w_s2r_reentry/vision/正式/报告.md）。

## 复验与恢复

```bash
"$r" verify
"$r" maps
"$r" view verify
"$r" brake verify 8
"$r" check 8
"$r" support verify
"$r" vision verify
"$r" restore
```

verify 只核对本地证据。maps 从两层只增备份读取 800 个文件，重建 40 张地图并在浏览器核验 136 个可选任务。view 核对主组转向对照。brake 复评标准组的 96 对记录。check 独立重绘并复评 136 条视觉试验，包含先导 12、主组 48、突现 8、新图 40、短段 28。两个 136 的范围不同，共用 40 条新图。要重新积分全部任务，分别使用 brake simulate 8 和 simulate 8。support 对照历史实机与仿真，vision 复算合成视野。复验需要本机 p30-sim2sim、EGL、原机模型及历史实验和工程依赖。

只读 SQLite 索引（../../../unit_tests/task_p30w_s2r_reentry/main/巡检.sqlite3）内，reentry_worlds 为 360 个历史及新增布局，reentry_brakes 为标准停车对照，reentry_patrol 为本轮视觉试验，reentry_pairs 为同图同条件的远近场对照。下例按地图筛选未通过的标准任务。

```sql
SELECT site, kind, signed, steps, reason, path FROM reentry_brakes
WHERE mode='long' AND passed=0 ORDER BY site, kind;
```

本地回读（../../../unit_tests/task_p30w_s2r_reentry/main/回读.json）覆盖 37 棵实验树、122154 个路径。restore 在临时目录重建索引与分层页面。另用 maps 重建本层路线页。50 批本机目录（../../../unit_tests/task_p30w_s2r_reentry/main/备份目录.json）与本层源码及测试（../../../unit_tests/task_p30w_s2r_reentry/复验源码和测试.tar.gz）分开存放。源码包不含原始模型、历史代码及大体积轨迹。NAS 的 2026-12-10 旧回执覆盖当时的 1061 个文件。本批尚未上传，需本人本机登录并核对唯一授权目录后只追加和回读。
