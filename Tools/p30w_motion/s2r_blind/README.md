# P30W · 盲区观察、接触与时钟

项目目标（项目目标.json） · 离线交互复盘（../../../unit_tests/task_p30w_s2r_blind/main/盲口观察.html） · 完整报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/盲口观察01/盲口对照.md） · 联合数据库（../../../unit_tests/task_p30w_s2r_blind/main/巡检.sqlite3） · 测试和复跑记录（../../../unit_tests/task_p30w_s2r_blind/main/summary.json）

为本台 P30W-C0-HW0D3 建立离线巡检验证流程。沿用真实转向记录、原机 URDF 衍生模型、DW 坡面和 SR9。224 张简化布局中保留 8 张专测入口。图像是虚拟标记，合成测距与推理投递时钟有假设。混合架构和 GPTAgent 用脚本给出调度提案。本轮未训练或替换权重，没有实机控制或上线。

## 从同一条任务开始

在当前工作树根执行。使用现有 p30-sim2sim 环境和本地实验目录，每次写入新临时目录。

~~~bash
cd $HOME/Workspace/RoboDog
r=Tools/p30w_motion/s2r_blind/rerun.sh
"$r" site entry N415 early lookout
"$r" site bay N415 early lookout
"$r" site new N417 jitter lookout
~~~

每次只运行一条。第一条复现确认停稳后仍相交的反例，第二条移动仿真起点和返航点，重新规划路线。对照时目标世界路径一致。前两次的最小间隙分别为 −22.51 与 +146.44 mm。退出码 0 表示本条通过加严检查，3 表示复现成功但检查未通过。错误或不支持的组合不会得到通过结果。浏览页面可在同一起点切换八张图，拖动时间条检查目标位置和许可。图形按 20 ms 显示，评分用 0.5 ms 积分。

|参数|取值|
|---|---|
|起点组|entry 原位，bay 后移 0.20 m，new 原位新时刻|
|布局|N411 到 N418|
|共同条件|entry 与 bay 都支持 early 提前遮挡、late 晚遮挡、after 恢复后出现、wall 仅遮挡、clear 空场|
|其他条件|entry 另支持 reference 前版、slit 开一帧、fringe 贴边、texture 窄边。new 和 bay 都支持 jitter 新遮挡和 open 同时刻无遮挡|
|策略|sector 前版与 lookout 增加边缘遮挡否决|

## 批量复验

~~~bash
u=unit_tests/task_p30w_s2r_blind
"$r" check
"$r" repeat
"$r" images
"$r" rear
"$r" clock
"$r" cold
"$r" restore
bash "$u/main/regression.sh"
~~~

- check 由全量轨迹、IMU、MIT、许可、相机时钟、位姿与回执重建 288 次任务的 6 张表，再复核 15 条超时。repeat 从新目录复跑 12 条覆盖成功、几何相交、停等超时和动作超时的任务，比较完整回执和分数。若要重新生成所有 288 条动力学轨迹，用 `"$r" simulate`。各次复跑都沿用既有输入。
- images 重算 10,602 帧的拒绝条件和人工叠加遮挡。rear 对实测转向做 4,608 个短窗与 96 个几何对照。clock 重算 11,701 对历史相机时钟和净空窗口，接收时标不等于真实曝光。
- cold 核对历史 32 批隔离恢复证据。若需从本机原始对象再次构造历史镜像，运行 `bash "$u/cold/replay.sh" restore`，需约 55 GB 本机临时空间。restore 另从六个仿真增量重建本期联合数据库和页面。两条命令覆盖范围不同。
- 历史记录、已有模型、本机 Python 环境和工作树依赖需保留。复验包（../../../unit_tests/task_p30w_s2r_blind/复验源码和测试.tar.gz）只含本次源码、表格、数据库和测试证据，原始影像与全量物理轨迹由本地数据目录独立保存。

## 只读查询

联合库沿用前版表。blind_runs 的 strict 表示签收与返航检查，clean 同时检查占道许可、相交、停车与恢复，before_entry 再加首次占道前已经确认停稳和明显遮挡的响应检查。交互页面采用 clean。各行代表对照试次，同站同脚本有重复，不能当独立场次。表中未填的间隙表示该场景没有运动目标。

~~~sql
SELECT site,kind,entry_mm,bay_mm,entry_overlap,bay_overlap,entry_ok,bay_ok
FROM blind_bay WHERE arm='lookout' AND kind IN ('early','jitter') ORDER BY site,kind;
SELECT site,kind,home_x,reason,at,short_ms,drift_mm FROM blind_latch ORDER BY site,kind,home_x;
SELECT event,axis,baseline,shifted,screening FROM blind_axis_delta ORDER BY event,axis;
SELECT cam,count(*),sum(added),sum(added*usable) FROM blind_real GROUP BY cam;
~~~

几何与 16 轴（../../../unit_tests/task_p30w_s2r_blind/rear/正式/后轮分叉.md） · 双摄时钟（../../../unit_tests/task_p30w_s2r_blind/clock/正式/时钟.md） · 32 批隔离恢复（../../../unit_tests/task_p30w_s2r_blind/cold/正式/隔离恢复.md） · 本期恢复（../../../unit_tests/task_p30w_s2r_blind/main/回读.json） · 本机待传目录（../../../unit_tests/task_p30w_s2r_blind/main/备份目录.sqlite3）

## 集中待补

1. 同一平地、载荷两场各至少五组起身、静立 5 s、坐下，动作前后各 2 s。保留双路原图、IMU、16 轴、MIT、手柄、断流和不可辨边沿。冻结模型和阈值后再开第二场。
2. 固定侧视和标尺，转向加俯视。独立记录受载轮高、腿零位、触地时刻及位姿。现有力矩反馈和模拟法向力不能充当机械启动时延。
3. 同步事件、曝光时标、出队、传输和处理分段都需保留。补真实遮挡、无遮挡与贴边标注，另验在线调度和人工接管。现有视觉结果不支持放行。
4. NAS 尚需本机交互认证和授权目录核对。仅可向 `/offline/p30w` 追加并回读。当前所有恢复均在本机完成。
