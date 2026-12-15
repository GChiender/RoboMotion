# P30W 离线巡检验收

**目标是让 Agent 调度这台 P30W-C0-HW0D3 完成三站巡检、取证、异常停止、返航和归档。** 现有 99 类、224 张不同简化布局，超过 30 种的覆盖目标。候位规则只在其中 8 张既有图复查。8 条路线都保留复核，禁止把模拟通行结果用作真机许可。

项目目标与历史版本（项目目标.json） · 布局目录（../../../unit_tests/task_p30w_s2r_reserve/main/环境目录.csv） · 72 对交互时间轴（../../../unit_tests/task_p30w_s2r_watch/main/候位复盘.html） · 本轮完整报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/候位调度01/候位与出发.md） · 路线判定（../../../unit_tests/task_p30w_s2r_watch/main/路线判定.csv） · 联合数据库（../../../unit_tests/task_p30w_s2r_watch/main/巡检.sqlite3）

## 操作

在当前工作树根目录使用已有 MuJoCo、SR9 及原机 URDF 衍生模型。本机命令均离线。第一条列出所有地图，第二条给出本轮八条路线，后两条各重新运行一次完整任务。单例输出在命令显示的本机临时目录。退出码 0 仅表示这一条模拟记录通过，3 表示有复核项，其他非零码提示运行或证据错误。检查失败的命令请单独运行。

~~~bash
r=Tools/p30w_motion/s2r_watch/rerun.sh
"$r" list
"$r" routes
"$r" site N415 early
"$r" site N411 open
~~~

N415 early 三站、两层检查通过。N411 open 已完成三站，执行层在横穿期间禁止移动，但上层仍授权 92.5 ms，返回 3。可加参数 `base` 对比旧方案。可选 early、late、jitter、open、after、clear、wall、delayed 和 reopen。地图 N411 至 N414 用 GPTAgent 脚本，N415 至 N418 用混合架构脚本。未验证在线模型。历史全图可通过 `"$r" patrol 地图编号` 进入原先的模拟程序，它使用当时冻结的策略。

| 命令后缀 | 实际工作 |
|---|---|
| check | 从冻结记录复核 144 条对照、48 条对时及各级判定，逐表比对 |
| simulate | 新目录重跑 136 条新增记录，另读取前版 56 条对照 |
| ordered | 新目录重跑候位与对时的 120 条，加强时间顺序检查，比对候位日志、轨迹、图像与任务摘要 |
| repeat | 选取 12 条从头复跑并比较每个验收字段 |
| fit、time、pack | 分别检验轮高、传感时钟与本机隔离复跑的依赖 |
| restore | 从本地只增备份隔离重建七个仿真版本，核对库和页面摘要 |

## 如何解释完成与放行

[routes 的逻辑](verdict.py)对每张图的 9 项候位实验与 3 项等相位压力测试汇总。任何一条出现任务异常、缺失后半程、相交、入区前未连续停稳、上层占道授权或执行许可重叠，路线都标为 REVIEW。结果不能驱动设备。观察器只会否决起步，不会发起动作。起点距候位点 8 cm 和 5° 内停稳后观察至少三秒，还需连续净空两秒并通过原有联锁。后续通行仍由原控制器负责。新 [时序检查](order.py) 在候位阶段检查图像序号、有效时刻与测距时间单调性。100 ms 图像周期和 1 ms 允许差仅对应此虚拟相机，不用于实机。

[原条件](../../../unit_tests/task_p30w_s2r_watch/main/plan.md)和对时追加计划（../../../unit_tests/task_p30w_s2r_watch/main/对时计划.md）区分同世界时刻和相同出发阶段。观察在已知横穿组使执行许可重叠从 23/40 降至 11/40，未知时刻组仍有 15/16。对齐出发后，48 条压力测试都完成任务，其中 36 条发生几何相交，全部未通过综合检查。结构上还需解决突然入区缺少提前观测、上层授权和执行联锁不一致。下一轮先在仿真验证提前可观测范围和绕行方案，保留迟发反例。

## 本台硬件和恢复证据

轮高与零位（../../../unit_tests/task_p30w_s2r_watch/fit/正式/轮高与零位.md）保留原参数。静立对两种解释区分能力弱，其他场次的坐下误差达 2.91–3.84 mm。双摄时标（../../../unit_tests/task_p30w_s2r_watch/time/正式/时标.md）显示 D 场约 109 ms 的累计时间跨度差在主机收包时已经存在，不能将其当成电机响应延迟。需补充同步时基、真实触地和载荷、固定相机位姿及两场各至少五组的动作。第二场在模型冻结前封存。

复验摘要（../../../unit_tests/task_p30w_s2r_watch/main/summary.json） · 仿真恢复（../../../unit_tests/task_p30w_s2r_watch/main/回读.json） · 本机分批目录（../../../unit_tests/task_p30w_s2r_watch/main/备份目录.sqlite3） · 隔离复跑（../../../unit_tests/task_p30w_s2r_watch/pack/正式/隔离复跑.md）。恢复数据与跨设备重跑分开核对。前 33 批只含复跑既往 N415 所需的 403 个工程文件中的 98 个，另用本机补充的 305 个文件以及已安装环境才完成隔离重跑。专用补充包留在本机，排除出数据备份和复验包。NAS 待本机登录，唯一可追加和回读位置为 `/offline/p30w`，当前未上传。

以下查询可在联合 SQLite 库中只读运行。

~~~sql
SELECT site,provider,cases,completed,joint_check,simulation_status FROM watch_routes ORDER BY site;
SELECT branch,kind,count(*),sum(gap_mm<=0) FROM watch_shift GROUP BY branch,kind;
SELECT branch,reason,review_ms,post_review_nonzero,path FROM watch_runs WHERE reason!='complete';
SELECT part,wheel,gyro,RL50 FROM watch_groups WHERE "group"='review' AND model='a54' AND given=0;
~~~
