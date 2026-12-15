# P30W 的 Agent 巡检验证

项目目标（项目目标.json） · 168 图交互回放（../../../unit_tests/task_p30w_s2r_arrival/main/巡检对照.html） · 环境目录（../../../unit_tests/task_p30w_s2r_recovery/main/环境目录.csv） · 横穿复核页（../../../unit_tests/task_p30w_s2r_recovery/main/横穿复核.html） · 详细报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/横穿复核01/横穿.md）

**让 Agent 安排三站巡检，逐点取证，遇阻停下，恢复前复核，最终返航并归档。** 目前在本机用 LangGraph 调度原机 URDF 衍生的 MuJoCo 仿真。混合架构和 GPTAgent 的提案由离线脚本提供，未接在线模型，未控制真机。本轮未更换默认控制器或重新训练模型。

## 从一张图开始

运行以下命令会生成新目录，每次重跑都会打印路径。打开目录内的验收记录和任务表即可对照。下面两张图分别测试提前看见横穿目标和目标在检测区内突现。

~~~bash
cd $HOME/Workspace/RoboDog
r=Tools/p30w_motion/s2r_recovery/rerun.sh
"$r" site K201
"$r" site K209
~~~

- K201 陶瓷周转东间（../../../unit_tests/task_p30w_s2r_recovery/main/K201-final.log）在目标进入前 200 ms 撤销许可，完成三站并返航，返回 0。
- K209 小件分拣西间（../../../unit_tests/task_p30w_s2r_recovery/main/K209-final.log）在目标进入后 40 ms 撤销许可。模拟任务完成，复核程序返回 3。返回 3 表示保留证据并待复核。其他非零值应查运行错误。
- 单图复验支持 K201–K212，沿用原图提案分配、冻结权重和交付条件。命令从初态重新仿真，读入原相位组轨迹仅用于核对恢复前的共同前缀。禁止据此将结果评为新图独立验证。
- [一般巡检入口](../s2r_arrival/README.md)支持 168 张地图。查看完整列表用 `Tools/p30w_motion/s2r_arrival/patrol.sh --list`。例如 `Tools/p30w_motion/s2r_arrival/patrol.sh P46 GPTAgent 限时补偿`。此入口与本轮横穿任务的时序和策略不同。

## 如何理解通过率

按 1 cm 网格独立比对房间尺寸和障碍物平面占用，忽略名称、起点、巡检点和物体高度。P 组 124、F 组 32、K 组 12，共 168 个不同布局，归入 85 个场景标签。布局是简化几何模型。上版 849 条对照含原基准与复用轨迹，见[原说明](../s2r_arrival/README.md)。动态试验用其中 44 张，不增加环境总数。

横穿复核页的 144 次任务包含开发、冻结参数后其余地图、错相和看过失败后修正的重跑。118 次整程完成，74 次同时满足占道期间没有通行许可。26 次未完成中 24 次等待超时，另有 F24 漂移和 F30 回执超时。不同条件的合计只用于清点记录。筛选“净空”可见任务完成 12/12，其中渐进横穿 8/8 无重叠，4 张突现图仍有 1–3 个控制周期重叠。窗口内真实占道由仿真场景事后重建。不能据此计算实机碰撞率或真实制动距离。

历史制动（<$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/横穿复核01/timing/时标.md>）恢复平滑的机身速度请求后，首拍 16 轴 MIT 从 0/8 改为 8/8。自主仿真十拍为 8/80。用实测反馈驱动策略得到的 80/80 仅验证输入和软件逻辑。历史复验四次中，200 ms 陀螺 RMSE 从 0.09519 降到 0.08160 rad/s，轮速从 0.22053 降到 0.21724 rad/s，60 ms 角冲量误差反而增加。各轴起动时延仍须独立边沿。

实录时效（<$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/横穿复核01/budget/时效.md>）显示 11,701 对图像从 V4L2 标时到较慢侧出队最少约 100.19 ms。仿真假设收齐时间 30 ms、推理耗时为原耗时的 80%。C 场全段有场景告警，含与训练重合的帧。D 场 32 个新告警中有一次仅终判发现。两场 240 次门控回放均没有通行许可。虚拟标记和测距不能替代真实图像判断。长停与低附着滑移均未解决。

## 查询与复现

SQLite（../../../unit_tests/task_p30w_s2r_recovery/main/巡检.sqlite3） 可用只读模式打开。主键由组别、地图和方案组成。视图 crossing_runs 从封存轨迹的相对路径和 SHA-256 建立关联，crossing_ticks 按 20 ms 展示重叠，alarm_frame 关联双摄、IMU、关节、MIT、初判与终判。l_axes 和 l_timing 汇总制动，l_stop 给出长停分支。

~~~sql
SELECT "group", mode, count(*) AS runs, sum(strict) AS finished,
       sum(no_occupied_permit) AS finished_without_overlap
FROM crossing_runs GROUP BY 1,2 ORDER BY 1,2;

SELECT site, delay_ms, 20*occupied_permits AS overlap_ms, after_entry_mm
FROM crossing_review WHERE "group"='净空' ORDER BY site;
~~~

从该工作树根运行。完整批次重算需要原机模型、历史数据、已有的 p30-sim2sim 和 isaaclab 环境。结果写入新目录。核对仅重建判定，不需要再跑整套动力学。

~~~bash
u=unit_tests/task_p30w_s2r_recovery
r=Tools/p30w_motion/s2r_recovery/rerun.sh
"$r" check
"$r" simulate
bash "$u/timing/replay.sh"
bash "$u/stop/replay.sh" check
bash "$u/alarm/replay.sh" verify
bash "$u/budget/replay.sh"
bash "$u/main/regression.sh"
Tools/p30w_archive/p30w-backup validate
"$r" restore
~~~

测试汇总（../../../unit_tests/task_p30w_s2r_recovery/main/summary.json） · 本地恢复凭据（../../../unit_tests/task_p30w_s2r_recovery/main/回读.json） · 本轮增量源码与测试（../../../unit_tests/task_p30w_s2r_recovery/复验源码和测试.tar.gz）

本轮只在本地运行只增备份和逐件回读。上一版与新版本联合恢复了 16 个目录的 32,890 个文件，重建 SQLite 和两个 HTML，与原件逐字节一致。恢复依赖本机的源代码、仿真内容对象、两个冻结版本和参考摘要，不包含整台电脑、所有历史原始视频或其他全部实验。源码包随工作树单独保留。在完整检出目录用 `Tools/robodog_lab/lab find '巡检任务何时可以恢复' --indexed-only --limit 3` 查报告。NAS 尚待本机交互认证，未上传。仅允许在指定的数据归档目录下新增并回读。

下一轮先处理突现区可观测性、原始双摄延迟、真实净空标注和制动后九拍误差，再冻结策略验证未见条件。两场各至少五组，第二场保持封存，另需外部位置、同步速度和接触测量。实机或在线调度验证均另行安排。
