# P30W · 突现横穿与入口制动

项目目标（项目目标.json） · 256 次交互复盘（../../../unit_tests/task_p30w_s2r_impact/main/横穿与制动.html） · 总报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/突现制动01/突现与预警.md） · 224 张图目录（../../../unit_tests/task_p30w_s2r_reserve/main/环境目录.csv） · 联合 SQLite（../../../unit_tests/task_p30w_s2r_impact/main/巡检.sqlite3）

为本台 P30W-C0-HW0D3 建立巡检验证链。Agent 规划三站、签收证据、处理异常、校验定位并返航。当前两种调度提案均由离线脚本产生。遇到无效或过期观测不放行。实验使用虚拟双摄与模拟测距，另用历史图像和真实时钟检验原 V10。没有实机控制、部署或在线模型结论。

## 单张路线

在当前工作树根运行，命令只使用 MuJoCo 和本机文件。

~~~bash
cd $HOME/Workspace/RoboDog
r=Tools/p30w_motion/s2r_impact/rerun.sh
"$r" list
"$r" site N418 fringe sector sr9
"$r" site N415 near sector sr9
~~~

第一行路线命令演示贴边经过，第二行演示近距离冲突。每次输出独立临时目录，含轨迹、点检、任务、时序和验收记录。退出码 0 表示通过本项仿真检查，3 表示数据复现但需复核。错误或试验矩阵之外的组合会拒绝。使用 `"$r" patrol N415` 可运行[前一版任务](../s2r_reserve/README.md)。

|参数|可用范围|
|---|---|
|布局|N411 至 N418 八张已知图，固定原版触发时刻与障碍路径|
|事件|sudden 突现、lead 提前可见、near 近距、fringe 贴边、empty 空场|
|入口|prior 原版、wide 测距扩域、slow 扩域限速 0.10 m/s、sector 前向扩域限速 0.10 m/s。mid 与 creep 限速 0.15 与 0.06 m/s，只测 sudden 和 lead|
|物理参数|sr9 支持以上组合。m57 与 a54 只比较 sudden 和 lead 下的 wide 和 slow|

## 数据入口与限制

历史后轮标定（../../../unit_tests/task_p30w_s2r_impact/axle/正式/后轮.md） · 力矩报告边沿（../../../unit_tests/task_p30w_s2r_impact/axle/正式/力矩边沿.csv） · 真实双摄时钟（../../../unit_tests/task_p30w_s2r_impact/stream/正式/双路.md） · 预警提前量（../../../unit_tests/task_p30w_s2r_impact/main/预警/余量.csv）

近距场景最差的三条路线即使在目标出现时就撤销许可仍有虚拟几何相交。提前量使用已知未来时刻做反事实诊断，不进入 Agent。sector 在看过贴边多停后补测。合成目标没有碰撞反力，未建模人员伤害或真实物体识别。每组八图，不把同场对照、重跑及补测当成新增实机证据。实机独立延迟和地面接触尚未确认。不能用图上的速度或间隔作为真机许可。

用只读方式打开联合索引，以下三项分别对照近距预警、历史 16 轴及陀螺、两路实际迟到。

~~~sql
SELECT site,arm,overlap_ms,round(initial_mm,2),round(instant_mm,2),lead_ms FROM impact_events ORDER BY site,arm;
SELECT event,axis,unit,m57,a54,delta FROM impact_axis_delta ORDER BY event,axis;
SELECT session,seq,last,slack_ns/1000000.0 AS remaining_ms FROM impact_timing WHERE gap=1 ORDER BY session,seq;
~~~

## 复验与恢复

~~~bash
u=unit_tests/task_p30w_s2r_impact
"$r" check
"$r" simulate
bash "$u/main/regression.sh"
bash "$u/axle/replay.sh"
bash "$u/stream/replay.sh" check
"$r" restore
Tools/p30w_archive/p30w-backup validate
Tools/p30w_archive/p30w-backup check-all
~~~

`check` 从全程原始记录重算 256 条任务的签收、许可与几何间隙，并复跑 160 个预警分支。`simulate` 从空目录重新做三组全程、时间线校验和预警试验，比较冻结实验和收据。两者均在临时目录写结果，第一行给出路径。本轮从空目录复跑 256 条任务及 160 个短窗，与冻结记录一致，另抽查 8 条路线。重做原始双路 GPU 投递另用 `bash "$u/stream/replay.sh" gpu`，耗时随负载变化。保留前序工作树、本机运行环境、原记录和冻结策略。

回归与复跑（../../../unit_tests/task_p30w_s2r_impact/main/summary.json） · 只增回读（../../../unit_tests/task_p30w_s2r_impact/main/回读补验.json） · 源码与复验包（../../../unit_tests/task_p30w_s2r_impact/复验源码和测试.tar.gz）

恢复使用本机五个指定仿真版本、归档对象和源代码，校验索引与各页面。本轮未上传 NAS。待本机交互认证后只能向授权的图像识别 CV 部目录只增并回读。实机另需同地面同载荷两场各至少五组，第二场封存，补独立位姿、接触与相机时间分段。

## 提前量与转角

160 个制动短窗（../../../unit_tests/task_p30w_s2r_impact/main/预警提前量.html）逐格展示最近位置，初始选中 N416 限速入口。图上的车头朝右，圆盘位置来自每 0.5 ms 的仿真采样。只使用固定场景中已知的未来横穿轨迹作为诊断。

128 对相邻档位（../../../unit_tests/task_p30w_s2r_impact/main/提前量归因.csv）取同一布局、同一方案，每次将制动再提前 80 ms。固定目标轨迹，分别替换两段机身平面位置和航向角，重算整段最小间隙。按先换位置和先换朝向两种顺序取平均，两个分量相加等于间隙变化。混合位姿只用于解释几何差异，没有用来驱动仿真。

- 25/128 对的最小间隙变小。其中 21 对的位置变化有利，但角度变化造成了更大的反向变化。
- N411 原版是唯一从正变负的一对。提前 320 ms 的间隙为 3.374 mm，提前 400 ms 为 −0.512 mm。位置项增加 1.081 mm，朝向项减少 4.967 mm。毫米量级不能当作实机余量，下一轮需在入口前评估可见距离与转动轮廓。

## 本地归档目录

本地待传目录（../../../unit_tests/task_p30w_s2r_impact/main/备份目录.sqlite3） · 体量与校验值（../../../unit_tests/task_p30w_s2r_impact/main/备份目录.json） · 离线清单核对（../../../unit_tests/task_p30w_s2r_impact/main/queue.log）

可查 32 批，其中含原始记录、29 个仿真批次和两项巡检资料。按相同目标路径、大小和 SHA-256 复用对象，保留每批独立清单。387,340 条正文引用合计约 388.58 GB，目标文件 49,099 个，计入 35 个清单后约 43.66 GB。体量按空目录、十进制字节计算，不含文件系统开销。当前没有远端可用空间、已存在文件或远端回读的证明。五版恢复只覆盖联合仿真库，PostgreSQL 单场四表另验，未声称恢复了所有历史批次。

在备份目录数据库中，`objects` 提供相对目标、SHA-256 和字节数，`used` 记录各批引用，`copies` 显示引用次数。以下复查命令仅在本机读取源文件并写临时目录。

~~~bash
d=Tools/p30w_motion/s2r_impact/derived.sh
"$d" review
"$d" inventory
~~~

归档目录读取原始文件。接收边沿的压缩包在本机两个环境重压后的字节不同，已逐项核对解压内容和原始二进制。保留旧包与原摘要。原归档命令继续走专用存储环境。目录查询不能代替实际上传或 NAS 回读。

## 待统一补齐的证据

1. 新实测采用同一载荷与平地，至少两场、每场五组起身、静立 5 秒、坐下。前后保留 2 秒，第二场在模型与阈值冻结前封存。保留断流与无法分辨的指令边沿。
2. 固定侧视相机和标尺提供独立位姿，转向另加俯视。同步记录轮地接触、驱动时标和有独立变化的关节请求，区分力矩回报与机械运动。
3. 相机保留曝光、板端出队、传输起止、主机接收与解码时间。补充有标注的盲区和贴边画面，评估真实目标检测与漏报。另验在线模型调度、失联处理和人工接管。
4. NAS 需要本机交互登录并核对授权目录。只允许在 `/offline/p30w` 下新增和回读。未连接设备或 NAS，不在聊天中收集凭据。
