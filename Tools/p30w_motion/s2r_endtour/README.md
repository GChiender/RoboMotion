# P30W 的 Agent 巡检

项目目标（项目目标.json） · [验收](../../../unit_tests/task_p30w_s2r_endtour/main/验收.md) · 地图册（../../../unit_tests/task_p30w_s2r_endtour/main/环境地图册.html） · 连续返航（../../../unit_tests/task_p30w_s2r_endtour/main/长程返航.html） · 数据解释（../../../unit_tests/task_p30w_s2r_endtour/main/巡检对照.md）

本台 P30W-C0-HW0D3 的工程任务以 Agent 接单、校验计划、巡检三站、取证、遇阻处置和返航为主。验收分几何调度、连续动力学、独立实机三项。前两项在既有场景做回归，第三项仍需独立实测。程序只运行本地模拟，不接受设备地址，不会连接机器狗。

## 离线调度

从工作树根目录启动，使用已有 p30-sim2sim 环境。无需在终端输入设备密码。前两条命令会重新调用本地巡检引擎，输出与已核验的事件、路径、站点和结果逐项比较。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_endtour/replay.sh
"$p" patrol F01 --mode detour
"$p" patrol --families 30 --mode all
```

|命令|内容|
|---|---|
|`"$p" patrol V708`|按场地号跑单图正常三站任务。省略场地时选 F01|
|`"$p" patrol --families 123 --mode all`|每类按形状摘要稳定选一张图，共 615 单|
|`"$p" atlas`|复算全部 532 图、2,660 单和精细网格补查，核验 19 份资料|
|`"$p" gallery` 和 `"$p" view`|输出两份可用浏览器打开的本地 HTML 路径|
|`"$p" screen`|对上一轮因图像时钟耗尽的路线，按首轮耗时、时长合同和余量选取重试场地|
|`"$p" screen --minutes 15`|缩短到 15 分钟，预期返回 REVIEW 和退出码 3，无符合条件的重试路线|
|`"$p" summary`|32 图连续回归统计|
|`"$p" check 8`|从 35 场物理原始记录复算七张表及汇总，重新渲染、核对所有双摄帧|
|`"$p" certify`|逐个控制周期核对许可、限幅、超期、已撤销请求及两轮回执|
|`"$p" clock` 或 `"$p" motion`|复核 20 分钟时钟或 728 条动力学回放|
|`"$p" verify`|核验正式数据、两份页面、SQLite、控制证据、分组清单与测试记录|
|`"$p" restore`|在临时目录从上一层恢复基线及本地增量重建 SQLite 和两份页面|
|`"$p" originals`|另行完整回读 44,802,186,260 字节本机实录，需同量级可用空间|

五种模式为 normal 正常巡检、detour 途中堵路、blocked 第二站封闭、isolated 同时失去回程、reject 已知不通而拒绝派单。all 依次跑五项。新结果可保存在专用目录。输出目录须为尚不存在的本机绝对路径。

```bash
dest=$(mktemp -d)
"$p" patrol --families 30 --mode all --out "$dest/几何巡检"
"$p" auto "$dest/自动重试"
```

自动重试使用上一层 32 图数据，排除 4 张对照图，在符合约定时长的 13 张未完成图中优先重试耗时最长者 V708。单独指定用 `"$p" replay "$dest/单图" V708`。自动重试有独立的模拟过程，并在模拟结束后重算双摄。未完成或不满足条件时返回 3。若只想跑一张指定动力学图，可用 `"$p" physics "$dest/物理" V702`，范围 V701 至 V732。各图不会通过网络切换现场位置。

## 使用范围

- 532 个几何场地已有 123 种类别。检查新障碍、整段净空、最短站序和断路后的撤单与重派。二维引擎使用逻辑时钟，时长不能用于估算实车速度。
- 双轮回归使用其中 8 类 32 图，原地图、控制器、URDF 衍生模型和先前策略保持不变。混合架构与 GPTAgent 都使用本地脚本提案。第二单要求首轮三站取证、到家、静止、重新观察。按首轮实耗另计 3.2 秒交接及 10 秒余量。新输入的有效期仍为 250 ms，超期后停下。此轮测试了视觉断流，没有测在线 GPT 断联后的实机蹲下动作。
- 识别计时是单工作站测得的同一条连续记录，每张图各用一次。旧 JPEG 循环，未复制时延。站点图像为模拟证据。未训练新权重、未部署模型、未操作设备。
- 全套复算需原工作树、完整检出历史实录、仿真环境、原 URDF 及前层证据。源码增量包不包含实机视频或基础环境。

## 索引及恢复

数据库位于 `unit_tests/task_p30w_s2r_endtour/main/巡检.sqlite3`。以下为只读查询。

```sql
SELECT family, COUNT(*) AS maps, SUM(outcome='complete') AS completed
FROM lasting_route WHERE mode='detour' GROUP BY family ORDER BY completed;
SELECT site, prior_orders, complete, stations, end_ms, second_mm, second_deg
FROM lasting_map ORDER BY end_ms DESC;
SELECT site, job, axis, peak_speed, peak_kp, peak_kd
FROM lasting_axes WHERE arm='full' AND site='V708' ORDER BY job,axis;
SELECT sid, chain, topic, packets, late, host_late FROM lasting_streams;
```

按地图跨表关联使用 site 和 mode，物理回归按 site 和 arm 关联，按工单再加 job。实录按 sid、chain 和 topic 关联，不要把并行链路合计当作独立样本。交接和返航按时间从原始轨迹计算。地图册和连续返航页面均可从恢复后的数据树重新生成。本轮扩展本地 SQLite，不更改 PostgreSQL 服务和 API。

群晖尚待本机终端认证。实录镜像在 `~/.local/share/robodog-p30w-offline/recordings-20261212-01`，清单及恢复范围见 原始镜像（../../../unit_tests/task_p30w_s2r_endtour/main/原始恢复/回读.json）。旧归档入口见备份说明（../../p30w_archive/README.md）。新增 4,208 份的 64 批只增演练在本地完成，D 场沿用既有清单。补传入口为本包的 supplement.py，仅在另行进行真实备份时显式从本机终端调用。默认巡检、验收、恢复和演练均不会调用上传。远端必须核实 NAS 证书和用户指定的图像识别 CV 部现有根目录，不创建上级，不覆盖同名冲突，不写 /homes。待传表和本地演练不算远端回执。
