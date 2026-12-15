# 让 Agent 调度 P30W 巡检

打开 32 张地图（../../../unit_tests/task_p30w_s2r_impulse/main/巡检地图.html） · 实录双摄与陀螺（../../../unit_tests/task_p30w_s2r_impulse/main/驱动分离.html） · 动力学和巡检报告（../../../unit_tests/task_p30w_s2r_impulse/main/驱动分离.md） · 项目目标（项目目标.json）

项目目标是让 Agent 调度这台 P30W-C0-HW0D3，按工单到站识别、保存证据、处理异常、返航归档。当前只在本地 MuJoCo 中运行。两条路线均使用 LangGraph 与固定脚本提案，混合架构和 GPTAgent 各 16 个工单。未调用在线模型或连接实机。

## 先看哪一张

在巡检地图选择 K610，单击右侧合成照片可跳到该站拍照时刻。下方九张图逐列比较同一时刻的前摄画面。再切换到 K603 查看正常完成的轨迹。目录累计 500 张不同几何布局，本次复跑其中 32 张。额外轮轴延迟 4 ms 的一组全部完成三站与返航，原时序、4 ms、5.5 ms 三组都通过的有 31 张。

K610 在 129.3、129.8、129.9 秒出现三张未知。重新分类全部 27,514 帧，三个原始画面最右侧 12 列中有 11、10、10 列在六个采样位置变化很小，触发图像复核。改为全高比较会消除这三次触发，也会漏掉两个合成遮挡对照。三组控制指令从 17.2 秒开始不同，129.9 秒时机身姿态相差约 11°。保留原判据和复核状态。见逐帧与遮挡对照（../../../unit_tests/task_p30w_s2r_impulse/main/K610.json）。

## 在工作树根目录运行

```bash
p=Tools/p30w_motion/s2r_impulse/replay.sh
"$p" replay-queue K603 K615
"$p" dispatch K603 K615
"$p" dispatch K610 K603
```

前两条应为 COMPLETED。第三条预期返回 3 和 REVIEW，K603 保留为待办。可选 K601 至 K632，单队列不得重复。replay-queue 从存档核验三组工单，dispatch 从初态重算 4 ms 组并核对冻结签收证据，另两组取存档。提案、任务点、截止判据与几何均固定。新增环境须另做验证，当前程序没有实机执行入口。

## 复算

```bash
p=Tools/p30w_motion/s2r_impulse/replay.sh
u=unit_tests/task_p30w_s2r_impulse
"$p" verify
"$p" edges
"$p" simulate 6
"$p" check 8
"$p" atlas
sha256sum --quiet -c "$u/SHA256SUMS"
```

- verify 核对工单、时钟、数据库、两份交互页和 K610。edges 从三组帧复核未判定画面，保持原评分。
- simulate 在临时目录重算 20 种时序、6,363 次轮目标更新、36 组整段结果及 576 条逐轴指标并与保存文件逐字节比较。历史两场仍用于开发。加 4 ms 后短窗误差下降，C 场其余六段的整段轮速误差由 1.095 增至 1.117 rad/s，保留原时序。真实驱动延迟仍待独立测量。
- check 从 32 组候选轨迹与图像重新评分。若需完整重跑，可用 `"$p" patrol "$PWD/全新目录" 8`，仅接受不存在的目标目录。重新建模或改权重另存新版本。
- atlas 从本机增量取本轮轨迹和照片，并读取前两版冻结的 K610 原帧。还可单独运行 echo verify、hold verify、sight verify、lens verify 复核各专题。

## 查询、备份与恢复

巡检数据库（../../../unit_tests/task_p30w_s2r_impulse/main/巡检.sqlite3） 中的路径相对于本台设备的手动双向三圈仿真实验根目录。以下查询可在 SQLite 只读模式使用。

```sql
SELECT site, proposal, approved, rejected, home_mm FROM ip_patrol ORDER BY approved, site;
SELECT site, station, receipt_mm, drift_mm, snapshot FROM ip_visits WHERE site='K610';
SELECT clip, axis, lag, tau, unit, rmse FROM ip_axes WHERE clip='D7' ORDER BY axis, lag, tau;
SELECT session, lag, tag, count(*) FROM ip_register GROUP BY session, lag, tag;
```

增量回读（../../../unit_tests/task_p30w_s2r_impulse/main/回读.json） 从核实的第 47 层检查点复建到 49 层。新增 1,281 个路径，合计 162,276 个路径。巡检库和双摄复核页的重建哈希与原件一致。另用 atlas 重建地图页。完整恢复检查用 `"$p" restore`，需要历史记录和父层备份。源码包只含本轮实现、测试与精选证据，依赖本机环境、原机模型、策略、历史版本和原始采集。

备份目录（../../../unit_tests/task_p30w_s2r_impulse/main/备份目录.json） 核对本机多批内容。验收详情（../../../unit_tests/task_p30w_s2r_impulse/main/summary.json） 记录测试、恢复和未完成项。NAS 待本机认证，只向授权的图像识别 CV 部目录新增和回读。尚未验证远程恢复。

下一步先冻结未见过的布局与匹配视角的边缘遮挡对照，另核实保持阶段腿端运动和轮地接触。独立动力学验证需要相同平地与载荷的两场新实录，每场至少五组起身、静立五秒、坐下，前后各保留两秒，第二场封存至模型冻结。参见[上一版](../s2r_driveclock/README.md)和候选实录复核（../../../unit_tests/task_p30w_s2r_driveclock/admit/正式/报告.md）。

全库目录校验涵盖 62 批、124,584 个不同本机数据对象。第一次顺序读取中断，改用并行散列并检查各文件读取前后的设备号、索引节点、大小和时间，再完成全部清单与数据库核对。需重新生成目录时，可在本机工程根运行以下命令，输出到新的临时目录。

```bash
dest=$(mktemp -d)
PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m s2r_impulse.inventory "$dest/备份目录.sqlite3"
```

本次数据库和页面校验依据见本机恢复记录（../../../unit_tests/task_p30w_s2r_impulse/main/地图回读.json）。K610 追加复核与交互地图保存在工作树和复验源码包，地图重建还依赖两版历史原帧。
