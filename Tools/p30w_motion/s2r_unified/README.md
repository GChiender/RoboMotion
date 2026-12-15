# P30W 巡检与运动校验

工程目标（项目目标.json） · 巡检实测与仿真对照（../../../unit_tests/task_p30w_s2r_unified/main/联合复核.md） · 交互地图（../../../unit_tests/task_p30w_s2r_unified/main/巡检地图.html） · 恢复与站点（../../../unit_tests/task_p30w_s2r_unified/main/恢复/巡检/等帧.csv）

在本工作树根目录执行下列命令。所有入口只运行本机离线仿真与证据校验。保留正在使用的 p30-sim2sim 环境和已装原机策略。没有设备驱动连接、在线模型调用、权重更新或真机许可。

```bash
p=Tools/p30w_motion/s2r_unified/replay.sh
"$p" summary
"$p" schedule
```

默认读取本台 P30W-C0-HW0D3 的历史 D 场时延，第一单在 140 ms 超时，留下 27 单。退出码 3 表示转人工复核，2 表示输入或证据问题。各命令单独执行。多地图工单独立初始化。

## 核对哪条路线

| 命令 | 结果 |
|---|---|
| `"$p" schedule clean` | 假设双侧在 20 ms 内到齐，初版到第 5 单 V706 遇静止误报 |
| `"$p" schedule pauseC` | 同一假设下，等新图的候选完成 28 单 84 站 |
| `"$p" schedule pauseR` | 恢复前冻结后摄。首单复核，其余仍在队列 |
| `"$p" replay-queue odd V702 V703` | 原七档漏报会照原回执完成。这个反例不能作为放行依据 |
| `"$p" replay-queue seven V702 V703` | 扩展周期后首单停止 |
| `"$p" dispatch "$HOME/p30w-$(date +%s%N)" pauseR V702 V703` | 另建目录，从物理引擎重新运行并校验原回执。不得指定已有目录 |

在交互地图上选择 V702 的七档重编码与七档复测，拖动时间轴比较指令、陀螺和重复证据。再看 V706 正常对照与等待结果（../../../unit_tests/task_p30w_s2r_unified/main/恢复/巡检/等帧.csv）。地图呈现前 448 回合，另 64 回合见此表。每个界面的历史时延与假设时延分开。

## 复算与数据

- `"$p" verify` 核对当前表、原始轨迹、恢复记录和测试日志。`"$p" check` 从保存的原始图像、回调、陀螺、速度和 16 轴 MIT 重算 512 回合及相关时钟区间。`"$p" atlas` 用原轨迹重建并核验页面。
- `"$p" simulate "$HOME/p30w-batch-$(date +%s%N)" 8` 新建目录、八进程重跑所有任务，需保留数 GB 空间。复算、重渲染和重新仿真是三个不同步骤。
- `"$p" periodic verify` 重读 7 场原始包。`"$p" pipe verify` 核对各侧交接。`"$p" motion verify` 重算 C 场冻结候选和 D 场回归。`"$p" real verify` 从原 JPEG 重新核对视觉。首次复算均已与原件比对。
- 本地 SQLite 索引（../../../unit_tests/task_p30w_s2r_unified/main/巡检.sqlite3）包含 unified_patrol、unified_miss、unified_restore、unified_clock_links 等视图。时间窗（../../../unit_tests/task_p30w_s2r_unified/main/时钟/动作时钟.csv）按同连接段板时对齐。原始消息中的样本顺序不能当作 IMU 硬件计数器。
- `"$p" restore` 仅从本机校验过的第 52 层检查点继续回读三个增量，临时重建数据库和页面并核对摘要。恢复依据（../../../unit_tests/task_p30w_s2r_unified/main/回读.json）和本地清单（../../../unit_tests/task_p30w_s2r_unified/main/备份目录.json）记录本地覆盖范围。运行依赖本地原始采集、模型、已安装环境、历史检出与检查点。增量源码包本身不能替代这些依赖。NAS 没有上传与回读凭据。

## 复核依据

主试验按[登记](../../../unit_tests/task_p30w_s2r_unified/main/plan.md)运行。首次静止等待预跑的新增记录在父进程为空，修订后从仿真工作进程记录并整组重跑，见修正说明（../../../unit_tests/task_p30w_s2r_unified/main/record.md）。正式复验使用 resume、expand 两个入口。工作树的记录只供离线研判。D 已用于历史评估，缺少两次独立开机、外部位姿真值与第二场封存。随机编码、分段延迟、板端周期异常均未解决。保留 SR9 和全部旧队列排除，暂不进入真机巡检。

## 查询这台设备的具体记录

```bash
p=Tools/p30w_motion/s2r_unified/replay.sh
"$p" site V706
"$p" motion-window D1
"$p" window D1 1797070193253121179 1797070193253121180
```

第一条查询返回 16 个试验条件、原始路径、回执和上一版复核状态。第二条返回 D 场整段时钟、四转 12 个边沿及对应缺口。第三条检查给定板端纳秒范围与同一连接段的异常时间区间是否相交。board 使用板时差，rx 是按同一对消息定位的主机收包异常。输出的 shard 和 line 对应原始采集分片和行号。该示例以一个纳秒的窄窗查相交，不代表传感器能达到纳秒精度。所有查询只读，不能授予执行许可。
