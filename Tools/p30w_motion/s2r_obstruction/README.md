# Agent 调度本台 P30W 巡检

项目目标（项目目标.json） · [验收结论](../../../unit_tests/task_p30w_s2r_obstruction/main/验收.md) · 交互复盘（../../../unit_tests/task_p30w_s2r_obstruction/main/受阻巡检.html） · 上版几何地图册（../../../unit_tests/task_p30w_s2r_endtour/main/环境地图册.html）

目标是让 Agent 在限定任务范围内调度 P30W-C0-HW0D3 多站巡检，记录每站证据，处理通道失效，能返航时返航，保留未完成站点。当前程序只接本地 LangGraph、MuJoCo 和冻结的策略。提案由本地规则提供，安装环境沿用原项目。没有 SDK、SSH、在线模型或硬件输出入口。

## 离线复跑

在本工作树执行下列命令。默认 auto 在已完成绕行的任务中优先复核机身净距最小的一单。每次都在新目录从初始状态开始，输出目录随命令打印。也可传入 --out 指定一个尚不存在的本机目录。已有场地从 分组明细（../../../unit_tests/task_p30w_s2r_obstruction/main/评估/工单.csv） 或交互页选择。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_obstruction/replay.sh
"$p" summary
"$p" view
"$p" patrol
"$p" patrol Z402 --mode normal
"$p" patrol W132 --mode detour
"$p" patrol all --mode all --workers 12
```

最后一条运行推荐组的全部 180 单。normal 通行，detour 首站读到临时封路，blocked 下一站封闭，isolated 同时切断回程，occluded 首站标牌遮挡，reject 出发前路线不通。schedule.json 记录任务表，results.json 中 exact 仅表示轨迹与事件摘要复现一致。按 outcome、visited、unvisited、home 分辨整单完成、部分完成、待人工复核和从未出发。回执失败不会自动重试上机。

| 检查 | 命令 |
|---|---|
|从首帧重算三组原始记录并逐表比较| `"$p" check 8` |
|核验索引、恢复、站点、任务和测试凭据| `"$p" verify` |
|临时目录复原第 66、67 层索引与页面，依赖保留的第 65 层恢复基线| `"$p" restore` |
|全套回归留证| `bash unit_tests/task_p30w_s2r_obstruction/main/regression.sh` |
|查询逐图三组结果| `sqlite3 -readonly unit_tests/task_p30w_s2r_obstruction/main/巡检.sqlite3 'SELECT * FROM barrier_pairs WHERE mode="detour";'` |

## 实现和证据

- [冻结](lock.py)与[来源](source.py)绑定旧地图、模型和任务。每单由 [Agent](agent.py) 选择，再由 [Job](route.py) 将路线分为最长 2.8 m 的小段，逐段发放本地执行许可。原图的首段预案固定。收到封路标牌后，在更新的地图上重新计算站点顺序与回程。分支结果不送给识别器。
- [连续执行](run.py)保持同一台 [MuJoCo 机器人](world.py) 和时钟，姿态、驱动器和关节在撤单后不复位。原机 URDF 的派生模型使用 fit1、平地、固定参数。20 ms 控制周期内 40 个积分步。等待或回执不意味着关节卸力。推荐组加载已有的到位策略并使用[附加停稳观察](settle.py)。
- [相机](optic_camera.py)投影合成电子标牌，[识别器](optic.py)只看 RGB，[三帧复核](optic_gate.py)需稳定停靠。首站使用固定地图和标牌版本。每帧延迟 100 ms，0.2 s 内采三帧。125 ms 约束只作用于每帧判读。最后曝光到路线决策相隔 400 ms。其它任务牌也是合成点检图。没有把真实双摄在线接入本轮控制。
- [证据复核](review.py)按轨迹、回执、入口策略和图像重算。[扫掠净距](clear.py)使用 0.994 × 0.616 m 矩形、20 ms 位姿和最短角插值。不含腿轮伸展、真实地图误差和未知段内扰动。
- 数据结构与恢复（../../../unit_tests/task_p30w_s2r_obstruction/main/复现.md）列明各列含义。barrier_jobs 为工单，barrier_receipts 为逐步到位检查，barrier_axes 为 16 轴，barrier_track 为页面轨迹，barrier_reference 关联上轮几何预案，barrier_record 关联归档证据。barrier_physics 和 barrier_joints 单独保存历史实机校验。

分组的原始基线运行器在联锁拒绝后会抛错。冻结结果如实计失败，借助 settle.execute 在同样的拒绝点记录证据。主程序 patrol 仅使用延长观察组。复现源码包须配合同一工作树、外部基础依赖和未改动的历史封存使用。
