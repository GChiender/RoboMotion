# Agent 调度 P30W 巡检

项目总目标（项目目标.json） · 32 张巡检地图（../../../unit_tests/task_p30w_s2r_camloop/main/巡检地图.html） · 时延与停车报告（../../../unit_tests/task_p30w_s2r_camloop/main/双摄实钟.md） · 核验结果（../../../unit_tests/task_p30w_s2r_camloop/main/summary.json）

目标是让 Agent 为本台 P30W-C0-HW0D3 安排巡检顺序，在三站取证、核对设备状态、处理异常、返航并把证据与工单关联。第一阶段要求至少 30 种不同布局。当前去重索引覆盖 532 张图。在其中 32 张不同的室内地图上接入历史双摄时延，使用 MuJoCo、原机 URDF 衍生模型和 16 轴控制。混合架构与 GPTAgent 使用脚本提案，只跑离线仿真。

## 怎么运行

在本工作树根目录运行。以下命令不会连接实机。每条可以单独执行。

```bash
p=Tools/p30w_motion/s2r_camloop/replay.sh
"$p" summary
"$p" verify
"$p" replay-queue edge10 V702 V703
"$p" replay-queue native V702 V703
```

- `edge10` 假设两路出队后的总延迟只有 10 ms。前两张示例图的三站、返航、横穿和既有工单均通过。32 张中 V701、V707、V719、V721 保留原复核。交互地图默认展示这一假设。
- `native` 采用 D 场历史处理时延，第一张就返回 `REVIEW`，进程退出码 3，V703 留在待办中。`edge20` 假设 20 ms，仍然超时。对照图中能看到两种锁止的区别。
- `replay-queue` 在本地重新核对图像、动作、工单和位姿。以下 `dispatch` 则从零启动仿真，每次使用新目录。只运行与指定档位匹配的闭环。每张图的轨迹都须和已注册基准完全匹配，中途失败不会开启下一张。

```bash
p=Tools/p30w_motion/s2r_camloop/replay.sh
"$p" dispatch "$HOME/P30W-offline-$(date +%s%N)" edge10 V702 V703
```

`"$p" check` 从原始仿真文件重新渲染并检查 96 份时序和表格。`"$p" simulate 新目录 8` 重新运行 32 图、每图三档，保留全部回合。`"$p" boot verify` 复算实际开流时钟，`encoder verify` 复核轮轴与 IMU，`fault verify` 复核六图共同冻结。`prior` 后接原版参数，只复现原模型条件。首次固定时钟拒收保留在本机原固定时钟目录。首次截断脚本保存在故障源文件目录。

## 查看与恢复

本地 SQLite（../../../unit_tests/task_p30w_s2r_camloop/main/巡检.sqlite3） 中，`aisle_worlds` 查询布局，`camloop_patrol` 关联原始轨迹及前版，`camloop_visits` 定位照片，`camloop_review` 查询复核项。`camloop_fault` 记录 42 个故障与健康回合。原始文件路径相对完整工程的手动双向三圈训练目录。

```sql
SELECT site, profile, reason, fault_ms, yaw_ramp_ms, remaining_motion_ms, full_path
FROM camloop_patrol WHERE site = 'V712' ORDER BY profile;
```

回读凭据（../../../unit_tests/task_p30w_s2r_camloop/main/回读.json）记录本机内容摘要与前版锚点。执行 `"$p" restore` 可从本机归档逐层重建核对，耗时较长。此次验收由已核验的第 50 层本地检查点复建第 51、52 层，并重建当前交互地图。源码与测试另见 复验包（../../../unit_tests/task_p30w_s2r_camloop/复验源码和测试.tar.gz），依赖本机父版代码、环境与历史数据。未向 NAS 或 GitLab 写入。

## 上线前需要的证据

1. 先测真实传输、推理和队列时延。针对重开相机、积压、断帧及共同冻结做组合试验。实录时延全部超时，短时冻结有盲区。不得把预算档当成实机许可。
2. 用独立测量核对轮心与地面相对运动。按两场各至少五组采集，第二场封存，保持训练和验收分开。未验收动力学或单包时延。
3. 先在仿真中检验运动策略、视觉模型和实际 Agent 的请求、撤权与失败处置，再单独评估是否具备现场验证条件。当前不部署或操控设备。
