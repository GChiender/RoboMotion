# P30W 离线巡检与双摄时间预算

项目目标（项目目标.json） · 交互时限（../../../unit_tests/task_p30w_s2r_linkbudget/main/巡检时限.html） · 巡检复核（../../../unit_tests/task_p30w_s2r_linkbudget/main/巡检复核.md） · [验收与恢复](../../../unit_tests/task_p30w_s2r_linkbudget/main/验收.md) · 地图（../../../unit_tests/task_p30w_s2r_gapstudy/main/巡检地图.html）

项目目标是由 Agent 安排本台 P30W-C0-HW0D3 巡检，逐站取证，异常转复核，完成后返航。当前入口只使用 MuJoCo。模型为原机 URDF 衍生的 SR9，运动策略为 C05_v100。混合架构和 GPTAgent 都使用脚本提案。每个地图独立初始化，未验证地图间通行、在线大模型、真机部署或现场识别。

## 先看结果

打开交互时限页面。上方选择 D 场历史、瞬时处理、旧的 20 ms 假设和新预算，拖动时钟相位查看后续 5293 次交接中有多少次超时。下方固定使用预算方案，逐图比较正常与迟到。旧地图展示几何与前版故障，当前试验数据以本轮页面为准。

- `native` 代表 D 场同一次实机采集的估计时延。默认排单会在第一单转复核，后 27 单待办。
- `budget` 代表假设的双摄出队、传输、完整判定分别用 45、20、50 ms。该目标通过全部 32 个物理对照。B 的高帧率记录仅有前摄，V10 终判 4608 次未达到 50 ms。当前不能按此条件在真机上运行。
- `late` 在预算组把第 357 对判定推迟到 35.260000001 秒，检验刚好错过回调的情况。与退回预热、失联等情况分开处理。帧的采样时标和原有时限保持不变。

## 本机命令

在当前工作树根目录设置入口。下列命令可单独调用。V701、V707、V719 和 V721 只用于离线物理评测。其他 28 张图在一个队列中每图最多一单。

```bash
p=Tools/p30w_motion/s2r_linkbudget/replay.sh
"$p" schedule native
"$p" schedule budget
"$p" sequence V702=budget V703=late V704=budget
"$p" dispatch "$HOME/巡检双摄-$(date +%s%N)" V702=budget V703=late V704=budget
```

schedule 和 sequence 使用已核对的记录。dispatch 实际启动本机仿真，并将结果与封存试验比对，目录必须是新路径。为验证第二单迟到前的状态相同，会先重算它的完整正常对照。它不算另一张地图或另一项业务工单。回执返回 0 表示全部模拟任务完成，3 表示进入复核，2 或其他非零值可表示输入或程序出错。请核对 state、results、pending、error。这些命令只读取历史数据和运行本机模拟器。

## 重建和校验

- `"$p" verify` 校验测试日志、时序、物理轨迹、调度与恢复证据。使用本机 p30-sim2sim 环境。
- `"$p" check` 从试验文件独立重评像素、观测时刻、16 轴命令、姿态和站点，逐文件比对评分、28 个故障位次和另外两组队列、各段时序与历史推理代入值。
- `"$p" simulate "$HOME/双摄全批-$(date +%s%N)" 8` 从头计算 32 条预算、2 条恰好交接、32 条晚到轨迹后复评。队列环节仍调用同版已校验记录。新目录需另留约 2 GB。
- `"$p" speed verify` 重算推理统计。实测机器负载会影响耗时，无需重跑 GPU 即可复核该表。`"$p" source verify` 核对 B 和 D 的原始记录。`"$p" prefix verify` 重建策略前史取样及 C、D 差异。
- `"$p" view` 复算交互页，`"$p" restore` 在临时目录从前序第 56 层检查点恢复第 57、58 层，核对数据库和页面。使用本地只追加存储、采集原件、历史工作树和同一软件环境。未完成空机或 NAS 恢复。
- 前序运动对照入口为 `"$p" prior check`，说明见[动作与实机对齐](../s2r_support/README.md)。

本地项目库（../../../unit_tests/task_p30w_s2r_linkbudget/main/巡检.sqlite3）含 532 张图、历史物理试验和当前时序。bgt_link 关联正常和超时的两条轨迹，bgt_bound 保存逐对预算，bgt_critical 查风险点，bgt_queue 查各队列中止位置。下列示例适合只读连接。

```sql
SELECT site, label, round(home_mm, 2) AS home_mm, zero_ms, round(yaw_deg, 2) AS peak_turn
FROM bgt_link ORDER BY peak_turn DESC LIMIT 5;

SELECT seq, round(after_dq / 1e6, 3) AS time_left_ms,
       round(worst_slack / 1e6, 3) AS reserve_ms
FROM bgt_bound ORDER BY after_dq LIMIT 5;
```
