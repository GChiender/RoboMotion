# 本机 P30、Go2 训练资产与 P30W 的兼容性

2026-12-13 · 只读盘点。桌面两处工程中没有找到能直接接收本台 P30W 16 轴动作的已验证 PPO 检查点。机身节拍同为 20 ms 的模型，输入历史、关节顺序和轮速语义仍不同。没有加载权重、解包、训练或连接硬件。

## 检索范围与数量

逐文件索引（inventory.csv）由 inventory.py（inventory.py） 扫描 `$HOME/Desktop/RobotRL` 与 `$HOME/Desktop/RLTest`。首列是绝对路径，每行一个文件。总计 20,361 项，其中 3,525 项计算 SHA-256。名为 model_N.pt、teacher_N.pt、best_N.pt 的 1,728 个检查点候选有 1,703 种文件摘要。重复的发布副本与原目录分别保留。文件数和独立实验数不同。

|机型归属|检查点候选|不同检查点摘要|导出候选|其他权重或状态|
|---|---:|---:|---:|---:|
|P30|1,556|1,531|356|37|
|Go2|143|143|4|2|
|Go2 / P30 共用或未定|4|4|0|0|
|B2 候选|21|21|2|0|
|Pegasus|4|4|4|0|
|第三方参考|0|0|0|5|

P30 的 1,556 项由 p30_3588_lab 的 1,394 项、RLTest/p30_proprio 的 149 项、go2_rl_lab 内 P30 混合地形的 6 项、后空翻评估的 2 项、桌面发布副本的 5 项构成。Go2/P30 共用目录中 4 项为吞吐量测试，来源配置指向旧 Go2 路径，单列保留。导出候选包含 .onnx 和 policy.pt，其他权重含初始状态和搜索记录。文件名只作候选线索，不能说明每份都是 PPO 或训练已完成。12,950 份数组主要位于仿真测试目录，来源应逐批核实。

脚本筛选模型、检查点、归档、训练与评估日志、配置、数组、程序和视频等。跳过隐藏目录、符号链接、字节码、部分外部代码快照、无关的 xingcheng 机械臂任务。未递归查看压缩包。机型按路径和项目证据归类，未确认者留在候选项。额外按路径在 `$HOME/IsaacLab` 查 P30 和 yunkuo，未发现匹配的自有任务。该结论限于上述范围。

## 接口核对

|来源|策略输入|输出|适用范围|
|---|---|---|---|
|本台 P30W C0 HW0D3 默认行走网络|当前 53 维，历史 53 × 5，20 ms|前 12 关节位置，后 4 轮速度|原厂推理与同指令仿真基准。目录内只有配置与 ONNX|
|RobotRL/p30_3588_lab|P30 C0 HW0D1，47 × 5，含步态相位，20 ms|12 腿位，按髋、大腿、小腿分组|可参考训练流程。ContextPPO 还要求 241 维 critic|
|RLTest/p30_proprio|P30 C0 HW0D1，45 × 10，critic 239，20 ms|12 腿位|独立的非对称 PPO|
|RobotRL/go2_rl_lab 中 p30_mixed_moe_cts|P30 C0 HW0D1，10 帧，按字段拼接，20 ms|按腿排列的 12 个位置动作|与同目录 Go2 训练分开。名称含 100k 的目录中只查到 model_0.pt 和 model_500.pt|
|RobotRL/go2_rl_lab 中 go2_mixed_moe_cts|Go2|未核定 P30W 对应通道|跨机型参考|

- 原机 policy.yaml 第 3–33 行（$HOME/Workspace/RoboDog/实验/P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_policy/robot/P30W/C0/HW0D3/locomotion/default/policy.yaml）给出 16 轴、位置和速度动作增益。现有[推理适配第 78–118 行](../../task_p30w_sim_real/interactive/policy_input.py)按机身角速、重力投影、12 腿相对位置、16 轴速度、前次 16 维动作和 3 维命令组帧。历史填充和板端实际用到的平滑指令仍须核实。
- P30 3588 部署约定第 2–33 行（$HOME/Desktop/RobotRL/p30_3588_lab/source/p30_3588_lab/p30_3588_lab/contract.py）、ContextPPO 第 81–82、112–152 行（$HOME/Desktop/RobotRL/p30_3588_lab/source/p30_3588_lab/p30_3588_lab/context_ppo.py）、critic 第 107–112 行（$HOME/Desktop/RobotRL/p30_3588_lab/source/p30_3588_lab/p30_3588_lab/tasks/env_cfg.py）。训练还用了机身线速度、地形高度与足端接触。
- P30 本体感知第 98–101、127 行（$HOME/Desktop/RLTest/p30_proprio/README.md）、MoE-CTS 第 166 行（$HOME/Desktop/RobotRL/go2_rl_lab/README.md）、P30 混合地形第 4、104、799–980、1517–1544 行（$HOME/Desktop/RobotRL/go2_rl_lab/logs/rsl_rl/p30_mixed_moe_cts/2026-11-23_17-27-53_p30_100k/params/env.yaml）。

## 发布副本与原始训练目录

以下五份发布检查点与 `$HOME/Desktop/RobotRL/p30_3588_lab/logs/` 下同名文件逐字节 SHA-256 一致。部署包名称不代表真机评估通过。

|RobotRL 中发布目录|文件|logs 下训练目录|
|---|---|---|
|P30_新版行走策略_v14_11000/训练检查点|model_10999.pt|2026-11-24_19-33-02_999379_terrain_contact_v14_rough|
|P30_前脚抬高_v15_仿真结果|model_11150.pt|2026-12-06_20-35-22_836873_front_swing_v15_rough|
|P30_后腿抬高_推荐仿真策略|model_11540.pt|2026-12-07_01-09-43_918528_hind_swing_v16b_rough|
|P30_续训_v16c_仿真对照|model_11550.pt|2026-12-07_03-01-12_153932_shin_peak_v16c_rough|
|P30_后腿抬高_v16d_仿真结果|model_11610.pt|2026-12-07_07-51-51_628660_rr_profile_v16d_rough|

另有 P30_model_30000_真机部署包（$HOME/Desktop/RobotRL/P30_model_30000_真机部署包/policy.yaml），其接口亦为 12 个位置关节。目录内找到了 ONNX，未见同名训练检查点。

## 与实机数据的结合边界

1. 以原始时间戳对齐 IMU、反馈、MIT 和实际仲裁命令。缺失和模式切换处断开五帧历史。可以按配置从活跃 MIT 目标反推近似动作，不能由此恢复采样时的动作分布或旧策略对数概率。
2. 先用独立实录验证延迟、轮速、偏航和控制目标复现。需要行进转弯半径时，还需带前进与旋转的完整轨迹和可信平移观测。原地转向数据只能约束其覆盖的动作。
3. 可将合格实录用于模型辨识、离线策略拟合或独立验证。P30W 要单列 16 轴环境和策略接口。现有 ContextPPO 更新使用当轮完整轨迹、旧策略对数概率、价值、优势和回报，普通实机遥测不能直接作为这批训练样本。

## 重跑

在当前工作树根目录执行。程序只替换自身的 inventory.csv。复扫后按新文件重新统计，本文为本次快照。

```bash
$HOME/miniconda3/envs/p30-sim2sim/bin/python -B unit_tests/task_p30w_rl_data/ppo/inventory.py
```
