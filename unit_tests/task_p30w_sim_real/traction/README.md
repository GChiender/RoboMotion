# P30W 驱动与接触的离线对照

**查看已有行走策略**可以直接在 Ubuntu 桌面运行以下命令。默认自动演示，加 `--manual` 从手动模式开始。键位见[实时查看](../运行说明.md#sr10-实时查看原厂行走策略)。这是 SR9 物理模型上的原厂 ONNX 实时推理，和下方转向诊断的行走、站姿切换条件不同。窗口不会回放视频或写入录像。

```bash
~/Workspace/RoboDog/unit_tests/task_p30w_sim_real/interactive/policy_live.py
```

SR12 结果（$HOME/Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/转向接触与制动复验/转向接触与制动复验.md） · 方案汇总（$HOME/Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/转向接触与制动复验/方案汇总.csv） · 逐轴误差（$HOME/Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/转向接触与制动复验/逐轴误差.csv）

## 已存结果回读

从当前工作树根目录运行。只使用旧 C 的四次中止转向，不访问设备、网络或其他场次。四段均为开发数据。回读验证数值一致性，不能推导真机精度达标。

```bash
cd $HOME/Workspace/RoboDog/unit_tests/task_p30w_sim_real/traction
export OPENBLAS_NUM_THREADS=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
"$py" -B actuator_audit.py verify 6718fcdcb176e1f5dd48148ecd9eef6588b221623bf03d45b1cc2f52898c7f3d
"$py" -B sampling_audit.py --check
"$py" -B rolling_audit.py --check
"$py" -B verify_servo.py
"$py" -B servo_tables.py --check
```

完整复算时分别给两个脚本传入尚不存在的输出目录。公共时钟脚本固定比对原来的“驱动与接触”合约。两个脚本都要求保留旧 C 原始归档和 SR11 结果。以下只在本地新目录保存数组和数值表。

```bash
out=$(mktemp -d)
"$py" -B servo_run.py "$out/native"
"$py" -B servo_grid.py "$out/grid"
```

## 数据与时间口径

- 轮轴力矩回读（actuator_plan.md）、关节采样相位（sampling_plan.md）、轮地几何（rolling_plan.md） 分别检验反馈值的含义、输入时刻和运动分解。四段均保留原中止状态。使用板端纳秒时间，绝对时刻用 int64。
- 驱动与接触（servo_plan.md） 共 12 × 4 条。所有条件复用 SR11 固定的 SE2、原厂策略、推理时间、已有髋轴延迟与初始状态。预热之后的实测观测和 MIT 对策略不可见。原生 NPZ 的 ticks 和 contact_ns 以实机参考时刻为零。raw 与 applied 都按策略轴序，按髋、大腿、小腿、轮分组，每组 FL、FR、RL、RR。raw 为原推理输出，applied 为模型作倍率处理后的下发值，仍需排队。生效时刻等于 ticks 加各轴延迟，髋 4 ms，轮见配套 JSON 的 descriptor.recipe.lag_ms，其他轴 0。触发前用前置 MIT，严禁补首帧。
- 公共时钟（grid_plan.md） 6 × 4 条。base、mid、lag 为原倍率，延迟分别是 0、4.5、6 ms，另有半倍率三组。t 为共同积分时刻，stamps 含前置历史，on 是逐轴生效时刻，三者相对 JSON 的 anchor_ns。cmd 为原推理输出。model_mit 和 on 均为动力学顺序，每腿髋、大腿、小腿、轮，腿序 FL、RL、FR、RR。时刻 i 关节 j 的实际模型指令为 `model_mit[source[i,j],j]`。全部关节都按该索引重建扭矩并核对实际积分器，绝对误差上限 1e−10 N·m。模型采用的时差不代表独立测得的实际执行器时延。
- 两套 NPZ 的 imu_ns、state_ns 分别为 IMU 和关节采样相对时刻。sim_q、real_q 各 12 列，仅腿位。sim_wheel、real_wheel 各 4 列，单位 rad/s。逐轴表轮位为空，tau 仅为回读与仿真之差。末角取末 500 ms 中位数。报告中的首次静止时刻从上层回零算起，检测窗口长度另计。
- 原生 forces 每行依次为模型轮面滑动系数、其他机体与地面接触的法向力和、四个轮的法向合力、四个轮各接触切向力模长之和。轮序 FL、RL、FR、RR，单位 N。已核对实际轮地接触维数为 3、有效系数等于该轮面系数。每 5 ms 采样，法向力大于 1 N 计为有效。短窗可能不足以估计分位数。电机功用积分步起点的扭矩与轮速相乘积分，阻尼耗散用阻尼系数乘轮速平方积分。

## 验收

- 驱动 RED 5 项（../evidence/20261212T085930273682Z-e12603902c0942528206dbc50de55fc0/summary.json） 预期失败，GREEN 5/5（../evidence/20261212T090029335529Z-0d92166d51434679885d9009a3f56aaa/summary.json）。公共时钟 RED 3 项（../evidence/20261212T090325013476Z-28590796f55b4d7e8b2bbc3b2bd3d8ba/summary.json） 预期失败，GREEN 3/3（../evidence/20261212T090355004321Z-7a47c5db56ac42eab9b533cd140b12c6/summary.json）。
- 原生 48 条（../evidence/20261212T090142862965Z-8ed1c5ed9248482892b7399192757f3b/summary.json） 和 公共时钟 24 条（../evidence/20261212T090359798282Z-33c3630b60f24f53bbf6df9cd30d02fa/summary.json） 闭环全部重放一致。产物回读 4/4（../evidence/20261212T090511433820Z-908aa81357c649cd9e784b3f94037768/summary.json） 检查文件摘要、16 轴 RMSE、延迟生效顺序、干预前状态与接触。18 组均未通过转向开发筛查。
- 仿真相关 207/207（../evidence/20261212T090402469702Z-4688ec8a95d640b6aef2b920477c0baf/summary.json） 与 采集相关 105/105（../evidence/20261212T090432439177Z-a499a79f936848b19cd04fdbe621ec02/summary.json），均 0 失败、错误、跳过。独立窗口检查（../evidence/20261212T090159826135Z-9d45867993cf427d8a5330ed733854b2/stdout.log） 20 秒仿真时间内推理 1,000 次。未做新场盲验、硬件操作、外部位姿测量或训练。
