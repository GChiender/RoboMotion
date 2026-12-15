# SR11 策略输入与动力学分离复算

结论和图表（$HOME/Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/策略与实机指令复核/转向复核.md） · 闭环计算清单（$HOME/Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/策略与实机指令复核/闭环复算/contract.json） · 逐文件摘要（$HOME/Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/策略与实机指令复核/闭环复算/index.json）

仅使用已知 C 场及旧 P30W-C0-HW0D3 模型。无训练、无实机连接、无控制调用、无盲验。新建目录复算，不覆盖既有数据。

```bash
set -e
cd $HOME/Workspace/RoboDog
d=unit_tests/task_p30w_sim_real/policy
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
trial=$(mktemp -d "$HOME/P30W_SR11_XXXXXXXX")
/usr/bin/python3 -B "$d/command_audit.py" --check
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/turn_summary.py" "$trial/闭环复算"
/usr/bin/python3 -B "$d/plot_turn.py" "$trial/闭环复算"
"$py" -B "$d/prior_phase.py" "$trial/静立选择"
"$py" -B "$d/prior_phase.py" "$trial/静立选择" --assess c4d20b42dd89c407efe0b23fd2146741622ea09c3cf7855ced22738264040a34
"$py" -B "$d/verify_results.py"
```

静立选择只在当前版本和已查验输入下使用本次冻结摘要。若选择文件摘要不一致，先追踪数据或代码变化。最后一行核对本批归档中的四份记录和逐轴表，包含原生时间、末窗、误差分解、输入顺序与推理命中数。

## 口径

- 命令来源（commands_plan.md）、低速与混合方向（cutoff_plan.md）、站姿模型（stand_plan.md）、前置静立（prefix_plan.md）、选择规则（prior_plan.md）、后验相位（phase_plan.md）、图形（plot_plan.md）。主窗口位于旧场离线输入目录。仅允许四个预设旧试次。用 SR9 中的原始摘要、有效窗、历史命令和模型指纹复查。额外绑定已核验的 SE2 与设备 ID。
- 先从预备站姿推断更新相位。纯偏航阶跃的 SE2 时戳严格早于 MIT 发布，接着按 10 ms 平滑和切换，非切换时约 20 ms 推理一次。此处采样间隔与手动实验不同。手动混合输入的专门分析比较 2 ms 提前量和无提前量，不能据此声称在所有动作上得到唯一相位。
- one 用最新实测反馈和前一次实测动作。raw 仅在行走状态用未缩放、未平滑的 SE2，模式时钟与站姿保持不变。copy 只改变首帧填充。recurrent 用实测反馈和递推的上次预测动作。sim 用仿真传感器和预测动作。五项均裁切到相同起算时刻和末窗。独立的前置静立选择只涉及 one 和 recurrent，未改变 sim。
- turn_driver.Driver 使用前四帧零填充和切换清零。原互动程序 policy_live.py 默认仍采用 SR10 演示方式，只运行默认行走模型和直接输入。SR11 在独立的离线入口工作。未替换已运行的窗口。
- 配置绑定两套 ONNX、两套策略 YAML、locomotion.yaml、SR9 ref_j。使用 SR9 初态，输入时刻对齐至真实板时，传感器在已求得的积分状态之间插值到最近一条原生传感器时间。每次推理取样都严格早于对应指令。自由基座位置与线速度初始化沿用既有约定，初始高度按支撑求得。先用完全隔离实测反馈的版本计算，再与未遮蔽版本逐值对照，最后对生成的低层指令用既有 MIT 积分回归。实际计算顺序为每次生成后立即重放其 MIT，两次都重放。
- 核对中发现原实现首步读取的上一动作是起算后、第一次策略输出前的重复 MIT，已改用起算前最后一条。四段替换前后数值完全相同。主流程模拟过程中不读取后续实测值，只使用初态、初始化历史、已记录 SE2 和传感器及控制器时钟。入场、时间完整性和评分仍需读取实录。这里依赖历史动作节拍，不能当成完全自主的闭环终点控制。

## 验收

- 推理器初测（../evidence/20261212T083848913441Z-7d2583ff0b4f4b93b73d6127fee3995a/summary.json）及修正后（../evidence/20261212T083939570657Z-d345bbe181e94e4bae8d73ae964aa5a5/summary.json） 16/16，含旧版兼容。初测纠正了测试的陀螺列和合成换相步数。
- 首帧时序反例（../evidence/20261212T084418319484Z-9e849f4366e24b3aadb51a8d64bd7092/summary.json）及改用起算前最后一条后（../evidence/20261212T084424554064Z-8403836795d14afd928691e303d4bb01/summary.json） 4/4。制动、起转边界与回放合计 8/8（../evidence/20261212T084633879372Z-064c92d8985544d38499a4a259386a45/summary.json）。
- 四条开发实录的离线仿真（../evidence/20261212T084634663372Z-73e15965783148d29756a97b9b9c2fe7/summary.json） 4/4 算完，物理初筛 0/4 通过。前置选择（../evidence/20261212T084934931401Z-c224ec013457485b8da5474f15ba3e63/summary.json）和单步复算（../evidence/20261212T084938893324Z-2d4af8139d654adb96f4681b6e9c8509/summary.json）各完成四份旧输入。
- 动力学与策略回归（../evidence/20261212T084952099134Z-454077a26dfd4d89bda3e7b242d06334/summary.json） 179/179，采集与原始数据回归（../evidence/20261212T084957946921Z-3bd92014e9b7404f97f0234c7177e3c8/summary.json） 105/105，产物复核（../evidence/20261212T085046532322Z-aac4450224104ded9af97fa30232eaa4/summary.json） 3/3。末次均为 100%，零失败、错误或跳过。软件回归不能证明真实动力学一致或独立验证通过。
