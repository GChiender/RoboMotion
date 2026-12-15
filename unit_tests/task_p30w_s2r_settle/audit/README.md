# 反馈相位和长转复核

2026-12-12 UTC，在工作树根用 p30-sim2sim 执行。未连实机。以工程 s2r_traction.steer 载入原 C、D 流和时窗，评分、轴映射、时间抽样另写。check.py 从开发表独立归一化取最小值，冻结表和开发/复验分离符合预期。髋、大腿、小腿、轮、横滚俯仰、偏航依次为 2、3、2、0、−2、0 个半毫秒。CL2 和 CR1 的轮位置缺少满足样本数的窗口，轮项按规则回退零。

30 加 96 条 NPZ 哈希全部相符。150 加 480 个时窗，2400 加 7680 个逐轴条目。与原证据相比，逐轴 RMSE 最大差 4.45×10⁻¹⁵ 以内，整段及分窗角度、陀螺、MIT 和关节数值差均低于 8×10⁻¹³。48 条 prior 的最后 IMU、关节和 MIT 板时分别比初始截点早 2.064–4.490、0.103–1.232、0.154–1.044 ms。首帧姿态、角速度和 16 轴位置速度均对应。板时不证明主机到达时间。D1、D2 首次发布约在 1.5 ms，早于首个完整传感器延迟，起点之前所需状态沿用初始化值。

physical.py 复用被测模型初始化和归档 MIT，独立用每 0.5 ms 步二分查找对应轴生效帧、计算限幅 PD、驱动 MuJoCo。CL3 FIT1/6 prior、CR1 FIT1/1 warm、CL2 FIT1/3 prior、D2 FIT1/0 prior、CL3 SR9/6 prior 共 147760 子步，归档 20 ms 时点全部 42 列逐值相同。首次实际接触对抽查 0 mm 为 3 维，1/3/6 mm 为 6 维，滚阻长度一致。未发现 11 子步或滚阻应用错误。未重新推理 ONNX，未证明该物理参数就是实机数值。

~~~bash
P=$HOME/Workspace/RoboDog/实验
A="$P/P30W_仿真训练/手动双向三圈_20261212T100859Z"
O="$A/原厂策略闭环"
C="$P/P30W_运动采集/步控_20261212T022002_376950376Z"
D="$P/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
J=unit_tests/task_p30w_s2r_settle/audit
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for f in check physical; do
 $HOME/miniconda3/envs/p30-sim2sim/bin/python -B "$J/$f.py" "$O/轮轴响应01/转向输入" "$D" "$C/离线仿真/跨场同指令验证_01/输入" "$C/自动补录" "$A/转向模型" "$O/跨速接触01/跨速积分" "$O/反馈相位01"
done
~~~
