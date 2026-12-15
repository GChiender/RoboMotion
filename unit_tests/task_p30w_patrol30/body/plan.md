# P30W 离线全身巡检首段

- B1 用带内部障碍的合成房间注入四面外墙和实心长方体，比较 MuJoCo 物理核自由站立时无障碍接触、移动到障碍内时有真实接触。核对原机各动态参数、轴名、延迟及步长。B2 拒绝负高/越界障碍。B3 检查行走网络能实际消费平移目标，不能把仅转向的上一版适配器当成平移执行器。B4 用可检查的直线与转弯检验跟踪、停步、碰撞记录。B5 在标准 30 个环境各自运行并回读所有轴和指令。
- 每个场地加载本台原机模型与冻结 ONNX，平地自由基座，合成定位，静态障碍。跟踪到首个巡检点，途中对每个仿真物理步记录碰撞。碰撞、倾斜失稳或超过时限立即结束本次并保留失败。停步期间跟踪姿态与轨迹。仅仿真算法诊断，不设置实机验收标准。未验证传感器、网络、嵌入式固件、控制仲裁、实际刹停、完整巡检与实地部署。

## B6 整圈补充

在同一副仿真机体上连续跟踪三巡点并返回，每站原位停步观察 2 s，保留沿途发生碰撞、跌倒和超时的结果。与首段共享首个巡点之前的控制器与初始参数。独立检验记录时钟、四个停步片段、每站偏差及首段轨迹一致性。只验证静态路径物理响应，无视觉或实时 Agent 输入。

## B7 至 B8 到点误差

沿用 Agent 到达距离 0.08 m、角度 5° 和本批复核的末 0.5 s 每帧平面速率小于 0.01 m/s、绝对偏航角速率小于 0.05 rad/s。没有指定朝向，另看相对路径末段方向误差。首版在 0.12 m 就停，无法通过 8 cm 限制。分别保留原版、末段投影提前 0.027 m 且按路径方向修正、再叠加横向纠偏的结果。后两组属于看过前序数据的开发回归。保留所有失败，不能据此判断独立泛化或真实到点精度。

## 从工作树复跑

在当前工作树执行以下命令。输出到全新目录。第一次首段、整圈、末段投影各保留对应当时的程序副本。当前程序三种开关复现其运动轨迹，另补齐停步明细。初版 B6 的测试夹具使用了不在 0.2 m 网格内的 1.5 m 坐标，测试器报错，保留该次日志并改用 1.4 m 再跑。测试和回放分列。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
b=unit_tests/task_p30w_patrol30/body
out="$(mktemp -d)/全身验证"
"$p" -m unittest discover -s "$b" -v
"$p" -B unit_tests/task_p30w_s2r_100859/control/check_world.py
"$p" -Bu -m patrol30.body "$out"
"$p" -Bu -m patrol30.body "$out/整圈" --full
"$p" -Bu -m patrol30.body "$out/整圈复核" --full --precise
"$p" -Bu -m patrol30.body "$out/横向复核" --full --lateral
"$p" -Bu -m patrol30.body_verify "$out" single
"$p" -Bu -m patrol30.body_verify "$out/整圈" full
"$p" -Bu -m patrol30.body_verify "$out/整圈复核" precise
"$p" -Bu -m patrol30.body_verify "$out/横向复核" lateral
```

## 全身调度 v2 独立证据核验

从保存的每条轨迹分开重算位置、路径方向误差、停止窗、调度与回执间隔、人员代理相对净空和图案颜色。第 0 帧没有姿态，启动前的 80 步预热按原机动力学重新计算，随后 10 帧与保存的状态按绝对误差 1e-11 比较。控制器运行时最初 200 ms 未把预热算入速度历史。接触力子步未随日志保存，碰撞事件只核对原结果，独立计算的是身体高度、姿态和人体代理余量。目标坐标按 1e-10 m 比对，首轮逐数值精确相等遇插值舍入差，保留原日志。复跑在证据目录建新文件夹，把核验脚本复制进去执行，避免覆盖原件。

```bash
folder="$(mktemp -d)"
cp "$b/coupled_check.py" "$b/check_startup.py" "$folder/"
d=$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/全身调度_v2
"$p" "$folder/coupled_check.py" "$d"
"$p" "$folder/check_startup.py" "$d"
```
