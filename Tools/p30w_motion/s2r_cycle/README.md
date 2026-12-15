# P30W-C0-HW0D3 · 原机时序与巡检调度复验

对应巡检与原机复核（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/周期复核/巡检与原机复核.md）。仅本机离线，依赖工程原有设备归档、MuJoCo、ONNX、LangGraph、Guard v3 与实验库。不启动硬件、不提供部署命令。标准任务图使用本地规则。两条决策路径按脚本注入故障，不需要模型凭据。

## 复跑与核验

在当前工作树根目录运行。以下命令创建新输出，保留旧场原始文件。对照恢复依赖当前阶段保存的源码及本机的旧模型、数据和解释器。计算时刻与文件时间无关。不要把生成的仿真数据当作新实录入库。

~~~bash
cd $HOME/Workspace/RoboDog
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
j=unit_tests/task_p30w_s2r_cycle
w=$HOME/Workspace/RoboDog/实验
tag=手动双向三圈_20261212T100859Z
o="$w/P30W_仿真训练/$tag"
a="$w/P30W_动作整理/$tag/主操作段_原频率.npz"
b="$w/P30W_Agent巡检/巡检30_20261212_01"
base="$o/原厂策略闭环/周期复核"
old="$w/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/输入"
new="$(mktemp -d)"
(cd "$base" && sha256sum -c SHA256SUMS)
"$py" -B -m unittest discover -v -s "$j/fit"
"$py" -B "$j/fit/verify.py"
"$py" -B "$j/fit/check_stop.py" "$base/失联停车"
~~~

## 36 图与失联对照

~~~bash
"$py" -B -m s2r_cycle.rooms "$b" "$new/采样复验"
"$py" -B -m s2r_cycle.inspect_rooms "$b" "$new/采样复验" "$new/巡检时差"
"$py" -B -m s2r_cycle.outage "$new/失联停车"
"$py" -B "$j/fit/check_stop.py" "$new/失联停车"
"$py" -B "$j/dispatch/run_matrix.py" "$b" "$new/调度协议"
"$py" -B -m s2r_cycle.isolated "$new/阻塞隔离"
~~~

rooms 在独立 worker 内仅改变全身步进函数，原有控制器与原地图文件指纹必须一致。outage 只跑起步段，接收脚本心跳并注入事件，和完整巡检分开。isolated 在独立进程等待脚本化模型响应，主进程单调时钟采样，耗时随系统负载变化。超时后父进程不采纳迟到提议。它只用于测试阻塞，生产环境仍需独立执行器、可信时间源和实机校验。两个归档包的恢复说明位于各自归档目录。NAS 预检入口为 Tools/p30w_archive/p30w-backup check-all。

## 本台实录对照

~~~bash
"$py" -B -m s2r_cycle.run_cycle "$a" "$o" "$new/闭环辨识"
"$py" -B -m s2r_cycle.reclock "$a" "$new/整形与步频"
"$py" -B -m s2r_cycle.edge_audit "$w" "$new/边沿证据"
"$py" -B -m s2r_cycle.forward "$a" "$new/指令条件预测"
"$py" -B -m s2r_cycle.transfer "$old" "$new/指令条件预测" "$new/旧场诊断"
"$py" -B -m s2r_cycle.mixed "$a" "$old" "$new/双速度预测"
/usr/bin/python3 -B Tools/p30w_motion/s2r_cycle/contrast.py "$new" "$a"
~~~

原厂指令条件重建和相位复核按[专用步骤](../../../unit_tests/task_p30w_s2r_cycle/policy/README.md)执行，重跑目录必须在原仿真输出第三级新位置。首组决定参数，第二组只评分。两组都已用于开发。重建时序的首个预热观测近似取稳态，后续按 0.5 ms 刻度缓存。指令条件预测使用实测 MIT，模型独立预测关节响应。只有闭环辨识、整形与步频使用自由基座自主运行的关节输出对照真机。完整参数网格和每个窗口的时间范围可由计划、冻结记录及 NPZ 还原。

[原 36 图复算](../patrol30/README.md) · 归档与回读（../../p30w_archive/README.md） · [独立回执检查](../../../unit_tests/task_p30w_s2r_cycle/rooms/README.md) · [路由矩阵](../../../unit_tests/task_p30w_s2r_cycle/dispatch/README.md)
