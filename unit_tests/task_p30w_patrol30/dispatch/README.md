# 巡检调度复核

来自完整检出的 LangGraph 1.3.1 引擎，Guard 使用带独立净空确认的 v3 版。输入是场地几何计算提供的合成测距、占道、模拟停稳、节点误差与图像判断。批准任务图时使用本地规则建议，模型建议只能包含已批准的操作。每个新事件通过 Guard 与 Engine，SQLite 在同一事务内保存会话和事件。应用层无真实运动、网络推理和云端发布。此处数字仅为软件与仿真接口测试，验证实机时仍需测停稳时间和距离。

三个巡点以 checkpoint、blue_corner、front_desk 作为协议别名，返路线段以 elevator 编号，最后一步 return_home。每个子目标单独确认，3 次 inspect 动作独立于导航。每步 30 s 上限包含等待。间隔超过 250 ms、定位丢失、失联等锁定复核。发生占道、行人或遮挡后需要独立的当前时刻通道测距连续确认 2 秒并已停稳。软件测试的回执由测试器生成。批量巡检的回执由模拟机体和视觉任务实际判定生成。计时脚本模拟 1000 帧，每 200 ms 一帧，共 10 次到位回执，读取总耗时及 P95。仅为单次进程内耗时，排除模型推理、进程启动和实际传感器。磁盘与内存分别测量。

从工作树运行以下命令。已有完整工程虚拟环境位于 $HOME/Workspace/RoboDog/Tools/patrol_agent/.venv，工作树原 CLI 引用的本地虚拟环境缺失，因此还用隔离目录复制无改动的工作树版本并复用完整环境复核。最终运行的引擎和回归取自完整检出。

~~~bash
export PYTHONPATH="$PWD/Tools/p30w_motion" LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t=unit_tests/task_p30w_patrol30/dispatch
"$p" -B -m unittest discover -v -s "$t"
"$p" -B "$t/performance.py"
"$p" -B "$t/regression.py"
cd $HOME/Workspace/RoboDog
for suite in task_patrol_agent task_patrol_interlocks task_patrol_router
do
    PYTHONPATH="$PWD/Tools/patrol_agent" Tools/patrol_agent/.venv/bin/python -B -m unittest discover -v -s "unit_tests/$suite"
done
~~~

逐次结果、版本与摘要（summary.json） · 19 个接口用例（green-final.log） · 调度耗时（perf-v3.json）。

## 调度验证 v1 独立复算

[audit.py](audit.py) 不导入被测模拟器和 LangGraph。读 240 份时序归档、自带 30 个标准巡检 SQLite、地图、降阶模型及原尺寸测试图片，逐个检查。原始输入只读。对数据库和时序的人为篡改仅在临时副本或内存中执行。

~~~bash
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t=unit_tests/task_p30w_patrol30/dispatch
o=$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/调度验证_v1
dest="$(mktemp -d)"
"$p" -B "$t/audit.py" "$o" "$dest"
"$p" -B "$t/audit_mutations.py" "$o"
~~~

逐任务结果（audit-rows.csv） · 逐组统计（audit-results.json） · 6 个故障注入测试（mutations.log）

首次复核用精确浮点相等比较巡检站，P01 的 1.4000000000000004 和原图 1.4 不相等。改为独立复算的绝对数值容差 1e−9。实测回执门槛仍用 0.08 m 和 5°。

- 30 张图各 8 档，核对 161,357 个事件、1,611,170 个 20 ms 采样点。120 次闭环巡检返回原点，120 次设计故障进入复核。3,135 个局部任务获准，3,015 笔完成回执，授权和回执跨任务无重复。120 个预设阻塞任务各保留一条未完成动作。30 份标准任务 SQLite 逐笔核对 33,341 条事件，其他 210 份仅有归档时序，不推定具有独立数据库。
- 四类禁行条件及故障计时逐事件核查，138,250 个未获准样本的线速度、转向请求全部为零。4,566 个样本仍有残余运动，按模拟器速度阈值区分。动态横穿的 60 次均在同帧净空证据连续满 2 秒后才恢复。人员占道共 660 个事件，540 个可见、120 个被模拟遮挡，均无误放行。这里的占道和遮挡是合成事件，不用于评价真实视觉漏检率。
- 行进中注入 150 次干扰。最大位置变化 0.05636 m，最长达到连续 10 个静止样本的时间为 1.34 s。另 30 次巡点图像遮挡在已停稳后发生，不能纳入制动耗时。只按模拟几何和 20 ms 离散点核实，不能据此证明实机停车距离或连续碰撞安全。
- 独立检索 390 张合成面板的原像素，88 报警、272 正常、30 未知均与记录一致。未知时拒绝继续。6 次人为改动均被发现，包括撤掉净空证据、遮挡误放行、禁行中转向、错配回执、轨迹跳点和数据库状态冲突。
