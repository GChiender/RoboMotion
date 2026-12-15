# 旧场时间复核命令

在当前工作树根运行，指定尚未存在的末级输出目录。已输出的原始记录保持不变。

~~~bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
w=$HOME/Workspace/RoboDog
u=unit_tests/task_p30w_s2r_rgb/clocks
o="$(mktemp -d)/新复核"
"$p" -B -m unittest discover -s "$u" -v
"$p" -B -m s2r_rgb.clocks "$w" "$o"
"$p" -B "$u/verify.py" "$o"
$HOME/miniconda3/envs/isaaclab/bin/python -B -m unittest discover -s "$w/unit_tests/task_20261211_rgb6_time" -v
~~~

red.log 两项断言失败，green.log 末端缺口处理未通过，修正后 green2.log 中两项通过。原相机配对回归需要 OpenCV，仿真环境初跑缺库，使用原视觉环境运行 regression2.log，4/4 通过。run.log 生成，repeat.log 复算，verify.log 独立逐包核对。此子任务不做在线推理、实机连接或机身控制。
