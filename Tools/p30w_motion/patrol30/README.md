# P30W Agent 巡检仿真

本工程仅提供离线执行。生成任务图的是本地规则，LangGraph 负责授权、排队、联锁、动作和回执校验。全身模型按真实模拟位姿和速度提交回执。没有 SDK、SSH、云端推理或真实运动出口。任务定义见 objective.json（objective.json）。

## 单独复跑一个场地

在工作树根运行。只指定输出位置和场景号，不指定场景号会计算首批全部 30 张地图。入口拒绝已有输出目录。P31 到 P36 是冻结后新增复验组。

~~~bash
cd $HOME/Workspace/RoboDog
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
d="$(mktemp -d)"
"$p" -Bu -m patrol30.coupled "$d/P19复跑" P19
cat "$d/P19复跑/P19.json"
~~~

## 复跑整批

接续以上环境，在新目录执行。v5 默认用接近过程纠偏。v2、v3 使用相同的原控制函数。v4 的原地修正在模拟中触墙，已从常规入口移除。它的原版程序仅为复现旧故障留存。源文件和测试在本工作树，原厂资产、本台标定卡、Agent 和 Python 环境在同一台计算机的完整工程。相机面板用 Pillow 生成合成测试输入。全身仿真每场保存状态、MIT 目标、请求与平滑命令、回执和巡点图像。

~~~bash
o="$d/复算"
"$p" -Bu -m patrol30.batch "$o/调度验证_v1"
"$p" -Bu -m patrol30.body "$o/全身验证"
"$p" -Bu -m patrol30.coupled "$o/全身调度_v2" --baseline
"$p" -Bu -m patrol30.coupled "$o/全身调度_v3" --settle
"$p" -Bu -m patrol30.coupled "$o/全身调度_v5"
"$p" -Bu -m patrol30.holdout "$o"
~~~

体验当前策略无需重做故障试验。若要重建包含被淘汰方案的对比索引和页面，用下列额外命令。仅仿真，v4 的触墙按失败处理。

~~~bash
j=unit_tests/task_p30w_patrol30
"$p" -Bu -c 'import runpy,sys,patrol30; patrol30.__path__.append(sys.argv[1]); sys.argv=["coupled_v4",sys.argv[2],"--align"]; runpy.run_module("patrol30.coupled_v4",run_name="__main__")' "$PWD/$j/core" "$o/全身调度_v4"
"$p" -B -m patrol30.catalog "$o"
"$p" -B -m patrol30.explorer "$o" "$o/巡检交互回放.html"
~~~

P30W 本体使用先前的原厂 ONNX 与自由基座，位置是仿真真值。姿态及平移速度和图像只代表模拟结果。平面简化模型和全身物理模型分别验收。静态整圈的独立命令见 [body/plan.md](../../../unit_tests/task_p30w_patrol30/body/plan.md)，逐事件检查见 [dispatch/README.md](../../../unit_tests/task_p30w_patrol30/dispatch/README.md)。

## 文件与查询

- 控制器文件夹内的 Pxx.json 是概要，Pxx.json.gz 包含模拟时间、输入、回执和状态变化，Pxx.npz 是完整机体轨迹。plant 每行依次为世界位置三维、机身四元数 wxyz、世界线速度三维、机身角速度三维、16 轴位置和 16 轴速度。axis 提供关节顺序，mit 存关节位置、速度、前馈、kp、kd、力矩上限。requested、command 分别为平滑前后机体速度目标。预热 1.6 s，随后每行对应 20 ms 步末，调度时钟 200 ms。
- 巡检索引.sqlite3 中，environments 对应地图，runs 对应任务，inspections 对应图片，review 包含告警或不可判定的面板。按 model 筛选 v5 和 v5-new 才是最新同版结果。禁止用早期版本补全失败任务。按版本和场景单独看 SQLite，模拟记录与实机 PostgreSQL 隔离。
