# P30W 运动时序、历史跨场与定位参考失效

所有命令仅处理本地存档或在 MuJoCo 中执行。代码放在当前工作树，输入是本台设备已有 URDF、模型、锁定实录和之前的仿真。当前包需要同一工作树中的 s2r、s2r_cycle、s2r_rgb、patrol30 和动力学模块。复算前请按原路径恢复输入与本机环境。下列 Bash 片段按顺序执行，不覆盖已封存结果。

## 从原始窗口重新计算

~~~bash
set -eo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
rawpy="$HOME/miniconda3/envs/isaaclab/bin/python"
tag=手动双向三圈_20261212T100859Z
base="$HOME/Workspace/RoboDog/实验"
src="$base/P30W_动作整理/$tag/主操作段_原频率.npz"
o="$base/P30W_仿真训练/$tag"
d="$o/原厂策略闭环"
j=unit_tests/task_p30w_s2r_transfer
t="$j/sessions"
x="$(mktemp -d)"
echo "$x"
a="$x/跨场原片"
"$rawpy" -B -m s2r_transfer.sessions "$a"
"$rawpy" -B "$t/check_native.py" "$a"
"$rawpy" -B "$t/compare_inputs.py" "$a"
"$rawpy" -B "$t/reproduce.py" "$a"
"$py" -B -m s2r_transfer.timed "$src" "$d/周期复核/整形与步频" "$x/时序"
"$py" -B "$j/clock_audit/verify.py" "$src" "$x/时序"
"$py" -B -m s2r_transfer.identify "$src" "$d/轮地复核01/static_frozen.json" "$x/非对称假设"
"$py" -B -m s2r_transfer.stand "$a" "$x/原指令起坐"
"$py" -B -m s2r_transfer.gravity "$a" "$x/起点姿态"
"$py" -B -m s2r_transfer.fit_sit "$a" "$x/支撑敏感性"
"$py" -B -m s2r_transfer.touch "$a" "$x/卸力接触"
"$py" -B -m s2r_transfer.native_trace "$a" "$x/卸力接触" "$x/积分样本"
"$py" -B -m s2r_transfer.calf "$a" "$x/前小腿微动"
"$py" -B -m s2r_transfer.onset "$a" "$x/越阈复核"
"$py" -B -m s2r_transfer.lag "$a" "$x/等效滞后"
/usr/bin/python3 -B -m s2r_transfer.plot "$x"
"$py" -B -m unittest discover -s "$j/plant" -v
~~~

独立验证脚本的输入和输出见 unit_tests/task_p30w_s2r_transfer 下 clock_audit、sessions/verify_physics、sessions/native_check、sessions/lag_check 的 README。后几项会写核验文件，复算时使用新目录。部分测试包含历史原始数据与检查点依赖。

## 重跑定位超期的闭环试验

前 108 次仿真和三套逐圈复验的确切输入及先后顺序，见上面 o 目录下视觉中的 定位扰动01/定位扰动复核.md、漂移复核01/漂移复核.md、参考断流01/参考断流复核.md。每一套均可从前一版锁定输入单独运行。最后 60 次按下列指令复验。只运行模拟器内本地 Agent，预设的定位参考噪声与故障时刻不依赖机器人。

~~~bash
tmp="$(mktemp -d)"
z="$tmp/参考超期01"
"$py" -B -m s2r_transfer.pose_timeout "$o/视觉/参考断流01" "$z"
"$py" -B "$j/pose/timeout/independent.py" "$z" "$tmp"
cmp "$tmp/independent.csv" "$o/视觉/参考超期01/独立核验.csv"
~~~

## 核验并重建可查索引

~~~bash
f="$d/时钟与执行响应01"
(cd "$f" && sha256sum --quiet -c SHA256SUMS)
(cd "$o/视觉/参考超期01" && sha256sum --quiet -c SHA256SUMS)
idx="$(mktemp -d)"
"$py" -B -m s2r_transfer.catalog "$o/视觉" "$f" "$idx/本轮索引" "$idx/本轮.sqlite3"
cmp "$idx/本轮索引/巡检168.csv" "$f/本轮索引/巡检168.csv"
cmp "$idx/本轮索引/逐轴320.csv" "$f/本轮索引/逐轴320.csv"
echo "$idx"
~~~

SQLite 仅为派生查询副本。runs 每行一次仿真，trajectory 相对于视觉目录，决策同名 JSON。reviewed=1 表示定位超期进入复核。axes 以片段、模型、阶段、轴名关联，单位见 unit。缺少可配对边沿时不把 NULL 计作零时差。

~~~sql
SELECT batch, count(*), sum(truth_complete), sum(reviewed), sum(false_accept)
FROM runs GROUP BY batch;

SELECT segment,joint,real_ms,sim_ms,real_minus_sim_ms,interval_within_4ms
FROM axes WHERE phase='release' AND model='lag6' AND segment IN ('C79','C184','D27')
ORDER BY segment,joint;
~~~

项目检索和恢复演练使用工作树 Tools/p30w_archive/p30w-backup 的 validate、sim-index、check-all，以及完整检出的 Tools/robodog_lab/lab find 'P30W 起坐跨场与整机复核' --limit 3。仿真版本按内容保留，原始 PostgreSQL 快照只对应 D 场指定批次。NAS 的上传与回读不属于这些本地命令。

## 本版本隔离恢复演练

保留本机原始 SQLite 作为核验依据。以下命令按 a9acea5c 版本索引，单独从对象区恢复本轮五个目录共 612 个文件到临时目录，逐一核验长度和 SHA-256，重建 168 圈和 320 行轴记录，检查两张 CSV 及 SQLite 内容。运行后自动清理本次临时副本。只验证本地对象。

~~~bash
"$py" -B "$j/plant/restore_local.py" "$o/备份"
~~~
