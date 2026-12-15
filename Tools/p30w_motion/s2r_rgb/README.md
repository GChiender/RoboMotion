# P30W 双摄与巡检的离线复算

所有命令从 patrol-import/RoboDog 工作树根运行，输出用空目录。没有连接机器狗的入口。需要本机保留的原始采集、原厂 URDF 转换件、冻结的 ONNX、V10 检测代码和依赖、两轮巡检结果及测试证据。源码包只含本次分析模块和测试，不能独立替代这些输入。仿真读取原始归档时不要用只读副本忽略 WAL。

## 复算归档的时序和巡检

冻结每对画面的离线耗时，使结果可复查。新测的 GPU 耗时不同，需要新建版本。以下命令不发消息，不修改旧档。手动编写的说明文件不参与评分。

~~~bash
set -eo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
u="$PWD/unit_tests/task_p30w_s2r_rgb"
root=$HOME/Workspace/RoboDog
lab="$root/实验"
src="$lab/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/实录巡检01"
base="$lab/P30W_Agent巡检/巡检30_20261212_01"
aged="$lab/P30W_Agent巡检/采样时差_巡检36_01"
tmp="$(mktemp -d)"
o="$tmp/实录巡检01"
mkdir "$o"
(cd "$src" && sha256sum --quiet -c SHA256SUMS)
"$p" -B -m unittest discover -v -s "$u/main"
cp -r "$src/本场检测" "$src/快路对照" "$o/"
"$p" -B -m s2r_rgb.clocks "$root" "$o/旧场时钟"
for f in current old; do
  "$p" -B -m s2r_rgb.inputs "$o" "$f"
  cmp "$o/时序_$f/timeline.jsonl" "$src/时序_$f/timeline.jsonl"
done
"$p" -B -m s2r_rgb.labels "$lab/P30W双RGB_20261211" "$o/时序_old/timeline.jsonl" "$o/标签复核"
"$p" -B -m s2r_rgb.budget "$o" "$o/时效对照"
"$p" -B -m s2r_rgb.source_lag "$o" "$o/时效对照"
"$p" -B -m s2r_rgb.maps "$base" "$aged" "$o/布局核对"
"$p" -B -m s2r_rgb.physical "$o" "$o/实录驱动停车"
"$p" -B -m s2r_rgb.verify "$o" "$o/停车核对"
cmp "$src/停车核对/逐场核对.csv" "$o/停车核对/逐场核对.csv"
"$p" -B -m s2r_rgb.terrain "$o" "$o/摩擦对照"
/usr/bin/python3 -B -m s2r_rgb.plot "$o" "$o/双摄时效与停车.png"
"$p" -B -m s2r_rgb.circuit "$base" "$aged" "$tmp/laps"
"$p" -B -m s2r_rgb.audit "$tmp/laps" "$o/整圈摩擦对照"
"$p" -B -m s2r_rgb.variant "$base" "$tmp/variants"
for k in center slow; do
  "$p" -B -m s2r_rgb.audit "$tmp/variants/$k" "$o/整圈摩擦对照/$k"
done
"$p" -B -m s2r_rgb.unseen > "$tmp/preflight.json"
"$p" -B -m s2r_rgb.holdout run "$u/main/frozen42.sha256" "$tmp/held"
"$p" -B -m s2r_rgb.holdout score "$tmp/held" "$o/新图外推"
cp "$tmp/preflight.json" "$o/新图外推/几何预检.json"
~~~

冻结清单使用本机绝对路径。迁移后应定位同版本源并按内容摘要核验。首次 24 圈基线用 main/laps/circuit.py，拓展候选时仅为对照比较增加了 ref 非空的判断。实跑基线总是传入 aged，逐值比较原 0.70 轨迹。正式对比时使用同一份控制器、原始阈值与保护。重跑检查结果与轨迹数组，NPZ 容器字节不作跨版本保证。每张图的 JSON 包含任务、逐拍判断、回执，NPZ 存每拍末姿态、速度、16 轴位置和速度、MIT、期望与限速后命令。时钟以仿真毫秒计，状态第 i 行为 20×(i+1) ms，命令第 i 行在 20×i ms 生效。

## 分项复验

单项复算命令在 unit_tests/task_p30w_s2r_rgb 对应目录。fresh 和 quick 使用已有 isaaclab 环境及本机冻结视觉权重，clocks 和 labels 保留帧关联与标签版本，contact 为原厂转向相位复核，maps 和 unseen 为地图审计。主流程故意使用已有推理数值。quick 校验输入完整散列，labels 校验旧场时间线，任何来源版本变化必须作为新批次复核。初次未通过的开发结果和临时预演不作验收依据。

## 汇总数据库及巡检偏差

在上述同一 shell 的临时目录重算。数据库 patrol 表以 variant、layout、mu 为主键。trajectory 是相对实录巡检01的路径，decision_sha256 对应同目录同名 JSON。未完成的圈 home_m 为空。path_mm 是回执前逐 20 ms 位姿到当前有限线段的最大距离，触发偏移保护的失败圈取首次触发处。阶段首次热身姿态未写入轨迹，故不纳入。需跨场次复算时，以最新归档的每圈 JSON 和 NPZ 输入为准。

~~~bash
"$p" -B -m s2r_rgb.catalog "$o" "$o/巡检索引" "$tmp/巡检96.sqlite3"
~~~

~~~sql
select split, variant, mu, count(*), sum(passed), sum(accepted), max(path_mm)
from patrol group by split, variant, mu order by split, variant, mu
~~~

~~~bash
/usr/bin/python3 -B -m s2r_rgb.layout_plot "$o/新图外推" "$o/新图外推/六图轨迹.png"
~~~
