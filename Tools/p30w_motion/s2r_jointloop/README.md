# P30W 同一版 Agent 巡检与步态复核

本轮是离线试验，目标是将本台动力学、运动中临时占道、恢复、任务完成与实录视觉交付放在同一组证据中核对。只在本机使用原始 URDF 派生模型、原厂 ONNX、两套动力学和局部 LangGraph。禁用云追踪。不包含设备控制入口。合成检测与真实时间表叠加分开计数。原片接入只可否决。两套动力学均未通过本台迁移验收。全图是开发回归。

- 巡检项目总目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md）与未决事项（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/验收/下次统一汇报.md）保留独立场次、本人现场输入与远端回读的范围。
- 本次报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/异步联调01/异步巡检与步态.md）及48 图双模型巡检（../../../unit_tests/task_p30w_s2r_jointloop/atlas/48图双模型巡检.html）均可离线查阅。[实验计划与补充条件](../../../unit_tests/task_p30w_s2r_jointloop/integrated/plan.md)列出初试与条件变化。
- 本轮数据库（../../../unit_tests/task_p30w_s2r_jointloop/integrated/本轮.sqlite3）含 44 表、50,152 行和 flat 视图。来源表 sources 可查 CSV 摘要。逐图对比用 route，逐次记录在 trial，动作回执在 receipt，逐轴在 per_axis，识别时序在 stream。原始 stream.csv 的 fault 只代表原交付记录的 invalid 字段。SQLite 还从 full.jsonl 关联 strict_links 和 valid。查询有效交付须用 valid=1，不能只判断 fault 为空。序号 3681 和 4481 的三路关联未通过，须计入无效。计数包含同一证据的不同层级。实录归档仍用项目 PostgreSQL。

## 在本机复算

在当前工作树根目录用 Bash 运行，输出使用未占用的本机临时目录，不动原记录。前提为本机项目、原始模型、历史实录和先前项目软件环境仍在。全量模拟占用约数 GB，关闭仿真 GUI。结果重新生成不调用外部服务。因 zip 容器时间和环境差异，重跑一般应比对数组与评估结果。原样恢复才要求逐文件一致。

```bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
O=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
A="$O/视觉/异步联调01"
C="$O/视觉/本台图像时序01"
V="$O/视觉/交付闭环01"
T=unit_tests/task_p30w_s2r_jointloop
R=$(mktemp -d)
mkdir "$R/扩展"
run_jointloop() { "$P" -B -m "s2r_jointloop.$1" "${@:2}"; }
run_jointloop mission "$R/main" main P{43..48}
run_jointloop mission "$R/扩展/main" main P{01..42}
run_jointloop mission "$R/stress" stress P{39..42}
run_jointloop mission "$R/fault" fault P43
run_jointloop mission "$R/position" position P39 P45
run_jointloop condition "$R/late" late
for g in D coldD; do run_jointloop condition "$R/$g" "$g" "$C"; done
for g in V coldV; do run_jointloop condition "$R/$g" "$g" "$V"; done
run_jointloop slice "$R/中段" "$C"
run_jointloop audit "$R" "$R/复核"
"$P" -B "$T/integrated/summarize.py" "$R"
"$P" -B "$T/checkmap/checkmap.py" "$R" "$R/路径复查" main 扩展/main stress
"$P" -B "$T/checkmap/verify.py" "$R" "$R/路径复查"
run_jointloop ramp "$R" "$C" "$R/短窗制动"
run_jointloop ramp_audit "$R"
run_jointloop ramp_full "$R" "$R/整圈制动"
"$P" -B "$T/integrated/compare_full.py" "$R/整圈制动"
run_jointloop book "$R" "$R/48图双模型巡检.html"
/usr/bin/python3 -B -m s2r_jointloop.charts "$R" "$R/联调结果.png"
```

### 仅做归档复验

使用上述环境与变量，单独运行下列命令。恢复器从固定的本机增量版本读取四棵目录，在空临时目录验证逐文件散列、重建索引，再逐字节对比 CSV、JSON 及 SQLite。归档覆盖实验数据。源码、旧版依赖、GPU 运行环境和这里的 HTML 属本地工程，需分别保留。没有向共享服务器推送。

```bash
Q=$(mktemp -d)
run_jointloop catalog "$O" "$Q/复核索引" "$Q/本轮.sqlite3"
cmp "$T/integrated/本轮.sqlite3" "$Q/本轮.sqlite3"
"$P" -B "$T/integrated/restore_local.py" "$O/备份"
Tools/p30w_archive/p30w-backup validate
Tools/p30w_archive/p30w-backup check-all
```

SQL 示例适用于本轮 SQLite。

```sql
SELECT scene, model, reason, ack, stop_ms, ROUND(excursion_mm, 2), trace
FROM flat WHERE scene IN ('P23','P46') ORDER BY scene, model;
SELECT name, old_peak_nm, new_peak_nm, old_over60_steps, new_over60_steps
FROM staged WHERE old_over60_steps > 0 ORDER BY old_peak_nm DESC;
SELECT seq, age_ns, person, alarm, fault, strict_links FROM stream WHERE valid=0 ORDER BY seq;
```

### 输入证据

- 转向步态（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/步态分解01/步态分解.md）与[重跑脚本](../../../unit_tests/task_p30w_s2r_jointloop/phase/reproduce.sh)记录参数冻结、初始条件和测量范围。
- 全片处理（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/本台图像时序01/本台图像时序.md）使用 isaaclab 环境复核 GPU 时钟。恢复索引用已封存文件，实速重跑的耗时是另一轮测量。
- 几何定位（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/独立定位01/独立定位.md）记录完全模拟的传感器与同源错误。[轨迹障碍复核](../../../unit_tests/task_p30w_s2r_jointloop/checkmap/README.md)说明分段方法和三维范围限制。
- 审计时按每条轨迹 `warm[-1]` 对应 0 ms，`plant[i]` 对应 (i+1) × 20 ms，`observations[i]` 对应 i × 20 ms。相机同拍序号从 0 开始，后摄曝光另减 4 ms。没有每拍新结果时不继续。零速请求、阻尼介入、满足真实停稳窗、持续净空后恢复四者分别统计。
