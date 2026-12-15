# 复验实录制动

在 RoboDog 本工作树根目录运行。依赖已有的 P30W 历史母源、原始分片、原机 URDF、SR9/full 和冻结索引。输出另建，不会向设备发送指令。

```bash
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
a="$PWD/unit_tests/task_p30w_s2r_rebound/real"
"$p" -B -m unittest discover -v -s "$a"
draft=$(mktemp -d "$a/repro.XXXXXX")/results
"$p" -Bum s2r_rebound.real_run "$draft"
"$p" -Bum s2r_rebound.real_wire "$draft" "$draft"
for f in "$draft"/*; do cmp "$f" "$a/正式/${f##*/}" || exit 1; done
sha256sum --quiet -c "$a/SHA256SUMS"
```

报告（正式/报告.md） 给出计算范围和边界。两轮 RED 断言失败 17、9 个，之后分别 17、28 个 GREEN。最终本任务单元 28/28，另跑 driveclock/main 24/24 和 station/timing 14/14。三组通过率均为 100%，各组断言失败、错误与跳过均为零。第一次调用旧回归时使用相对项目根的路径，测试留证器从子任务根运行无法导入，未计入执行数，随后按绝对路径执行。全部原始记录保留在 unit_tests/tests/evidence。12 份 CSV 与 JSON 独立重算逐字节一致。未接入实机、远程服务或新数据。报告属于历史开发回归。
