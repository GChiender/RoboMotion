# 第五版仿真增量归档

从工作树根运行，代码入口在 [archive_local.py](../../../Tools/p30w_motion/s2r_impact/archive_local.py)。依赖已安装的 p30-sim2sim 环境、项目归档模块与历史四版复验代码。接口只在本地演练。真实 NAS 上传和实机操作不在此脚本中。

## 运行隔离验证

~~~bash
bash unit_tests/task_p30w_s2r_impact/archive/replay.sh
sha256sum --quiet -c unit_tests/task_p30w_s2r_impact/archive/SHA256SUMS
~~~

[场景计划](plan.md) · 核验记录（summary.json）。单测只创建临时文件。链路用例用受控替身检查历史调用顺序与入参。五版实物回读另按全量实验报告计。

## 封存与恢复

从可信清单获取 SHA-256，独立保存返回的 JSON 锚点与其校验值。原实验根下的 `视觉/突现制动01/SHA256SUMS` 除自身外逐项列全，以两个空格分隔摘要与本树相对路径。入队前检查来源、原有凭据扫描、内容和路径。相同版本复用原件，有冲突即停止。冻结与恢复的备份参数都指实验根下的 `备份` 目录。以下命令只示意参数，须使用已核实的 ROOT、MANIFEST_SHA256、ANCHOR。

~~~bash
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
"$py" -B -m s2r_impact.archive_local freeze "$ROOT/备份" "$MANIFEST_SHA256" --report "$ANCHOR"
area=$(mktemp -d)
mkdir "$area/单版" "$area/全量"
"$py" -B -m s2r_impact.archive_local materialize "$ROOT/备份" "$area/单版" "$ANCHOR" --report "$area/单版.json"
"$py" -B -m s2r_impact.archive_local recover "$ROOT/备份" "$area/全量" "$ANCHOR" --report "$area/全量.json"
~~~

`materialize` 检查第五版清单、回执、对象和路径，独立物化新树。可把备份整个拷到新的本地位置，清单不依赖原实验目录。调用方须提供独立空目录，报告另存。锚点是可信输入，不能靠从损坏文件重新计算摘要确认原件。拒绝覆盖已有文件。异常中断时保留已写内容，恢复需另建空目录。

`recover` 还依次复用已有四版恢复方法及其原校验。此前四版本路径合计 36,454，新版计入第 19 个目录树。返回字典中的 `rebuilt_pages` 仅含前四版的 7 页。旧版核验需要工作树内完整的历史页面、SQLite 和脚本。上层调用方用还原目录中的 `reserve.sqlite3` 和 `视觉/突现制动01` 生成第五版联合索引和新页，分别核对摘要。该覆盖范围限于已归档树，未检查真实传感器与远程备份。
