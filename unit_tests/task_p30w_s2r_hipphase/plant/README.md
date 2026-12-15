# 再现 C 场四髋短窗物理对照

结论和限制（正式/报告.md）　[主组预案](plan.md)　主组后补定的相位对照（phase.md）

在工作树根目录执行，依赖本机已有 C 场原始分片、原机 URDF、冻结 SR9/full、历史动作索引及上版预测摘要。未修改权重。代码拒绝覆盖输出目录，需使用新的目录名。

```bash
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t="$PWD/unit_tests/task_p30w_s2r_hipphase/plant"
export TMPDIR="$t"
"$p" -B -m unittest discover -v -s "$t"
out="$t/新复核_$(date +%s%N)"
"$p" -Bum s2r_hipphase.plant_run "$out"
"$p" -B "$t/check.py" "$t/正式" "$out"
sha256sum --quiet --check "$t/SHA256SUMS"
```

正式为唯一发布结果。试算为首轮数值检查，主算与重算为主网格的独立重复。正式和复算对主网格与另行增加的错相网格各计算一次。程序读回八个实录分片并逐项核对上版全程预测摘要，用五个 CPU 进程运行。check.py 对照逐轴与分组误差、输入代码摘要、物理初态与 MIT 序列的配对、时间窗、两次输出内容和本地归档扫描。见终验.log。

测试流水线位于 unit_tests/tests/evidence，原始命令、标准输出和标准错误分别保留。5 组 RED 初次断言失败 7、17、5、4、2 项，各组修复后通过 8、19、5、4、2 项。本组最终 38/38，既有 wheelhold/mitplant 9/9 和 rebound/real 28/28 回归通过，无跳过或异常。真实历史开环回放不能替代独立场次、实机闭环或现场验收。
