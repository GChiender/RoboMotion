# 到位不确定性复验

工作树根目录执行。证据固定在实验 P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/到位不确定性01，变量 out 指向该目录。单元红灯记录保留 25 样点和未折返角差的版本，3 项失败。修正后 10 项通过，额外测距与延迟回归 5 项通过，旧回执适配 26 项通过。audit 逐回执从冻结状态以独立公式重算，audit_rays 按原种子重绘并和无噪声测距对照。原始压力试验的另存复算命令见正式报告。

```bash
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
t=unit_tests/task_p30w_s2r_dispatch/uncertainty
"$py" -B -m unittest discover -s "$t" -v
"$py" -B -m unittest discover -s unit_tests/task_p30w_s2r_settle/receipt -v
"$py" -B "$t/audit.py" "$out"
"$py" -B "$t/audit_rays.py" "$out"
(cd "$out" && sha256sum -c SHA256SUMS)
```
