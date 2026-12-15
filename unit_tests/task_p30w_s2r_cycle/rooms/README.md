# 冻结 v5 加入观测时差后重复 36 场

从工程根运行，只读两个批次。输出最后一级使用新目录，若同名已存在会拒绝写入。

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
a=$HOME/Workspace/RoboDog/实验/P30W_Agent巡检
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/周期复核/巡检时差
"$p" -m unittest discover -s unit_tests/task_p30w_s2r_cycle/rooms -v
"$p" Tools/p30w_motion/s2r_cycle/inspect_rooms.py "$a/巡检30_20261212_01" "$a/采样时差_巡检36_01" "$o"
```

Python 3.11.16，NumPy 1.26.4。首轮 5 个断言失败，完成后 5 个单元和 5 个原档内存变异检查均通过，10/10，失败 0、跳过 0。仅重算档案，不导入策略、Agent 或仿真器。两组 72 次验证均成功，复核 475 个输入文件的 SHA-256，回读 36 行逐图对比和报告。时间与动作量按 20 ms 采样和 200 ms 事件分别核验，停稳时计入开场预热。原始未归档的 0.5 ms 子步接触和初始预热位姿无法独立恢复。

参见 red.log、green.log 和 audit.log。机器可读摘要在报告目录 audit.json 内。工具和产物指纹保存在本目录 manifest.txt。
