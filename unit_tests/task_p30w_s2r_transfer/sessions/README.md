# 历史起坐提取复验

从当前工作树根运行。结果目录为新目录，写入时拒绝覆盖。首次实跑使用下列 out 路径。复验已有产物时略过导出，直接执行 check_native 和 reproduce。compare_inputs 创建新的 CSV，不会覆盖旧结果。

```bash
export PYTHONPATH="$PWD/Tools/p30w_motion" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=$HOME/miniconda3/envs/isaaclab/bin/python
t=unit_tests/task_p30w_s2r_transfer/sessions
out=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/时钟与执行响应01/跨场原片
"$py" -B -m unittest discover -s "$t" -v
"$py" -B -m s2r_transfer.sessions "$out"
"$py" -B "$t/check_native.py" "$out"
"$py" -B "$t/compare_inputs.py" "$out"
"$py" -B "$t/reproduce.py" "$out"
$HOME/miniconda3/envs/p30-sim2sim/bin/python -B -m unittest discover -s unit_tests/task_p30w_s2r_cycle/transfer -v
```

red.log 记录缺少实现时的四个失败断言，green.log 和 final.log 记录同一组测试实现后通过。原 transfer 测试首次在 isaaclab 环境缺 glfw，导入错误保存在 regression.log，未算入执行数。改用该套件原有 p30-sim2sim 环境后五项均通过，见 regression2.log。check_native 按每行原始偏移重新读数并比对全部 4 条数据流，reproduce 在内存重做提取并核对五个 NPZ 字节。两次检查指向同一批历史原包，只有五个片段。此处没有调用机器人、物理引擎或相机。
