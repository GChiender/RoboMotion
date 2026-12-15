# 离线调度矩阵

工程根目录执行。新目标目录会先跑原协议，已有首轮结果则校验指纹后复核心跳，已有联锁文件不覆盖。再次运行请选择新目录。

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
u=unit_tests/task_p30w_s2r_cycle/dispatch
b=$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/周期复核/调度协议
"$p" -m unittest discover -s "$u" -v
"$p" "$u/run_matrix.py" "$b" "$o"
```

Python 3.11.16，项目原有 LangGraph、SQLite、协议与 Guard v3。初次试验在编写联锁前先执行 dispatch_cases.evidence(*dispatch_cases.batch(b),o)，复验脚本检查首轮 SHA-256 后仅写入联锁结果。依次 RED 6 和 4 个断言失败，GREEN 10/10，失败 0，跳过 0。原矩阵 1,440 个场景与联锁 792 个场景均已通过各自的观察断言，包含原队列继续执行的已知问题。复算可改变路由等待实时时长，不要求其逐字节相同。报告中的 400/800 ms 等待为路由实测，心跳、停止和 30 秒动作超时均为离线模拟。
