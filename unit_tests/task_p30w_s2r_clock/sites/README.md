# 60 图轮端限幅逐步复核

从工作树根运行。输入是旧仿真档案，脚本只在本目录生成 CSV。已有 CSV 按字节核对。

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
$HOME/miniconda3/envs/p30-sim2sim/bin/python unit_tests/task_p30w_s2r_clock/sites/check.py $HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉
```

使用 task_p30w_s2r_initial/sites_verify/full 的地图和逐圈索引。跨模型.csv 按同图配对。120 份轨迹逐档核对 SHA256，从 warm 和 plant 重算水平折线长度，沿用原审计的平面净距。20 ms 一周期，逐圈全查 torques 的超过 60 N·m 步数，时间从 3.2 秒预热结束起算，预热不计入限幅统计。逐轮限幅.csv 的时间为左闭右开。

|模型|全程 m（含预热）|周期|触限圈|逐圈绝对峰值中位数 N·m|
|---|---:|---:|---:|---:|
|SR9|2174.585|835930|4/60|18.110|
|fit1|2167.892|806530|5/60|19.855|

fit1 在 46/60 图峰值更大。54 图两者都未超限。P23、P29、P69 两者均超限，P16 仅 SR9，P27、P46 仅 fit1。P29 和 P69 两模型各自起步重合，不能算独立激励。

复演 9 个命中前缀，逐周期验证预热、MIT、状态及力矩统计与原档完全一致，命中周期逐个物理步核算四轮 PD 和限幅后 ctrl。全部在右后轮 Kd 从 3 切换到 12、目标零速时的首个执行步，SR9 周期内 0 ms，fit1 为 5.5 ms。每次持续 0.5 ms，共 4.5 ms。切换前.csv 显示 7 次前拍仅有转向，2 次仅有前进。最高需求为 P23 fit1 的 −68.227，限后均为 −60 N·m。记录的是仿真控制输入，不能推断实机输出力矩或热安全。平地正常场景回放没有检验坡地、故障或独立实测。
