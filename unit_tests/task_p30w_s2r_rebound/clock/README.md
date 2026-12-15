# 首站地图异步复验

报告（正式/报告.md） · [计划](plan.md) · 数据绑定（正式/来源.json） · 测试留证（evidence.json）

工作树根目录中执行下列命令。生成的 CSV 和 JSON 保存在临时目录中逐项核对，正式数据存在时必须加 --verify。依赖保留的第 68 层原始数据、代码和绑定清单。

```bash
cd $HOME/Workspace/RoboDog
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u=unit_tests/task_p30w_s2r_rebound/clock
"$py" -B -m unittest discover -v -s "$u" -p 'test_clock*.py'
"$py" -B "$u/verify_clock.py"
"$py" -Bu -m s2r_rebound.clock_report --verify
sha256sum --check --quiet "$u/SHA256SUMS"
```

[Slot](../../../Tools/p30w_motion/s2r_rebound/clock.py) 只在单一仿真事件循环中工作。一轮对应唯一的工单与首次曝光时间二元组。每次在提交前按三帧读取，顺序准备、提交、复核允许的后续交接。外部必须确保相同二元组没有第二个实例和并发改写。follow 只接受调度器已有的事件与其所依据的当刻本地地图，不能单独授权运动。工单编号和步骤序号用于关联，事件 hash 含每次观测，会随时刻变化。取消到达后立即作废本轮，后续滞留的旧建议不能再交接。

- 延迟组合和延迟汇总按初始通断、变更模式、方法与图龄分组。initial=0 表示初始通行。stale 统计过期后仍采用的建议，blocked_go 是通道已封仍建议通行。unnecessary 只统计图龄在 100 ms 内且地图未变仍要求等待的情况。
- 异步复核以 site、mode 和 log_sha 关联上一版五类物理工单。matched_grant 表示全程复核建议都与旧日志一致且原来确实有交接。audited 只用于候选的后续交接复核，基线缺省 −1。等待时间只统计通过的原交接，未交接记 −1。所有时差单位为毫秒。
- 交接干预以 condition 区分单项替换，trials 是替换的时刻数量，passed 为保留原交接次数，故障组应为零，clean 组应全部保留。
- 重试按 case、lag、up 和 attempt 区分重读轮次。只有完整新三帧且符合时限才可形成新建议。重试汇总中的 wait_to_review 从首轮 600 ms 起算，未得到建议时取 −1。此处尚不计后续调度器等待。
- 失效边界独立给出服务如实标旧、漏报但误标当前、下游延迟三种条件。延迟枚举均基于合成时序，无法估计实际线路故障率。

43/43 项单元、42/42 项上一版回归均通过，失败、错误、跳过均为 0。单独保留首次测试入口使用相对路径导致的导入异常，改为绝对路径后得到五次命中行为断言的失败记录和修正后的通过记录。10 份数值产物逐字节一致。未测多进程一致性、真实网络和机身行为。
