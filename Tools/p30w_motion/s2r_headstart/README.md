# P30W-C0-HW0D3 离线巡检与调度
项目目标（项目目标.json） · 环境目录（../../../unit_tests/task_p30w_s2r_headstart/main/环境目录.md） · 交互页（../../../unit_tests/task_p30w_s2r_headstart/main/先到计算.html） · [验收](../../../unit_tests/task_p30w_s2r_headstart/main/验收.md) · 证据表（../../../unit_tests/task_p30w_s2r_headstart/main/巡检对照.md）

目标为 Agent 分配巡检、核对各站证据、异常停止、保留未完成任务并返航。程序只在本地运行。LangGraph 驱动仿真工单。混合架构和 GPTAgent 均使用离线脚本提案。跨地图交通、真实模型可用性、动态控制和实机执行仍待验证。单张地图完成后下一张会从自己的起点开始。

## 预排与自动检查

在项目工作树根运行下列命令。预算按上一轮模拟耗时加 10% 后逐图向上取整。预排支持指定必选地图。V701、V707、V719、V721 保留作物理对照，未列入 28 张队列候选。

```bash
p=Tools/p30w_motion/s2r_headstart/replay.sh
"$p" plan 60
"$p" screen 60
```

60 分钟可预排 7 张图，共 56 分钟。预排与执行分开。检查覆盖完整的 8,074 对时序，存在超期会返回 REVIEW 和退出码 3。即使某一张图能在第一次超期前结束，自动执行入口也保留原限制。

```bash
d=$(mktemp -d)
"$p" auto "$d/自动" 8
```

## 诊断和人工复核

以下只回看仿真证据。第一项按 28 图排队，第二项在第二张图注入延迟，由调度器决定下一步。REVIEW 的退出码为 3。

```bash
"$p" schedule ahead
"$p" sequence V702=ahead V720=stall V703=ahead
```

使用新路径可重跑物理仿真。exercise 将逐项启动新进程，检查 V702 的三站和返航，在 V720 的 45 秒处注入 260 毫秒延迟，保留 V703。该命令用于复现已知故障，检查成功时进程返回 0，任务仍为 REVIEW。查看 receipt.json、events.jsonl 和对应 CSV。

```bash
"$p" exercise "$d/独立演练"
"$p" dispatch "$d/首图故障" V702=stall V703=ahead
```

## 本机复验

保留完整检出中的实录、模型、历史层和当前工作树。执行下方复验前需保留历史图册。使用 p30-sim2sim 运行仿真与只读复验，isaaclab 运行视觉测量，禁用在线追踪。时延单位见各表名和列名，纳秒列换算毫秒需除以一百万。

```bash
"$p" verify
"$p" view
"$p" check
"$p" probe-check
"$p" span
PYTHONPATH=Tools/p30w_motion:Tools ~/miniconda3/envs/p30-sim2sim/bin/python -Bum s2r_headstart.coverage
"$p" restore
for part in transport slip patch stripe; do "$p" "$part" verify; done
```

check 重新判读物理轨迹、对齐中断前的状态、重算调度和影像时标。restore 以已核验的本地历史基线为起点重建相邻两层。时序复验使用留存计时。另可用 simulate 在新目录重新生成 64 个回合，或在独占工作站上另测 clock 和 probe。后两项需 4090 环境与 CPU 8–11，分别使用全段与局部负载。新实测不得替换现有时钟。

```bash
"$p" simulate "$d/物理重跑" 8
"$p" clock "$d/完整计时"
"$p" probe "$d/分条计时"
```
