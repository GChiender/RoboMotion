# P30W-C0-HW0D3 的 Agent 仿真巡检

项目目标（项目目标.json） · 交互查看器（../../../unit_tests/task_p30w_s2r_continuum/main/连续时钟.html） · 环境目录（../../../unit_tests/task_p30w_s2r_continuum/main/环境目录.md） · [验收](../../../unit_tests/task_p30w_s2r_continuum/main/验收.md) · 实验对照（../../../unit_tests/task_p30w_s2r_continuum/main/巡检对照.md）

目标是让本台 P30W 在指定预算内按工单巡检，遇到横穿障碍能等待并复行，逐站保存证据，最终返航。若图像过期、回执不全或任务超出可复核的时长，交由人工复核。输入限于已登记的模拟工单，不含机器人连接或在线大模型。沿用本机环境、原始记录和历史层。LangGraph 负责派单和接收结果，混合架构与 GPTAgent 均以脚本提供提案。

## 先跑一单

在当前工作树根的 Bash 里运行。输出目录必须是新路径。8 是模拟排班的分钟预算。可在数字后加 V702 等必选地图。命令成功时打印 JSON，三站证据及返航合格才算完成。

```bash
p=Tools/p30w_motion/s2r_continuum/replay.sh
d=$(mktemp -d)
"$p" plan 8
"$p" screen 8
"$p" auto "$d/单图" 8
cat "$d/单图/events.jsonl"
```

- `plan` 从 28 张候选图优先增加环境类别和任务数，兼顾两条架构路径。使用上一轮模拟时长加 10% 再逐图向上取整。V701、V707、V719、V721 仅参加仿真对照。
- `screen` 再查约 9 分钟完整计时、图像裁剪与判定变化、地图资格和可用时长。默认 8 至 15 分钟能排一单。60 分钟可预排 7 单，执行预检保留待办。多图接续另走连续试验。
- `auto` 执行预检后启动本机 MuJoCo。结果包含 `approved`、`within_slots`、`unconfirmed`、`not_taken`、`pending` 和轨迹摘要。核实每张照片、每个应答和返航误差。返回 3 表示无可派任务或待复核。不要自动重试。
- `relay` 在同一条约 900 秒的工作站时钟上，先派 V702 再按回执决定是否派 V703。保留每次转换的证据和模拟图像。仅用于两单诊断，地图间重新初始化机身，时钟不中断，未模拟跨场交通。长测尾段无同序列独立判定参照。

```bash
"$p" relay "$d/两单"
cat "$d/两单/核对/summary.json"
```

## 查看任务为何中止

```bash
"$p" plan 60
"$p" screen 60
"$p" sequence V702=over V703=fresh
"$p" schedule fresh
```

`sequence` 和 `schedule` 回看证据。第三条命令会以 3 退出，V702 第 2 站已拍但未确认，V703 留在待办。第四条在每张图重置时钟，按序核对全部候选图。`fresh` 用本版完整计时。`edge` 和 `over` 用上一版计时，在第 184 秒分别测试准时和迟 1 纳秒的边界。若要重新仿真特定组合，可用 `"$p" dispatch "$d/故障演练" V702=over V703=fresh`。这个离线诊断入口不提供自动准入。

## 复核运行和恢复

```bash
"$p" verify
"$p" view
"$p" check
"$p" check-relay
"$p" restore
```

`verify` 核查测试、三组仿真、工单、数据库和本地追加清单。`view` 重新生成页面比对。`check` 以原始轨迹和图像重算 96 个回合及 40 组队列。`check-relay` 重建延长时钟，并重判并行裁剪后的两组连续试验。`restore` 从上一层检查点和本地归档在临时目录重新生成索引和页面，按摘要比对。NAS 尚未回读。

|用途|命令|
|---|---|
|从头重跑三组物理仿真并重判| `"$p" simulate "$d/全套" 8` |
|复核回零制动、双摄余转和旧时钟连续试验| `"$p" brake`、`"$p" yawcam`、`"$p" runclock` |
|新测工作站短窗和 9 分钟计时| `"$p" clock "$d/短测"` |
|新测工作站约 15 分钟计时| `"$p" long-clock "$d/长测"` |
|查看原版| `"$p" prior summary` |

新增的计时会随主机负载变化，保留新目录，不写入本次封存数据。MuJoCo 使用本机 p30-sim2sim 和 Mesa，推理计时使用本机 isaaclab、RTX 4090 及已登记的 CPU 核号。离线复验包包含本层实现与测试，需配套本机依赖、上游源文件、历史样本和本地归档。实验输出在 `unit_tests/task_p30w_s2r_continuum/main`。从历史层恢复时保持工程目录结构。
