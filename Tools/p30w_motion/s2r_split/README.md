# 本台 P30W 的离线 Agent 巡检

项目目标（项目目标.json） · 巡检路线和耗时（../../../unit_tests/task_p30w_s2r_split/main/相邻交接.html） · 结果（../../../unit_tests/task_p30w_s2r_split/main/巡检对照.md） · [验收和恢复](../../../unit_tests/task_p30w_s2r_split/main/验收.md)

让 Agent 在预算内安排巡检，逐站核对证据，异常撤销并留下未执行任务，正常完成时返航。本轮复用 32 个不同环境检查两种采样方式。使用 SR9 和冻结的 C05_v100，LangGraph 的混合架构与 GPTAgent 分支均由脚本提供提案。单地图独立起步，尚未验证跨图交通、在线模型或实机调度。所有命令只使用本地文件与仿真。

## 查看预算和中止行为

在本工作树根目录运行。预算单位为模拟分钟，末尾可另加必选地图号。按上轮模拟时长预留 10% 并逐单向上取整，优先覆盖环境类型、数量和两种提案。V701、V707、V719、V721 只参加物理对照，其余 28 张可预排。

```bash
p=Tools/p30w_motion/s2r_split/replay.sh
"$p" plan 60
"$p" screen 60
```

首条预排 7 图，预算占用 56 分钟。第二条核对 8,074 对影像、结果摘要与所选地图，预计返回 REVIEW 和退出码 3。auto 在相同预检失败时保留全部待办，不创建任务目录。

```bash
d=$(mktemp -d)
"$p" auto "$d/预算任务" 60
"$p" sequence V702=area V703=area
"$p" dispatch "$d/故障复现" V702=area V703=area
```

sequence 回看本机记录，dispatch 用新进程独立复跑指定的模拟故障。二者均预期在 V702 图像超期后返回 3，V703 等待复核。schedule area 回看全部可选地图的队列。area 每像素 4 次采样，point 每像素 1 次采样，native 是历史原速回放。不同输入与数据完整性异常须另看日志。

## 核对证据

本机需保留 p30-sim2sim、isaaclab、父版、历史实录与模型。封存后首次核对清单，请从工作树根运行。

```bash
sha256sum --quiet -c unit_tests/task_p30w_s2r_split/SHA256SUMS
"$p" verify
"$p" view
"$p" check
"$p" restore
"$p" link verify
"$p" rear verify
"$p" settle verify
```

verify 核对测试报告、整场计时、任务及数据库。view 重建网页内容并逐字节核对。check 重新判定 64 个物理回合及一次 V724 先导，复核全部计时、到达时间敏感性和 40 个队列。restore 利用上版恢复基线和本地只增副本，在临时目录重建最近两层并核对 SQLite 和网页。link、rear、settle 各有独立验证入口。prior 可查看上一版。

```bash
d=$(mktemp -d)
"$p" simulate "$d/物理复跑" 8
"$p" clock "$d/单卡计时"
"$p" cascade "$d/排队补测"
```

simulate 重新运行 64 个仿真并与本次数据比较，复核时使用已封存的先导。clock 和 cascade 只在本机指定显卡和处理器上运行。前者含四个短窗和一次整场，后者含六个短窗，四个处理窗全部过关才追加整场。GPU 计时受系统负荷影响，新结果保存在指定的新目录中，不能覆盖或替换本次证据。
