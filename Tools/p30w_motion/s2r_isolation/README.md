# 用 Agent 调度 P30W-C0-HW0D3 仿真巡检

项目目标（项目目标.json） · 可交互排班与路线（../../../unit_tests/task_p30w_s2r_isolation/main/持续时钟.html） · 测试对照（../../../unit_tests/task_p30w_s2r_isolation/main/巡检对照.md） · [验收与恢复](../../../unit_tests/task_p30w_s2r_isolation/main/验收.md)

目标是让 Agent 选取巡检任务，按站点收集证据，异常时停下并保留未执行任务，全部确认后返航。当前只在 MuJoCo 运行，动作模型为冻结的 C05_v100，原机 URDF 衍生模型为 SR9。LangGraph 中混合架构和 GPTAgent 均使用固定脚本提案。没有连接机器人或在线模型。

从工作树根目录运行。预算单位为模拟分钟。后加可选图号指定必巡图，优先覆盖类型、数量与两种脚本。使用历史模拟时长加 10% 后，按单向上取整到分钟。可选 28 张已登记的独立地图，另有 V701、V707、V719、V721 只参加物理对照。不同图没有接驳路程。

```bash
p=Tools/p30w_motion/s2r_isolation/replay.sh
"$p" plan 60
"$p" screen 60
```

预排给出 7 张图，预算使用 56 分钟。screen 会重算实拍长测，再查归档的模拟证据。存在超期或判定变化，或所选工单没有合格记录时，返回 REVIEW 和退出码 3。auto 接受新目录和同一预算输入，在本次计时下不创建任务也不启动仿真。

```bash
d=$(mktemp -d)
"$p" auto "$d/预算任务" 60
"$p" sequence V702=isolated V703=isolated
"$p" dispatch "$d/故障复现" V702=isolated V703=isolated
```

sequence 读取模拟证据复核顺序。dispatch 在独立进程重跑指定仿真并对比证据。以上两条均预期在 V702 的第二站后转复核，V703 保持待办。工单中 isolated 为本轮整段时钟，history 是上一轮整段时钟。native 沿用早期原速回放。schedule isolated 按已登记顺序复核队列。这些故障复现入口与自动派单分开，全部仅限仿真。遇输入错误、证据改变或非预期退出时核对日志。

## 复验

使用本机 p30-sim2sim 和 isaaclab 现有环境。完整复验还需已封存的父版、历史实录、模型和实验目录。临时结果仅写入本机新目录。

```bash
"$p" verify
"$p" check
"$p" restore
"$p" coast verify
"$p" brake verify
"$p" tiles verify
```

- verify 核对清单和计数。check 重算 64 个回合、40 组队列、两个完整计时序列、4 个附加窗口和 104 次 MIT 重播。restore 依赖本机上版恢复基线及只增副本，在临时目录重建最近两层并核对本版 SQLite 与网页摘要。
- simulate 接受新目录和并发数，重跑整组物理模拟。clock 接受绝对路径新目录，按八窗交叉方案和预选结果复测 540 秒。GPU 耗时会浮动，不能直接替换已封存的计时证据。附加争用试验在本机用下列命令单独复算，输入固定为原时标。
- 组内 coast、brake、tiles 各有 replay.sh 和校验清单。数据库视图 iso_map 查看 32 图，iso_delay 按同一序号比较两个时钟，iso_motion 保留转向原试次状态和起点。

```bash
d=$(mktemp -d)
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 8-11 ~/miniconda3/envs/isaaclab/bin/python -Bum s2r_isolation.reserve "$d/窗口"
~/miniconda3/envs/p30-sim2sim/bin/python -Bum s2r_isolation.reserve_check "$d/窗口" "$d/复算"
```
