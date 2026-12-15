# Agent 调度 P30W 巡检 · 离线环境

项目目标（项目目标.json） · 交互排班与轨迹（../../../unit_tests/task_p30w_s2r_interleave/main/双摄交错.html） · 测试对照（../../../unit_tests/task_p30w_s2r_interleave/main/巡检对照.md） · [验收和恢复](../../../unit_tests/task_p30w_s2r_interleave/main/验收.md)

本台 P30W-C0-HW0D3 的目标是由 Agent 分配巡检工单，逐站确认影像，遇到异常停下并保留待办，全部站点核验后返回起点。运动为 MuJoCo 中原机 URDF 衍生的 SR9 与冻结 C05_v100，LangGraph 下的混合架构和 GPTAgent 使用离线脚本。V10 实拍推理提供计时，地图由模拟相机和场景识别器闭环运行。无设备端、在线模型或跨图移动。

## 先看排班

从本工作树根目录运行。预算单位是模拟分钟。可选的图号指定必巡图。28 张可排单地图来自先前登记。V701、V707、V719、V721 保留作物理对照。预排优先覆盖环境类型，再考虑单量、两种脚本和时间，按上版实际时长预留 10% 并按每单向上取整到分钟。所有工单从独立初始状态开始。

```bash
p=Tools/p30w_motion/s2r_interleave/replay.sh
"$p" plan 60
"$p" plan 90 V702 V703
"$p" screen 60
```

plan 给出候选清单，screen 叠加长测条件。auto 接受一个新目录和相同的预算输入，仅在长测通过后进入离线仿真。本次 screen 和 auto 都应返回 3，保留待办并转复核。不要据此自动重试。退出码 2 或其他错误时核对输入和日志。

## 重放与物理复验

以下是定向测试入口，分别查询短测回执、组合异常回执、重新运行单卡时序假设下的仿真实验。不会把长测失败改为通过。单个图号每次最多出现一次。所有新试验目录必须不存在。

```bash
"$p" schedule overlap15
"$p" sequence V702=overlap15 V720=overlap10 V703=overlap15
"$p" dispatch "$HOME/离线复验-$(date +%s%N)" V702=overlap15 V720=overlap10 V703=overlap15
```

- verify 核对索引、回执、原件和回归测试。check 重新计算 64 个物理试验的每一帧，复验排班和长测。restore 在临时目录从已核对的上一层基线恢复第 59、60 层，再比对数据库与网页。依赖原机历史文件、已安装环境和上版基线，未做空机恢复。
- simulate NEW_DIR 12 会新跑 64 个 MuJoCo 回合，需数分钟。long NEW_DIR 会用当前 GPU 重跑 540 秒，耗时受负载影响，不写回已验证结果。
- overlap、plane、repeat、switch 各接 verify 核对对应分组。prior verify 回到[上版](../s2r_rate/README.md)。

可用只读 SQLite 查询本轮项目索引（../../../unit_tests/task_p30w_s2r_interleave/main/巡检.sqlite3）。

```sql
SELECT site,label,reason10,reason15,visits,home_mm FROM inter_map ORDER BY site;
SELECT minutes,jobs,families,estimated,sites FROM inter_schedule WHERE minutes IN (30,60,90);
SELECT seq,measure_seq,service_ns,wait_ns,slack_ns FROM inter_delay WHERE late=1 ORDER BY seq LIMIT 10;
SELECT clip,board_ms,truth,prediction,bias FROM inter_reset WHERE change='base';
SELECT clip,axis,unit,rmse FROM inter_axis WHERE change='base' AND clip='D12';
```
