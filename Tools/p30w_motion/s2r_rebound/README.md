# P30W 巡检与回零复核

项目目标（项目目标.json） · 交互复盘（../../../unit_tests/task_p30w_s2r_rebound/main/制动复核.html） · [本次验收](../../../unit_tests/task_p30w_s2r_rebound/main/验收.md) · 532 幅环境地图（../../../unit_tests/task_p30w_s2r_endtour/main/环境地图册.html）

这里用本台 P30W-C0-HW0D3 已有的运动策略、机身模型、动作记录和双摄记录，检验 Agent 对巡检工单的处置。入口限定为本地脚本、LangGraph 和 MuJoCo 离线仿真。未连接真机、手柄或在线模型，也不提供实机部署入口。

## 运行

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_rebound/replay.sh
"$p" summary
"$p" view
"$p" patrol
```

view 输出交互页路径。patrol 自动选择航向超限到发出制动请求间隔最长的案例所在场地，并对它运行四次连续工单。相同间隔优先选路线更长的记录。本轮为 P114 食品检测室。结果保存在命令输出的新目录中。派单结果.json 里的 same 表示轨迹、事件和站牌 RGB 摘要和封存实验一致。missing 列出缺检站点。

|目标|命令|
|---|---|
|轻微偏移并继续巡检| `"$p" patrol P101 --arm light` |
|正向或负向 2° 共偏| `"$p" patrol P101 --arm plus` 或 `"$p" patrol P101 --arm minus` |
|独立位置参考失联| `"$p" patrol P101 --arm lost` |
|全部 30 类场地、四个工况| `"$p" patrol all --arm all --workers 16` |
|从预热起点重建 60 个检查点和 240 个制动分支，逐数组比较| `"$p" rebuild 16` |
|从原轨迹重算分析，并以真实速度指令重新跑 SR9 全程对照| `"$p" check 9` |
|检查凭证、数据库、指标和摘要| `"$p" verify` |
|从上两层的归档与第 67 层检查点重建数据库和页面| `"$p" restore` |
|重跑 78 组测试| `bash unit_tests/task_p30w_s2r_rebound/main/regression.sh` |

依赖本机 p30-sim2sim 运行环境、当前工作树和原始只读证据。子任务可独立重算，见[实机动作](../../../unit_tests/task_p30w_s2r_rebound/real/README.md)、[双摄](../../../unit_tests/task_p30w_s2r_rebound/pair/README.md)和[异步地图](../../../unit_tests/task_p30w_s2r_rebound/clock/README.md)。

## 从结果追溯来源

- [切换检查点](checkpoint.py)在第一条零速前保留物理求解器状态、延迟观测和旧 MIT。[分支比较](branch.py)用相同的切换点独立积分，按 0.5 ms 记录接触。保持阻尼和腿部过渡只用于对照。
- [实机对齐](continuous.py)复算 C 场八片段和 D 场一条连续轨迹中的四段。模拟器只接初态和速度输入。以板端反馈采样时刻比较实际与预测。要复核切换前的偏移，可运行下方命令。
- [巡检调度](agent.py)启动完整工单。[独立检查](audit.py)从控制轨迹和参考消息复算。定位输入为合成扰动。异步地图候选仅进行软件时序核对。
- SQLite 目录（../../../unit_tests/task_p30w_s2r_rebound/main/巡检.sqlite3）中的 rebound_record 对应 120 个新增工单，rebound_history 关联上版制动记录和本次四组干预，rebound_validation 关联实机板端事件和整段仿真，rebound_rmse 列出每轴误差。原始字段见复现说明（../../../unit_tests/task_p30w_s2r_rebound/main/复现.md）。

```bash
d=$(mktemp -d)
u=unit_tests/task_p30w_s2r_rebound/main
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bum s2r_rebound.history "$d/history"
diff -qr "$u/回溯/计算" "$d/history"
sqlite3 -readonly "$u/巡检.sqlite3" "SELECT clip,axis,rmse FROM rebound_rmse WHERE arm='factory' AND signal='leg' ORDER BY CAST(rmse AS REAL) DESC LIMIT 5"
```
