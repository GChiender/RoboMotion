# 用 Agent 调度 P30W 多站巡检

项目目标（项目目标.json） · 交互复盘（../../../unit_tests/task_p30w_s2r_mapshift/main/动态复核.html） · [验收与待补项](../../../unit_tests/task_p30w_s2r_mapshift/main/验收.md) · 环境地图册（../../../unit_tests/task_p30w_s2r_endtour/main/环境地图册.html）

目标是让本台 P30W-C0-HW0D3 接收工单，逐站采集证据，遇到封路、位置异常时能停、能改道，恢复许可后补完未巡检点。当前入口只运行离线仿真，复用本机 p30-sim2sim 环境和已冻结的策略。任务由本地脚本提出，LangGraph 处理任务状态和许可。混合架构和 GPTAgent 的在线模型均未启用。

## 复跑

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_mapshift/replay.sh
"$p" summary
"$p" patrol
```

默认自动选择定位漂移组中从制动请求到停稳累计路程最长的场地，本次为电缆卷盘场 P101。对照定位可恢复与独立定位持续断流两单。每次在新目录写入派单、原始连续轨迹和结果，位置印在命令第一行。结果中的 same 表示与封存日志和轨迹一致。status 说明实际处置，missing 列出未巡检站号。

| 目的 | 命令 |
|---|---|
| 只复现通过首站后封路 | `"$p" patrol P101 --mode late` |
| 复现全部 30 类和 8 种工况 | `"$p" patrol all --mode all --workers 12` |
| 核对复盘页并输出本地路径 | `"$p" view` |
| 用已有原始轨迹重算评估表及角差表 | `"$p" check 10` |
| 核验输入、测试凭据、工单、恢复及汇总 | `"$p" verify` |
| 从第 66 层基线和本地归档在临时目录复建第 67、68 层 | `"$p" restore` |
| 运行完整回归 | `bash unit_tests/task_p30w_s2r_mapshift/main/regression.sh` |

## 结果怎样产生

[选图](source.py)按网格摘要固定 30 类。冻结清单（../../../unit_tests/task_p30w_s2r_mapshift/main/冻结.json）锁定入口和输入。[调度器](agent.py)仅接受面板内任务。[运行器](dispatch.py)从[上一版](../s2r_obstruction/route.py)继承单次许可范围，把连续仿真、读牌、地图复核和执行回执放在同一时钟上。地图变更会使旧许可失效。定位失配进入停车复核，恢复依赖新证据、停稳和调度确认。

[环境](world.py)使用 URDF 派生的 MuJoCo 模型和上一版到位策略。轨迹文件格式见复现说明（../../../unit_tests/task_p30w_s2r_mapshift/main/复现.md）。sensors 附加每个时刻的定位、角速度信号、停稳与故障标志、地图版本和参考定位消息。监督用的第二位置来源由仿真真值量化生成，未受同源漂移。静态场景的差异来自布局和障碍几何，没有独立建模地面材质、人员或雨雾。

[事后核对](proof.py)使用 20 ms 采样，分别检查每条低层指令范围、撤单和重新许可记录。[回零分析](overrun.py)按制动前的行进方向计算回退。原始 log.json 的 zero 是零速控制周期的结束，评估表使用该周期起点，两者相差一个控制周期。首次进入停稳区间与在线检测器判停也分开计时。

## 检索

SQLite 索引（../../../unit_tests/task_p30w_s2r_mapshift/main/巡检.sqlite3）以 site 和 mode 关联工单、轨迹、逐轴与站点。shift_comparison 关联双摄角差补测，shift_crosscheck 关联首站动图复核，shift_record 按摘要回查封存轨迹。示例可在项目根目录执行。

```bash
db=unit_tests/task_p30w_s2r_mapshift/main/巡检.sqlite3
sqlite3 -readonly "$db" 'SELECT site, mode, outcome, notice_ms, zero_ms, sustained_ms, round(stop_mm,1) FROM shift_localization ORDER BY CAST(stop_mm AS REAL) DESC LIMIT 6'
```
