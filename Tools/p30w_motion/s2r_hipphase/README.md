# 让 Agent 调度 P30W 巡检

项目目标（项目目标.json） · 巡检与步态复盘（../../../unit_tests/task_p30w_s2r_hipphase/main/巡检与步态.html） · 566 幅环境索引（../../../unit_tests/task_p30w_s2r_hipphase/main/环境索引.csv） · [验收与待补项](../../../unit_tests/task_p30w_s2r_hipphase/main/验收.md)

当前入口在本机运行 LangGraph 工单流程、冻结运动策略与 MuJoCo。调度使用脚本化决策。站牌图像在仿真中生成。全程离线，未接入在线模型、真机、手柄或硬件接口。混合架构和 GPTAgent 保留为项目路径，均未取得整机部署验证。

## 启动

在本机终端切到本工作树。第一条派单会从 H01 起点出发，在交错隔墙间依次巡三个站并返航。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_hipphase/replay.sh
"$p" patrol H01 --arm normal
```

每次运行都新建结果目录，路径见终端第一行。打开其中的 派单结果.json 查看 outcome、实到站点 stations 和缺检站点 missing。same 检查物理轨迹、调度事件、站牌图像及送达记录是否与本轮封存运行逐字节一致。不要将重跑计为新的独立实验。

|用途|命令|
|---|---|
|打印交互复盘页位置、列出两组汇总| `"$p" view` 和 `"$p" summary` |
|自动挑选读牌时差档位最高、路径最长的旧图并跑六项| `"$p" patrol auto --workers 6` |
|新场地第一帧到最后一帧都过期| `"$p" patrol H01 --arm lag` |
|全部 34 张新图，正常与持续迟到各一遍| `"$p" patrol new --workers 16` |
|持续封路后尝试改道或返航| `"$p" patrol P103 --arm late` |
|全部 272 项| `"$p" patrol all --workers 16` |
|从原始输入重建 180 份预测和诊断轨迹| `"$p" rebuild 10` |
|从轨迹重算运动和巡检各表，并重建新地图与预案| `"$p" check 9` |
|核对回归测试、清单、数据库和回读记录| `"$p" verify` |
|在临时目录重建近两层数据库与复盘页，再核对摘要| `"$p" restore` |

图号和可用工况见交互页。H01 至 H34 为新增 6 类布局，可选 normal、lag。其余 34 张复核图还支持 retry、blink、reopen、late。工单从预热开始，保持策略状态，处理地图版次、重复任务、停稳、取消、重新取证和返航。独立外站测距仍为附加回放实验。

## 查数与复现

执行命令需保留本机 p30-sim2sim 环境、原始历史数据、已有模型和各层证据。工作树中的 索引数据库（../../../unit_tests/task_p30w_s2r_hipphase/main/巡检.sqlite3） 可用 SQLite 只读打开。

```sql
SELECT site,arm,outcome,visits,lower_m FROM hipphase_all_jobs WHERE outcome <> 'complete';
SELECT * FROM hipphase_lateral WHERE phase = 'run';
SELECT clip,axis,rmse,unit FROM hipphase_joints WHERE arm='m00' AND phase='run';
SELECT * FROM hipphase_guard;
```

工单与原始轨迹通过 site 和 arm 联查。旧图表用 hipphase_jobs，新图用 hipphase_new_jobs。hipphase_all_jobs 只包含本轮。环境索引中的 tested_here 为本轮次数，值为零表示未参加本轮。旧图库的 532 幅结构与原测结果可在前层地图册（../../../unit_tests/task_p30w_s2r_endtour/main/环境地图册.html）检索。备份覆盖和恢复依赖见验收。
