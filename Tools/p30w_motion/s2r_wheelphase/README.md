# P30W 的机身初速与巡检停车

项目总目标（项目目标.json） · 交互复盘（../../../unit_tests/task_p30w_s2r_wheelphase/main/支撑与停车.html） · [本轮验收](../../../unit_tests/task_p30w_s2r_wheelphase/main/验收.md) · 原 566 个平面布局（../../../unit_tests/task_p30w_s2r_hipphase/main/环境索引.csv）

仅供本机离线仿真。局部实验用本台 P30W-C0-HW0D3 的真机记录、原机 URDF 对应模型和实测 MIT，检查初始平移速度是否影响腿轮的短期一致性。巡检实验独立使用冻结的 LangGraph、脚本化决策、ONNX 和 MuJoCo，加载模型化的外站观测并执行持续撤销。没有连接设备、在线模型或远端服务器。

## 启动

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_wheelphase/replay.sh
"$p" view
"$p" patrol P104 --case close
```

view 打印可直接打开的本地交互页路径。第二条命令从预热运行 P104 近距离突入工单，输出本机临时目录。派单结果.json 中 same 表示本次全部非空复核字段与已保存记录相同，含事件、轨迹和图像摘要。所有场地均取自上轮 34 个旧图。各工单均预期停止，无自动恢复。

|操作|命令|
|---|---|
|自动选择最大偏移的场地，跑四种工况| `"$p" patrol auto` |
|提交前突入、启动后突入、遮挡、靠近时突入| `"$p" patrol P104 --case blind`，参数可换 moving、occlusion、close |
|重跑全部制动工单| `"$p" patrol all --workers 16` |
|继续跑正常巡检、重新规划及返航| `Tools/p30w_motion/s2r_hipphase/replay.sh patrol auto` |
|重新积分 6,486 个短窗并复核 136 个停车工单| `"$p" check 9` |
|打印停车指标| `"$p" summary` |
|检查测试输出、表、证据及清单| `"$p" verify` |
|从已验的第 69 层检查点恢复最近两层并复核| `"$p" restore` |

上述操作依赖本机 p30-sim2sim 环境、原始记录、冻结模型与前层工程。恢复只创建临时副本，不替换现有数据库。复现实验应保留工作树和完整检出位置。实机认证、设备部署和网络传输均不在本入口中。

## 查数

本轮数据库为 巡检.sqlite3（../../../unit_tests/task_p30w_s2r_wheelphase/main/巡检.sqlite3），可用 SQLite 只读访问。所有主表名和文件摘要见 sources，列名对应关系见 fields。

```sql
SELECT site,"case",reason,zero_ms,confirm_ms,peak_mm,min_m
FROM wheelphase_chain ORDER BY CAST(peak_mm AS REAL) DESC LIMIT 10;
SELECT arm,hip,wheel,gyro,tilt,over FROM wheelphase_cohorts
WHERE kind='seed' AND cohort='pure' AND ms=120 AND condition=0;
SELECT * FROM wheelphase_edges WHERE actual_status='ambiguous_command' LIMIT 10;
```

方法说明（../../../unit_tests/task_p30w_s2r_wheelphase/main/方法.md）给出传感器、动作和控制时钟的界限。不要用轮指令过零点相差代替单关节响应延迟。
