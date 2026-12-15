# Agent 调度 P30W 巡检

项目目标（项目目标.json） · 交互式巡检地图（../../../unit_tests/task_p30w_s2r_frameguard/main/巡检地图.html） · 实测与仿真报告（../../../unit_tests/task_p30w_s2r_frameguard/main/画面复核.md） · 核验（../../../unit_tests/task_p30w_s2r_frameguard/main/summary.json）

以本台 P30W-C0-HW0D3 为对象。Agent 安排巡检顺序，结合相机、定位与站点回执决定继续、返航或转入复核。已有 532 张去重环境清单（../../../unit_tests/task_p30w_s2r_pairpath/main/环境清单.csv）。当前 32 张图来自 8 种室内结构，每种 4 个变体。混合架构、GPTAgent 各用 16 张图，使用本地脚本提案，未调用在线模型。没有连接机器狗或修改模型权重。

## 怎么看

打开交互页面，先选 V702 查看双侧卡帧，拖动时间轴观察指令、陀螺和锁止状态。切到 V707、V717 的后摄冻结，可以看到第一次漏检和规则调整后的复验。下方起步表比较同一时刻放行和拒绝的差异。首轮、开场与长重复三组独立运行。

在本工作树根目录执行，命令只读取现有材料和本地仿真。返回码 3 表示转入复核。不会自动继续下一单。

```bash
p=Tools/p30w_motion/s2r_frameguard/replay.sh
"$p" summary
"$p" verify
"$p" schedule native
```

| 回放命令 | 对应条件与结果 |
|---|---|
| `"$p" schedule native` | 历史时序下第一单 140 ms 超时，剩余 27 单待办 |
| `"$p" schedule clean` | 前摄标时至两路收齐假定 20 ms，原相位下 28 单、84 站 |
| `"$p" schedule front`、`rear`、`both` | 分别注入前、后或双摄重复，三组都在第一单停止 |
| `"$p" replay-queue retry V717 V707` | 复核第一次漏报后的单侧长重复试验，在 V717 停止 |
| `"$p" schedule late` | 后摄冻结移到 11 秒，首单在 11.540 秒进入复核 |

每张图独立初始化，沿用 V701、V707、V719、V721 既有复核。原相位下通过也不代表其他相位或实际设备可完成。首轮 `rear` 的 V717 和 V707 会回放漏报原样，不能按路线完成推断故障已被检出。

## 复算与恢复

- `"$p" check` 从原始文件重算 204 个正式回合，核对双路图、识别结果、里程、角速、撤权和站点证据。`"$p" atlas` 从轨迹与统计表重建并核对页面。
- `"$p" dispatch "$HOME/P30W-offline-$(date +%s%N)" front V702 V703` 在新目录重跑首轮，原任务转复核时保留下一单。可用 clean、front、rear、both。`"$p" simulate 新目录 8` 重跑 140 个首轮、24 个开场、40 个长重复物理回合。
- `"$p" motion verify` 复算 C 场选参和 D 场动力学，`real verify` 检查实拍及重编码注入，`pipe verify` 复算流水线与时限反例。实拍和原机文件依赖本地既有数据。
- 本地数据库（../../../unit_tests/task_p30w_s2r_frameguard/main/巡检.sqlite3）内，frameguard_patrol、frameguard_visits、frameguard_first、frameguard_extended 分别查首轮、签收、首次放行和长重复。frameguard_axes 分别保存 16 个关节和 3 个陀螺分量。路径相对完整工程的手动双向三圈训练目录。
- 本机恢复凭据（../../../unit_tests/task_p30w_s2r_frameguard/main/回读.json）从第 52 层检查点恢复第 53、54 层，复建数据库和交互页面。`"$p" restore` 可从本机早期归档依次恢复，耗时较长。源码与测试增量包（../../../unit_tests/task_p30w_s2r_frameguard/复验源码和测试.tar.gz）需要本机父版代码和已有环境。未向 NAS 或 GitLab 写入。

## 下一轮

先把放行、单侧卡帧、长重复和重编码放在同一仿真中，验证再起步、里程异常和静止误报。需集中补测板端双侧分段打点及独立校时。另需独立开机两场，每场至少五组起身、静立五秒、坐下，前后各留两秒，第二场封存，侧视与转向俯视标定。采集与云端认证由本机完成。尚未证明动力学匹配、已训练新策略或具备真实自动巡检能力。
