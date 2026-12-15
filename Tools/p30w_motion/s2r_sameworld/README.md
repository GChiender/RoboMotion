# Agent 调度本台 P30W 巡检

项目目标（项目目标.json） · 查看两轮巡检（../../../unit_tests/task_p30w_s2r_sameworld/main/同图接续.html） · [验收](../../../unit_tests/task_p30w_s2r_sameworld/main/验收.md) · 分场结果（../../../unit_tests/task_p30w_s2r_sameworld/main/巡检对照.md） · 已有环境目录（../../../unit_tests/task_p30w_s2r_continuum/main/环境目录.md）

第 65 层在同一仿真世界做连续两轮。使用已冻结的 SR9 模型、原机衍生控制器、脚本化混合架构与 GPTAgent。线上模型、设备接口、真实运动均未接入。主场 32 图的 192 个站次都收到证据，19 图第二次返航。13 图耗尽 900 秒实测计时，终止并留待复核。

## 在本机使用

在本工作树的工程根目录运行。查看器是单文件交互地图，选择场地、点击证据、拖动时间轴。输出目录需要是本机尚不存在的绝对路径，程序不会接管已有场次。

```bash
p=Tools/p30w_motion/s2r_sameworld/replay.sh
"$p" summary
xdg-open "$("$p" view)"
"$p" screen
"$p" screen V702 --reserve 10
"$p" screen V708
```

- `screen` 只做筛选。V708 应返回 REVIEW 和退出码 3。默认保留 10 秒余量，筛掉已超时、仅对照、证据不足和用时过长的场次。余量只用于安排仿真资源。
- `auto` 从上一层单轮结果作预估，只执行首选图 V726。首单返航后由当前观测重新授权第二单。该入口独立复跑过，完整轨迹与本层主矩阵相同。选择规则见排班说明（../../../unit_tests/task_p30w_s2r_sameworld/main/排班.md）。
- `replay` 用本层已完成记录选取指定图，在新目录执行两轮并比对轨迹摘要。命令将花费几分钟。原始时钟逐图复用，在同一图内持续推进。每图第一个工单使用原预设架构，第二单切换。跨图没有连续行驶。
- `physics` 可单独重建矩阵中的某一离线仿真，供故障分析。真实控制接口不在本程序中。

```bash
out=$(mktemp -d)
"$p" auto "$out/自动"
"$p" replay "$out/复跑" V702
"$p" physics "$out/故障" copy/V702
```

完整主批次只需 `normal/V701` 至 `normal/V732`、`before/V702`、`after/V702`、`copy/V702` 和 `contact/V702`。在独立新目录内用 `main/continuous.sh`，旧版同输入对照用 `main/run.sh`。单单工具生成的 case.json 中的步数、模式和旧面板元数据不能直接代表两轮。使用评估表或读取 home.json、rounds.json、review.json、trace.npz、boundary.npz 及两组照片和接点证据。末端超期后不添加图像，持续观察制动。

## 复查与恢复

```bash
u=unit_tests/task_p30w_s2r_sameworld
"$p" verify
"$p" check
"$p" restore
sha256sum --quiet -c "$u/SHA256SUMS"
```

`check` 对 36 个旧版和 36 个新版重新评分，比较 8 张数据表。`verify` 查原始证据、自动调度、站点回执、相机与轨迹、测试结果和索引。`restore` 在临时目录用第 64 层已核对的 SQLite 基线和本地只增备份重建本层，要求数据库、交互页和恢复单一致。不是用空机器从零重装。源码和测试包为本层增量，需已有工程、历史层和本机 p30-sim2sim 环境。备份目录见清单（../../../unit_tests/task_p30w_s2r_sameworld/main/备份目录.json），未写入 NAS。

数据库（../../../unit_tests/task_p30w_s2r_sameworld/main/巡检.sqlite3） 以只读方式打开。`tour_map` 汇合 32 个布局、上层几何、预算和回执，`tour_proof` 包含 4 个故障场，`tour_evidence` 逐站区分拍摄与签收，`tour_axes` 记录 16 轴，`tour_dynamics` 和 `tour_history` 记录实录回放。可执行以下只读查询。

```sql
SELECT site,label,complete,stations,reason,end_ms,quiet_ms,travel_mm
FROM tour_map WHERE complete < 2 ORDER BY site
```

另见[动力学](../../../unit_tests/task_p30w_s2r_sameworld/dynamics/README.md)、时序复核（../../../unit_tests/task_p30w_s2r_sameworld/history/复验.md）、[逐帧核对](../../../unit_tests/task_p30w_s2r_sameworld/pixels/README.md)。仅支持已测仿真工况。后续先采集更长的工作站识别计时，覆盖 13 个待返航场景。独立实机复验、真实相机标签、标定生效时标、新权重的实验组授权和远端凭据统一列在验收说明。
