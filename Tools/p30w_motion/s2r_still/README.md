# 用 Agent 调度本台 P30W 的仿真巡检

驻停曲线与逐图对照（../../../unit_tests/task_p30w_s2r_still/main/驻停对照.html） · 巡检结果（../../../unit_tests/task_p30w_s2r_still/main/驻停复核.md） · 实录转向误差（../../../unit_tests/task_p30w_s2r_still/real/正式/报告.md） · 项目目标（项目目标.json） · 历史环境地图（../../../unit_tests/task_p30w_s2r_lighting/main/巡检环境.html）

**目标是由 Agent 调度 P30W-C0-HW0D3 巡检。** 先在至少 30 个仿真环境里检查任务提案、三站取证、异常停车、恢复、返航和回执，再做独立实测验证。本轮使用原机 URDF、MuJoCo、既有 SR9 与本地 LangGraph。混合架构与 GPTAgent 各有 48 条离线脚本提案，分配的地图不同。两条路径都没有连接在线模型、下发真机指令或获得部署权限。

## 从命令行复跑

在当前工作树执行。需要本机 p30-sim2sim、isaaclab、上游工程与实验记录。单条和队列都会重新跑物理仿真。只想看已有结果时使用前四条。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_still/rerun.sh
"$p" summary
"$p" fleet
"$p" inspect 驻停后向 W106
"$p" verify
"$p" run 驻停后向 W106
"$p" queue 驻停单穿/W105 驻停单穿/W112
```

队列核对申请、回放轨迹、站点与逐张照片哈希，全部通过时返回 0 和 `COMPLETED`。用下列历史失败案例检查复核路径。W106 虽到达终点，停稳后速度曾反弹。应返回 3 和 `REVIEW`，未执行的 W101 保留在 `remaining` 中。测试还模拟了只替换一张照片哈希，调度器拒绝继续。

```bash
"$p" queue 改线后向/W106 改线空场/W101
```

## 如何解读结果

历史环境表（../../../unit_tests/task_p30w_s2r_jointpatrol/main/环境索引.csv） 包含 107 类、396 个几何布局，每图回读一条历史轨迹，384 条结束码为 complete。地图页沿用[上版](../s2r_lighting/README.md)的状态。当前版结果见驻停对照和下方数据库。不要把多版历史合计当作当前策略独立通过的环境数。

| 本轮 W101 至 W132 共 8 类、32 图 | 上版通过 | 本轮通过 |
|---|---:|---:|
| 空场 | 32/32 | 32/32 |
| 前方单次横穿 | 30/32 | 32/32 |
| 后向预警 | 29/32 | 32/32 |
| 三种情况均通过的地图 | 27/32 | 32/32 |

同一批路线、光照和标准下，96 条任务从头积分，55 条轨迹哈希不变。逐帧重绘核对 854,036 张仿真图像，共 288 次站点签收和 64 次预警恢复。面板均正常，无法据此推断真实异常识别率。空场和单穿先只启用停靠角度修正（../../../unit_tests/task_p30w_s2r_still/pose/正式/报告.md），后向同时启用驻停补偿（../../../unit_tests/task_p30w_s2r_still/brake/正式/报告.md）。另在空场和单穿中同时加载两者，64 条逐一核对轨迹、评审、驻停、图像与回执，结果一致。这 64 次不重复计入通过数。

**后向停车有取舍。** 各自确认静止之后，最差平动峰值从 13.227 降到 9.593 mm/s。26 条比原先晚 20–60 ms 进入连续 200 ms 静止窗。按原窗口起点比较，全程满足要求的从 29 条降至 6 条。按原确认时刻复核，超限区间从 34 降至 0。32 图只有 20 种不同的停车动力学前缀。保留候选，下一轮在新图上固定起点复验。

**实机差距仍大。** C184 是同场事后补选的 6 秒右转，仿真终角比实测多向右 1.1043°，轮速 RMSE 为 0.77884 rad/s，4 个轮轴均超参考值。D12 右后轮 RMSE 为 2.8503 rad/s。这些数据用于诊断。完整验证还缺独立场次、外部位姿、轮载、相机标定与真实遮挡和异常标签。

## 批量验证与查询

```bash
"$p" coverage          # 历史布局
"$p" check 8           # 从轨迹重绘并复算判据
"$p" simulate 8        # 96 条从头仿真并复核
"$p" unified 8         # 两项一起加载，复验 64 条空场和单穿
"$p" real verify
"$p" pose verify
"$p" brake verify
u=unit_tests/task_p30w_s2r_still
bash "$u/main/regression.sh" current
sha256sum --quiet -c "$u/SHA256SUMS"
```

自动检查汇总（../../../unit_tests/task_p30w_s2r_still/main/summary.json） 覆盖 256 组 3,500 项，其中本轮新增 35 项。用只读 SQLite 打开巡检数据库（../../../unit_tests/task_p30w_s2r_still/main/巡检.sqlite3）。以下查询按场景统计，并列出上版没有全部通过的图。

```sql
SELECT cohort, COUNT(*), SUM(old_pass), SUM(qualified) FROM still_patrol GROUP BY cohort;
SELECT site, family, previously_passed, passed FROM still_fleet WHERE previously_passed < 3 ORDER BY site;
SELECT site, phase, quiet_ms, after_peak, shift_mm FROM still_holds WHERE site IN ('W106','W116','W125') ORDER BY site, phase;
```

逐任务差异见 `still_comparison`，站点照片见 `still_stations`，转向各轴见 `still_c184`。全量实验在完整工程的 `实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/驻停复核01`。完整工程根目录可运行 `Tools/robodog_lab/lab find '驻停复核01' --limit 3`。

## 本地恢复和外部备份

回读记录（../../../unit_tests/task_p30w_s2r_still/main/回读.json） · 本地目录统计（../../../unit_tests/task_p30w_s2r_still/main/备份目录.json） · 复验源码与测试（../../../unit_tests/task_p30w_s2r_still/复验源码和测试.tar.gz） · 摘要清单（../../../unit_tests/task_p30w_s2r_still/SHA256SUMS）

执行 `"$p" restore` 在临时目录逐层恢复并核对，不改写原件。本次父层回读曾中断，校验第 36 层数据库和上一层回执后续验。最终 42 层共 145,452 个路径，本层新增 2,931 个。重建数据库与 25 个页面，核对哈希。备份目录统计 55 批本地备份，和恢复层数分别计数。源码包随附本轮测试和回执，复现实验仍需上游工程、模型、原始记录和本地备份对象。

本轮没有上传 NAS。待本机交互认证后，仅在已授权的数据归档目录内新增并回读，保留现有内容。项目仍在进行，未开放真机运行。
