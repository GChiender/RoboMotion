# 用 Agent 调度 P30W 三站巡检

交互地图（../../../unit_tests/task_p30w_s2r_newaisle/main/巡检地图.html） · 验收报告（../../../unit_tests/task_p30w_s2r_newaisle/main/新通道.md） · 项目目标（项目目标.json） · 班次状态（../../../unit_tests/task_p30w_s2r_newaisle/main/班次/复核锁定.json）

目标是让 Agent 为 P30W-C0-HW0D3 安排巡检工单，到站拍照、识别并确认，遇到异常停车、等待或转人工复核，返航归档。本轮在离线 MuJoCo 中测试。LangGraph 的混合架构与 GPTAgent 各分配 16 张地图，提案由固定脚本产生。没有在线模型调用、实机接口或部署授权。

## 从地图开始

选择 V701 并切换 0、4、5.5 ms 三种轮轴附加时延，拖动时间轴对齐轨迹。点击照片定位到取证时刻。再选 V721 看复核项。该图三组均完成巡检，两组没观察到目标进入监测区。另一组按原厘米精度仅入区 3 ms，去掉取整后三组都没入区，无法确认该场景下停车有多少提前量。

本轮新增 32 张几何布局，来自 8 类中央设施与 4 种侧柜组合。累计 532 张去重平面图。96 次正式仿真完成 288 站，三组联合通过 31 张图。不同图共享同一室内仿真框架，未验证户外地形、真实故障或本机运动精度。

## 从工作树根目录运行

使用本机已有的 p30-sim2sim 环境、原机模型、策略和历史证据。文件名区分大小写。

```bash
p=Tools/p30w_motion/s2r_newaisle/replay.sh
"$p" replay-queue V701 V703
"$p" dispatch V701
```

第一条命令按工单核对封存轨迹。第二条从初态并行重算 V701 三组，按冻结证据验收。两条均预期完成。仅接收 V701 到 V732，不允许重复工单。

### 分批执行和续跑

```bash
p=Tools/p30w_motion/s2r_newaisle/replay.sh
run=$(mktemp -d "$PWD/巡检班次.XXXXXXXX")
"$p" shift start "$run/全图" --count 2
"$p" shift status "$run/全图"
"$p" shift resume "$run/全图"
```

默认顺序为 V701 到 V732。每张图需三组同时通过。上面的首段在两单后暂停，状态查询也返回暂停。续跑到 V721 转复核，已完成 20 单，之后 11 单保持待办。再次续跑不会派发。**独立跑齐 32 张图用于测评，按序调度遇到复核即停。** 首段（../../../unit_tests/task_p30w_s2r_newaisle/main/班次/首段.json）和续跑结果（../../../unit_tests/task_p30w_s2r_newaisle/main/班次/续跑.json）可核对。关闭终端后，使用原班次目录的绝对路径查看或续跑。

按需选工单，从初态重算并保留签收与轨迹摘要。

```bash
p=Tools/p30w_motion/s2r_newaisle/replay.sh
run=$(mktemp -d "$PWD/巡检重算.XXXXXXXX")
"$p" shift start "$run/重算" --fresh --sites V701
"$p" shift status "$run/重算"
```

| 返回码 | 含义 | 处置 |
|---|---|---|
| 0 | COMPLETED | 全部通过 |
| 4 | PAUSED | 正常分段，允许在原目录续跑 |
| 3 | REVIEW | 核查阻断单、未决启动或文件错误 |
| 2 | 命令行格式错误 | 检查选项 |

每批独占本机目录。逐单先写启动记录并刷盘，再追加核对后的回执。启动后无回执会标记 UNCONFIRMED，不会重发。复查单独看 blocked，pending 仅含尚未尝试的任务。系统会比对冻结证据、计划和回执链。只在同一份完好的本地目录内防止误重发。不要删改记录、复制半份目录续跑或开新班次绕过复核。批次只保存摘要，临时重算原件会释放。要保留整组仿真原件请用下表的 simulate。

## 复验与恢复

| 命令，沿用上面的 p | 范围 |
|---|---|
| `"$p" design`、`"$p" atlas` | 复建并逐项核对地图设计和交互页 |
| `"$p" verify` | 复查主试验、边界、工单、续跑和 SQLite |
| `"$p" check 6` | 重评原始记录并对比 96 次正式与 3 次时间补测结果 |
| `"$p" simulate "$PWD/新试验" 8` | 在不存在的目录重算 99 次，保留原件，耗时较长 |
| `"$p" grip verify`、`"$p" texture verify`、`"$p" closed verify` | 核对滚阻、局部冻结与旧图闭环证据 |
| `"$p" restore` | 从历史本地备份链复建校验，需保留上版工具、原件及临时空间 |

本地数据库（../../../unit_tests/task_p30w_s2r_newaisle/main/巡检.sqlite3）中，aisle_worlds 可查累计布局，aisle_patrol 可查三组任务，aisle_visits 可查站点及照片，aisle_boundary 可查取整影响。示例查询如下。

```sql
SELECT site, arm, accepted, approved, body_lead_ms
FROM aisle_patrol WHERE approved = 0 ORDER BY site, arm;
```

恢复凭据（../../../unit_tests/task_p30w_s2r_newaisle/main/回读.json）从校验过的第 48 层检查点重建第 49、50 层，累计索引 166,243 个路径。本次新增 3,967 个。重建后巡检数据库与交互页摘要一致。本地目录（../../../unit_tests/task_p30w_s2r_newaisle/main/备份目录.json）含 63 批。班次记录和代码另收于源码与测试包（../../../unit_tests/task_p30w_s2r_newaisle/复验源码和测试.tar.gz），该包不含全量原件、模型与历史环境。

## 待补条件

- 轮阻候选改善保持期，整段误差增大，保留原参数。首动 4 ms 尚未通过，轮轴附加时延为仿真变量。V721 和历史 K610 保留复核。
- 需独立两场实测，每场至少五次起身、静立五秒、坐下，前后各留两秒，第二场封存。需侧视标定、转向俯视和独立驱动时标。
- NAS 仍需本地交互认证，只允许向已授权 CV 目录新增和回读。当前没有远程备份凭据。在线调度与真机测试另行安排。
