# P30W 巡检与时序复核

32 张巡检地图（../../../unit_tests/task_p30w_s2r_driveclock/main/巡检地图.html） · 时序补充结论（../../../unit_tests/task_p30w_s2r_driveclock/main/时序补充.md） · 逐轮交互图（../../../unit_tests/task_p30w_s2r_driveclock/main/轮驱时序.html） · 结果与方法（../../../unit_tests/task_p30w_s2r_driveclock/main/轮驱时序.md） · 500 张地图目录（../../../unit_tests/task_p30w_s2r_station/main/环境目录.html） · 项目目标（项目目标.json）

**项目目标为 Agent 按工单调度本台 P30W-C0-HW0D3 完成巡检。** 工作范围从本机动力学校验、仿真运动策略和双摄识别，到异常停车、独立确认、三站取证、返航归档与失联复核。目前只允许在仿真中运行。混合架构、GPTAgent 由固定脚本给出提案，尚未验证在线模型。先完成独立实测验收，部署另行授权。

## 本轮验收

既有 500 张几何去重地图中，本轮沿用 32 张开发图做成对比较。原时序存档 31 张通过，额外 5.5 ms 轮轴延迟下 32 张通过。两组均完成 96 个站点并全部返航。K610 有一组出现三张未知帧，两组都通过的图为 31 张。每个地图单独审核时，31 单完成，1 单转入人工复核。脚本遇到冲突、证据不符或未知即停止下一单。历史上共同传感器故障可能产生误签，仍须保留独立证据。

逐图与误差（../../../unit_tests/task_p30w_s2r_driveclock/patrol/正式/报告.md） · 逐单结果（../../../unit_tests/task_p30w_s2r_driveclock/main/调度/逐图调度.csv） · K610 队列（../../../unit_tests/task_p30w_s2r_driveclock/main/调度/重算冲突.json） · [上一版](../s2r_waitstation/README.md)

轮轴继续用原有参数。C 场 2,437 个可比较阶跃中，5.5 ms 组有 901 次首帧早于新命令生效。筛查波形相似度不能证明驱动时延。C 两次左移选出的 2 ms 在历史 D 长转中出现更多漏检，加上执行时钟检查后排序翻转。短窗的 16 轴 MIT 对照与自由轨迹仿真分开保存。本次未调策略权重，未用后续实机反馈修正自由仿真。

## 运行仿真调度

在工程根目录操作。以下命令都不发送设备指令。工单可选 K601 到 K632，不允许在同一队列里重复编号。每种调度模式都核对原时序、压力组的任务和地图、三站证据、相机与运动日志。原时序取存档。dispatch 重算压力组，replay-queue 使用本地两组完整实录。

```bash
p=Tools/p30w_motion/s2r_driveclock/replay.sh
"$p" replay-queue K603 K615
"$p" dispatch K603 K615
"$p" replay-queue K610 K603
```

最后一条预期返回 3，状态 REVIEW，K603 留在待办。当前实现按已注册地图和冻结证据复核，适合仿真回归。新增地图需重新建模、核验并冻结证据，不提供实机控制入口。

## 复验与恢复

```bash
p=Tools/p30w_motion/s2r_driveclock/replay.sh
u=unit_tests/task_p30w_s2r_driveclock
"$p" verify
"$p" simulate 4
"$p" causal
"$p" patrol check "$PWD/$u/main/试验"
"$p" patrol simulate "$PWD/本轮新复验目录" 6
"$p" spec verify
"$p" admit verify
"$p" view verify
"$p" atlas
sha256sum --quiet -c "$u/SHA256SUMS"
```

simulate 重算两场历史动作、冻结标定和整段轨迹。patrol simulate 需要尚不存在的输出目录，约 1.5 GB。atlas 用本机备份重建 32 图与 96 张照片。restore 可从历史依赖恢复各层主索引；本次实测由已核验的第 46 层检查点复建第 47、48 层，比较数据库和时序图字节。附加地图页和时序补充由本层证据另行重建，不计入历史页面数。

本地巡检库（../../../unit_tests/task_p30w_s2r_driveclock/main/巡检.sqlite3） · 回读凭据（../../../unit_tests/task_p30w_s2r_driveclock/main/回读.json） · 地图页凭据（../../../unit_tests/task_p30w_s2r_driveclock/main/地图回读.json） · 备份目录（../../../unit_tests/task_p30w_s2r_driveclock/main/备份目录.json） · 专项验收（../../../unit_tests/task_p30w_s2r_driveclock/main/summary.json）

本机随附 SQLite 快照。dc_patrol、dc_visits 可按 site 查工单和站点，dc_evidence 可按 clip、axis 和 event_ns 查轮轴，dc_transfer 保存迁移及整段计分。数据库内文件相对路径以原试验根目录为准。归档与代码校验分开，复验源码包需配合历史依赖、原始记录与旧仿真资产。NAS 仅允许在获准的图像识别 CV 部目录追加及回读。本轮未上传，没有远端可恢复的证明。

## 下轮人工输入集中清单

- 两场新数据各至少 5 组。固定地面和载荷，起身、静立 5 秒、坐下，前后各留 2 秒。固定侧视标尺，转向用俯视，完成相机与板时标定。旧场四次均不足 5 秒。按预检及冻结方法（../../../unit_tests/task_p30w_s2r_driveclock/admit/正式/报告.md）分场保管。
- 如能取得驱动内部采样戳、接地载荷和电流反馈，按轮对照保持与主动驱动。核实巡检设备独立接点和转速计，补上有真实标签的异常工况。
- NAS 需要本机交互认证，之后仅按授权目录只增回读。在线模型、真实急停和失联处置另行验收。聊天结果不能作为实机放行凭据。
