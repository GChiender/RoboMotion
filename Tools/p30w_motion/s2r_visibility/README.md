# P30W · Agent 巡检仿真

项目目标（项目目标.json） · 200 张地图目录（../../../unit_tests/task_p30w_s2r_visibility/main/环境目录.csv） · 新增 32 图交互对照（../../../unit_tests/task_p30w_s2r_visibility/main/交付对照.html） · 原 168 图（../../../unit_tests/task_p30w_s2r_arrival/main/巡检对照.html） · 制动逐轴对照（../../../unit_tests/task_p30w_s2r_visibility/main/制动对照.html）

**目标是让 Agent 调度这台 P30W 完成三站巡检，逐点签收，遇阻停车，条件恢复后再行驶，最后返航并归档。** 本机使用 P30W-C0-HW0D3 原机 URDF 衍生的 MuJoCo 仿真。混合架构和 GPTAgent 向 LangGraph 提交离线脚本提案。失联或条件不明时撤销通行并保留人工复核。未接在线模型，未验证实机停车或蹲下，未部署，未下发动作。

## 选一张图复现

在工程工作树执行。每张图使用固定的提案、策略和观测条件，结果写入新目录。日志首行给出路径，查看其中的 `验收.json`。返回 0 表示对应仿真检查通过，3 表示待复核。点检失败、提前停止、返回后仍有许可重叠均保留原始轨迹。

~~~bash
cd $HOME/Workspace/RoboDog
r=Tools/p30w_motion/s2r_visibility/rerun.sh
"$r" list
"$r" patrol F01
"$r" patrol M301
"$r" site M301 mask
~~~

- P、F、K 共 168 张用原版混合架构和接近校时。F01、K201 完成三站返航。P46 复现定位偏差，在第 13 步后进入复核。其他策略见[原入口](../s2r_arrival/README.md)。
- M301 至 M332 用本轮横穿试验。每图预设一种调度提案，同图两种判定复用。默认 `patrol` 运行原方案 `base`，指定 `site 编号 mask` 复验暗边遮挡判定。M301 从进入后 60 ms 撤销许可变成进入前 180 ms。M323 用候选仍晚 60 ms。两图都能返航，M323 返回 3。
- 目录按 1 cm 网格上的场地尺寸和障碍占用去重。P 组 124、F 组 32、K 组 12、M 组 32，共 200 个简化平面布局、93 个场景类别。旧图的本轮横穿列留空。此次新增图共规划 611 步，至少两段直连路径受阻。首轮只留出几何，重复仿真仅验证可复现性。

## 仿真结果与实测差距

完整报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/交付余量01/交付余量.md） · 逐图结果（../../../unit_tests/task_p30w_s2r_visibility/main/核验/逐图.csv） · 点检记录（../../../unit_tests/task_p30w_s2r_visibility/main/核验/点检.csv）

|32 张新图，每图各跑一次|原方案|暗边候选|
|---|---:|---:|
|三站签收且返航|30|30|
|完成并满足停车、恢复和许可条件|7|19|
|目标在检测区内仍有通行许可|24|8|
|无目标时额外停车|0|4|

188 次点检实际签收 184 次。4 次因到位偏差未签收，分别是 M313 原方案、M325 候选、M329 两组。表中第二行要求第一行成立，有目标时停稳、恢复一次且占道时无许可，无目标时不多停。受控目标和测距均为合成观测。模拟假设双路收齐 30 ms、额外计算 6 ms、服务时间为 D 场记录的 80%。撤销许可、回零和实际停稳是三个时刻。16 张有暗边征兆的横穿图撤销许可中位数提前 280 ms，灰边和突现仍有 20–80 ms 重叠，误停增加。保留原默认方案。

制动复验（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/交付余量01/brake/制动.md）独立于本轮巡检。逐轴等效时差和 10 ms 陀螺输入低通让四次历史制动 200 ms 轮速 RMSE 从 0.21724 降至 0.19491 rad/s。右后轮 0/4 通过，D2L 腿目标和姿态退化，首拍 MIT 命中 8/8，后九拍 0/72。仍需量测实际启动边沿。本轮没有更新运动策略权重。

图龄（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/交付余量01/stamp/图龄.md）与场景复核（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/交付余量01/scene/场景.md）覆盖历史记录。11,701 对图中较慢侧从板端标时到出队最短约 100.19 ms。80 次原时序回放均未获得许可。D 场 4631 后视新增一项待核，无法认定真实遮挡。原始时间戳未改。继续核对曝光、出队、定位、轮地接触及无先兆障碍。独立实测仍需同载荷、同地面两场各至少五组，第二场封存。

## 复跑、索引和恢复

~~~bash
"$r" check
"$r" simulate
"$r" jpeg
"$r" restore
u=unit_tests/task_p30w_s2r_visibility
bash "$u/main/regression.sh"
bash "$u/brake/replay.sh"
bash "$u/scene/replay.sh" check
bash "$u/stamp/replay.sh"
~~~

`check` 重建地图并重算审核，`simulate` 在新目录完整重跑 64 次物理仿真并比较每条轨迹、回执和审核表，`jpeg` 复核两场原始 JPEG。依赖本机已有模型、环境、工程原始数据和先前模块。新目录不覆盖原记录。首次采集仿真回执时字段名有误，修复后先核对 36 次已完成轨迹再补跑 28 次。最终全量从头重跑 64 次，与封存的轨迹和审核结果一致。另一个制动实验 50 个复跑文件中 49 个逐字节相同，冻结文件仅评分程序修复路径后的源码摘要变化，见差异（../../../unit_tests/task_p30w_s2r_visibility/brake/path.diff）。

用 SQLite 只读打开本地索引（../../../unit_tests/task_p30w_s2r_visibility/main/巡检.sqlite3）。`m_layouts` 含所有布局，`visibility_runs` 仅含 M 组，`recorded_frames` 按图像、双摄时序与判定关联。逐轴误差先按单位分组。

~~~sql
SELECT site,arm,kind,delay_ms,overlap_ms,empty_stop,strict,clean
FROM visibility_runs WHERE clean=0 ORDER BY site,arm;
SELECT axis,unit,avg(prior),avg(candidate),sum(new_pass)
FROM braking_review WHERE band='all' GROUP BY axis,unit;
~~~

回读凭据（../../../unit_tests/task_p30w_s2r_visibility/main/回读.json） · 测试摘要（../../../unit_tests/task_p30w_s2r_visibility/main/summary.json） · 增量源码与测试（../../../unit_tests/task_p30w_s2r_visibility/复验源码和测试.tar.gz）

本机三个归档版本在临时空目录重建了 17 个目录共 34,336 个文件、SQLite 和四个页面，摘要一致。`restore` 执行相同验证后释放临时目录。PostgreSQL 单场归档另用 `Tools/p30w_archive/p30w-backup validate` 比对四表。本轮增量包（../../../unit_tests/task_p30w_s2r_visibility/复验源码和测试.tar.gz）包含源码、核验表、测试、索引和新页面，仍依赖既有环境、旧版代码和本机归档。原始双摄与其余实测原件不在这个包内。NAS 待本机交互认证，仅向指定 CV 目录追加并回读。尚无远端恢复证明。
