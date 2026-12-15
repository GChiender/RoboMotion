# P30W 离线巡检与仿真校验

项目目标（项目目标.json） · 256 图环境目录（../../../unit_tests/task_p30w_s2r_refuge/main/巡检场景目录.html） · 逐拍查看横穿（../../../unit_tests/task_p30w_s2r_passage/main/全长通道复盘.html） · 测试摘要（../../../unit_tests/task_p30w_s2r_passage/main/summary.json）

## 先看结论

Agent 负责接收任务、调度三站点检、核对照片与回执、处置异常、返航归档。当前只用 P30W-C0-HW0D3 的记录和原机模型做离线实验。两种分支都采用本地脚本提供提案。未验证线上 GPT、真实行人识别、现场自动巡检或失联自动蹲下。执行器不连接机器狗。

|问题|结果|证据|
|---|---|---|
|覆盖了多少环境|已有 107 类、256 个按占据栅格区分的布局。平面正常巡检 256 次三站返航，断联 256 次停车转复核|全库平面试验（../../../unit_tests/task_p30w_s2r_refuge/fleet/平面巡检.md）|
|本轮 MuJoCo 覆盖哪些图|R501–R532 共 8 类 32 图。512 次调度里 400 次物理计算，112 次无路拒绝。另做 80 次慢行试验。16 图无绕行路线，16 图在动态检查失败|通道与停车（../../../unit_tests/task_p30w_s2r_passage/main/全长横穿与停车.md）|
|绕行可以避免晚停吗|完整穿越 56/64 通过，均未入区。未标记横穿 0/32。固定开口侧出现时刻后，同方向从 24/32 降至 0/32。上述对照不合并计算通过率|起步转向对照（../../../unit_tests/task_p30w_s2r_passage/phase/横穿时刻与初始朝向.md）|
|空场问题是否解决|延长可行的短末段，原控制空场 30/32 提至 32/32。只有 6 图改动重跑，余下 26 图复用。保留原验收门槛|到站航向（../../../unit_tests/task_p30w_s2r_passage/aim/正式/到站航向.md）|
|可以把仿真当作这台真机吗|暂时不能。历史两段低速停车后的五秒余转误差降至 1.99°，但个别运动段和快速停车变差，保留 SR9 原参数。低速 MIT 切换比真机早 7.35 至 8.21 ms|历史实测（../../../unit_tests/task_p30w_s2r_passage/ground/正式/低速余转与航向.md） · 参数对照（../../../unit_tests/task_p30w_s2r_passage/main/停转核验/复查.csv）|

打开复盘页，在 R501 选从北往南，比较原路和扩大探测的 0.8 m/s 一列。用“首次报警”“首次入区”“首次停稳”查看时间差。再看 R503 绕行同向慢速。复盘页仅含 400 个主试验，固定时刻和未出发两组另见上表。两路合成相机按真实模拟视点逐列计算遮挡，红色标记的识别结果仅用于模拟。另见遮挡复验（../../../unit_tests/task_p30w_s2r_passage/optics/正式/逐列遮挡.md）。

## 在本工作树重跑

从 RoboDog 工作树根目录执行。依赖本机已有 p30-sim2sim 和 isaaclab 两个环境、原有工作树及完整检出的历史证据。每次重跑输出到新的临时目录。

```bash
r=Tools/p30w_motion/s2r_passage/rerun.sh
"$r" list
"$r" routes
"$r" dispatch R503
"$r" dispatch R501 85.6
"$r" check
"$r" phase
"$r" dock
"$r" repeat
"$r" view
```

- dispatch 只读。返回码 3 表示需复核。可选的第二个参数是地图起始角，单位度。85.6° 会触发 HOME_HEADING，表示计划未满足地图起点 ±5° 的原有要求。32 图均没有获得自动执行许可。
- check 复算 400+80 次任务及配对。simulate 先重跑全部物理计算。phase 恢复和复算 48 次固定时刻试验，dock 检查 80 次未出发。各自加 simulate 可重算物理轨迹。起点试验没有出发时刻，由 dock_check.py 逐拍核对，标准横穿评分不适用。
- repeat 重跑 6 段历史指令和 10 组参数。ground 核对原始图像与板时。aim simulate 重跑 62 个到站航向试验。optics 复算遮挡。view 使用本机 WebKit 检查两种宽度。fleet simulate 调用前版 512 项平面试验。
- 运行 `bash unit_tests/task_p30w_s2r_passage/main/regression.sh` 验证 159 组。已有 2,486 项通过，其中本轮新增 52 项。回归针对软件及证据，不能代替巡检和真机验收。

## 证据检索和恢复

主库（../../../unit_tests/task_p30w_s2r_passage/main/巡检.sqlite3） 保留前版和本轮 41 张新增来源表，可通过 passage_runs 找到轨迹路径及 SHA-256。passage_cases 包含未启动项，passage_comparison 提供 256 对同图结果。文件路径相对于完整检出下的 实验/P30W_仿真训练/手动双向三圈_20261212T100859Z。

```sql
SELECT site,kind,stable_margin_ms,path
FROM passage_runs
WHERE route='avoid' AND phase='lane' AND usable=0
ORDER BY stable_margin_ms;
```

- 运行 `"$r" restore` 在临时目录核验所有版本，自动清理本次临时副本。已从 12 个版本恢复 79,587 个文件，重建 16 页及主库，见回读结果（../../../unit_tests/task_p30w_s2r_passage/main/回读.json）。恢复过程中先在空目录验证新版本，再展开父版本并追加本次增量。
- 固定时刻副库（../../../unit_tests/task_p30w_s2r_passage/phase/出现时刻备份.sqlite3） 独立存放 1,164 个文件，与平面备份（../../../unit_tests/task_p30w_s2r_refuge/fleet/回读.json）同样不计入上面路径数。起点未出发的记录收在本轮源码测试包（../../../unit_tests/task_p30w_s2r_passage/复验源码和测试.tar.gz）。该包用于复验本轮改动，完整历史模型、录像与原始轨迹需保留本机数据目录。
- 备份目录（../../../unit_tests/task_p30w_s2r_passage/main/备份目录.json）核对 39 批本地清单。尚未登录 NAS 上传和回读。仅可在授权目录已有的前提下新增文件，禁止覆盖、删除或使用别名。

## 后续输入统一记录

先在未见布局上验证新的停放区、整段转向预警范围及返航姿态，保留突现、遮挡和失联反例。真机另需两场同地面同载荷各至少 5 组，第二场封存。需外部同步位姿、相机真实曝光、驱动时标与轮轴电流，分别标定误差与延迟。远端备份还需本机 DSM 登录和授权目录核验。所有新增实测另行安排。
