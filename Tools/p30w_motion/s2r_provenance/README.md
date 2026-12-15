# P30W · Agent 巡检、定位更新与复位

项目总目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md）　本轮机器可读状态（项目目标.json）　交互复核页（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/定位复核.html）　80 图结果（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/定位更新01/逐环境.csv）　主报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/定位更新01/定位更新.md）　SQLite（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/本轮.sqlite3）

本台 P30W-C0-HW0D3 的目标是由 Agent 在授权区域安排巡检，三站取证、逐步核对回执、停稳返航，遇阻、定位异常或调度失联即暂停并转复核。先让仿真通过独立物理校验，再训练运动策略和验证实采视觉，最后另行验证现场巡检。两条决策路径共用本地动作协议和拒绝机制。当前仅离线，未调用云模型、未部署、未下发命令。当前 160 次重跑使用混合架构的脚本建议，GPTAgent 的在线执行仍待验证。

## 决策

- 沿用 [上一版](../s2r_precision/README.md) 的 80 个去重布局。每张在新策略下实跑一次正常 MuJoCo 巡检。外部定位检查与 0.1 mm 恢复条件组合后 73 条完成，原扩大视场基准 74 条完成。相同精度的 79 条物理历史和指令与原基准相同。不会将重复次数相加为地图数。P09 正常停车遭误拦，故保留原基准。P46 第二个面板虽有图像，但签收前到位判据失败。
- 逐次记录（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/定位更新01/全量复核/任务.csv）保留首次故障、原恢复、此次恢复、报警和命令。首轮独立顶视把重打时标导致的误恢复拦下 3/4，同时冻结则 0/4。增设两秒位置同值条件后，两种场景合计 8/8 被拦，但另加 0.2 mm 正弦抖动的前缀反例（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/定位更新01/前缀/抖动.csv）只命中 3/8。时间戳更新、像素变化与位置变化均不能单独证明有新测量。禁止用于授权真机复位。
- 误差敏感度（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/定位更新01/灵敏度/灵敏度.md）显示过度收紧偏差门限会造成误拦。除定位更新试验外，机体制动、轮地接触和实际视觉仍有缺口。主报告中的机体位移来自仿真。实验里额外的理想顶视双机与实机前后 RGB 是不同来源。
- 滚动初速（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/滚动初速01/滚动初速.md）两轮共 4,620 次截断重算。半量方案对 D2 的 200 ms 轮速有利却使 20 ms 从 0.2736 增至 0.2806 rad/s。一致性方案使 CR2 的 200 ms 误差从 0.3527 升到 0.3906 rad/s，退化集中在第 24 窗左后轮。保留原模型。见逐轴与陀螺对照（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/滚动初速01/逐轴.csv）和单窗原始对照（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/滚动初速01/最差单窗逐轮轨迹.csv）。未基于本轮结果更新策略或权重。
- 真实双路画面（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/图像冻结辨识01/图像冻结辨识.md）同场 D2 上 996 帧正常片段无提示。198 窗中原包重放 198 次检出，重新编码和局部更新分别 88 次，纯转动 70/70，静止 0/92。只作异常提示。外参与时间（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/外参时标01/外参时标.md）给出 10,602 帧时标和模拟导入示例。实机独立位姿匹配 0 帧。假设无跳时、50 ppm 相对漂移上限，剔除首帧后，两路最大传递耗时下界为 471.36 和 458.56 ms，不能据此推算曝光绝对时刻或关节响应延迟。

## 复验与查询

在当前工作树根执行。默认 check 只从原始轨迹复算，simulate 重新生成 160 次仿真。二者均在新的临时目录复核七张结果表。实测过 check 以及各阶段分开运行的物理批次。全流程使用本机 p30-sim2sim，图像处理沿用 isaaclab。首次 94 次仿真的检查器留在 冻结源码（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/frozen_guard.py），后续补了缺少角点与整数越界的错误处理。灵敏度散列单中的 guard 对应该冻结源码。复核用修正程序，94 条结果与原记录一致。

~~~bash
cd "$HOME/Workspace/RoboDog"
Tools/p30w_motion/s2r_provenance/rerun.sh check
Tools/p30w_motion/s2r_provenance/rerun.sh simulate
unit_tests/task_p30w_s2r_provenance/main/regression.sh
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B "$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/restore_local.py" "$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份"
~~~

复核日志（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/replay-regression.log）　75 组测试（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/regression.txt）　三种浏览宽度（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/view-check.log）　本地恢复（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/restore.log）　PostgreSQL 恢复（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/validate.log）

本轮索引（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_provenance/main/本轮.sqlite3）有 83 张表和 5 个视图。80 张原始 CSV 共 237,645 行，包含历史及首批与全量的重叠表。汇总只按 patrol_runs 的 160 条计算。traces 将工况唯一绑定到物理文件。files 和 sources 列出出处与散列。路径相对 $HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z。

~~~sql
SELECT site,label,reason,steps,signed FROM unresolved ORDER BY site;
SELECT * FROM incidents ORDER BY digits,method;
SELECT * FROM missing_receipts;
SELECT path FROM traces WHERE site='P04' AND model='fit1' AND method='restamp' AND digits=0;
SELECT * FROM clock_bounds WHERE ppm=50 AND excluded_head=1;
~~~

本地只追加回读（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份/仿真增量/b79e96dfee33ee811c8c1fb5c1bb63428d114aefdc12bf6d353ce6376c9e518f/本地只增回读.json）覆盖 37,636 个源文件、23,339 个唯一对象和一份索引。空目录恢复覆盖本次四个证据目录 2,798 项与上轮停车定位 3,360 项。使用相同工程代码重建 SQLite 和 HTML，字节一致。数据备份与工作树测试包分别保存，需保留依赖工程、原始会话和运行环境。NAS 本次未上传。远端仅可在已授权的数据归档目录内新增和回读。

## 下一批统一准备

1. 将外部固定侧视、俯视位姿、机身标记与地图坐标系标定，留存对应关系和遮挡质量。记录独立源序号、原始测量时间、生成时间、接收时间、重启标识、同步误差与曝光时刻。需独立位移和速度以区分静止、滑动及驱动初速。
2. 同一载荷和地面，按已定计划分两场，每场至少五组起身、静立五秒、坐下，前后各留两秒。保留原始 IMU、MIT、16 轴反馈、控制来源和双路图像，记录缺口。第二场保持封存至参数锁定。单独报告可辨识边沿的 4 ms 初筛，缺边沿写未验证。补匹配的左右转和不同速度段需另行确认现场实验。
3. 补现场点检与遮挡标注、在线模型验证条件。NAS 使用归档工具的本机交互登录，校验目录后只追加并回读。现场部署仍需单独授权。本轮没有要求用户提供任何口令。
