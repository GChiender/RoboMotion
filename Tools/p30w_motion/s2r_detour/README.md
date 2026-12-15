# P30W 的 Agent 巡检与盲口绕行

目标是由 Agent 调度 P30W-C0-HW0D3 完成三站巡检、取证、异常停止、返航和归档。当前只用于离线仿真。累计有 99 类、224 张几何去重的简化布局。新禁行带在全部地图上做规划，在 8 张已知布局上做了动力学复测。本轮 104 项计划，7 项拒绝启动，95 项返航完成，16 项通过全部检查。退出时不产生真机指令。

项目目标和适用边界（项目目标.json） · 地图目录（../../../unit_tests/task_p30w_s2r_reserve/main/环境目录.csv） · 交互复盘（../../../unit_tests/task_p30w_s2r_detour/main/绕行复盘.html） · 逐次调度（../../../unit_tests/task_p30w_s2r_detour/main/核验/调度.csv） · 联合数据库（../../../unit_tests/task_p30w_s2r_detour/main/巡检.sqlite3） · 完整结论（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/盲口绕行01/绕行与提前量.md）

## 从工作树根目录运行

先列出历史地图和本轮 32 个地图与分支组合。最后两条命令分别验证一次通过和一次不可达。

~~~bash
r=Tools/p30w_motion/s2r_detour/rerun.sh
"$r" list
"$r" routes
"$r" site N412 avoid later12
"$r" site N417 avoid matched
~~~

单例会显示本机结果目录。退出码 0 表示本次仿真联合通过，3 表示需要复核，其他非零码表示输入或运行错误。N417 绕行不可达，会在物理模拟前返回 3。历史策略可以用 `"$r" patrol N411` 复跑。N411 至 N414 采用 GPTAgent 路径，N415 至 N418 采用混合架构路径。两种高层提案均由脚本提供。地图不同，不能据此比较模型能力。

|分支|路线与测试目标|
|---|---|
|avoid|原时刻突现，规划绕行。另支持 clear 空场|
|front|原路线，横穿提前 900 ms 从更远处出现|
|broad|原路线，提前出现并假设更宽的测距范围|
|around|绕行，提前出现，维持原传感范围|

时刻可选 matched、later6、later12，对应原相位、再晚 600、1200 ms。每次横穿均有往返两段。仅入口前 14 秒有这项挑战，整程核查站点签收和返航。地图上的禁行带仅参与规划。执行时按到达的模拟双摄、测距与本体反馈做决定。N412 的 avoid 通过 4 项，N414 的 around 通过 3 项。这只允许继续离线测试。图中人形目标按圆盘建模，不产生碰撞反力。不能用于实机避障认证。

## 复核

|命令后缀|作用|
|---|---|
|check|从复验记录重新计算 97 条任务、104 项调度与 448 个规划结果，逐文件比对。重置对照另用首批巡检目录|
|repeat|重跑 8 个案例，覆盖通过、失败、提前终止、不可达|
|simulate|重新运行 97 条物理任务，比对设计、回执及各表|
|view|重建并验证交互复盘页|
|lead、drive|复核时序与轮端误差|
|kit|核验旧版 N415 独立环境复跑，依赖本机留存的补充文件|
|restore|从本机归档在隔离目录重建八版数据、索引与页面，核对摘要|

数据库只读查询示例。detour_comparison 的 old_path 指向历史对照，path 为空表示没有发车。detour_map 的 simulated 均为 0，只计算连通性。

~~~sql
SELECT branch, target, count(*) AS planned, sum(launched) AS started,
       sum(completed) AS returned, sum(passed) AS accepted
FROM detour_comparison GROUP BY branch, target ORDER BY 1, 2;

SELECT site, branch, condition, review, old_path, path
FROM detour_comparison WHERE passed=0 ORDER BY site, branch, condition;
~~~

[计时修正](restart.py)在本地重新开始累计净空时清除调度器旧值，不增加启动权。原 2 秒连续净空、8 秒停等、30 秒动作超时保留。[原始计划](../../../unit_tests/task_p30w_s2r_detour/main/plan.md)和追加复核（../../../unit_tests/task_p30w_s2r_detour/main/复核计划.md）区分方案与修正时点。时序分析（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/盲口绕行01/lead/可见提前量.md）说明为什么提前停止仍可能相交。轮端分析（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/盲口绕行01/drive/轮端驱动与接触.md）使用以往同台数据，保留原模型。下一阶段先验证绕行观察点与占道预测。

本地回读（../../../unit_tests/task_p30w_s2r_detour/main/回读.json）和备份清单（../../../unit_tests/task_p30w_s2r_detour/main/备份目录.json）覆盖范围不同。前者对应巡检仿真链，后者统计本地所有归档批次。首轮原始运行保留在本机测试目录，仿真增量只收修订版完整运行、首轮失败复现与差异摘要。恢复还依赖旧版工程及独立环境说明（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/盲口绕行01/kit/独立环境.md）列出的部分材料。未上传 NAS，也未验证异机运行。
