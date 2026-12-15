# P30W 巡检观察站复验

目标是让 Agent 调度 P30W-C0-HW0D3 完成三站取证、异常停止、返航和结果归档。当前仅离线。累计 99 类、224 张简化布局，本轮复用 8 张困难图，未增加独立实测场次。脚本提供混合架构与 GPTAgent 的提案，LangGraph 执行任务调度。两者按图分配，不能据此比较模型能力。

项目目标与版本（项目目标.json） · 地图目录（../../../unit_tests/task_p30w_s2r_reserve/main/环境目录.csv） · 观察站交互复盘（../../../unit_tests/task_p30w_s2r_vantage/main/观察站复盘.html） · 结论（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/绕行观察01/观察位置与转向.md） · 调度表（../../../unit_tests/task_p30w_s2r_vantage/main/核验/调度.csv） · 巡检库（../../../unit_tests/task_p30w_s2r_vantage/main/巡检.sqlite3）

## 离线入口

在当前工作树根目录运行。前两条列出所有历史布局和当前 8 图的综合判定。随后复跑一条通过记录和一条预检拒绝记录。单例输出目录在命令第一行。退出码 0 表示单例通过，3 表示需要复核，其他非零码表示输入或运行异常。

~~~bash
r=Tools/p30w_motion/s2r_vantage/rerun.sh
"$r" list
"$r" routes
"$r" site N412 both around_later12
"$r" site N417 both avoid_matched
~~~

每一条都在离线模型内运行。若单独复验 N413 新路突现，运行 `"$r" site N413 both avoid_plus`。旧版静态巡检入口为 `"$r" patrol N411`，沿用原版任务策略。

|参数|取值|
|---|---|
|站点|N411 至 N418，N417 无路|
|方案|shift 只将起始站从 1 m 移到 0.8 m，turn 只将首段调整到接近平行禁行带，both 同时改变两者|
|同区域条件|avoid_matched、avoid_later6、avoid_later12，分别对应原时刻、推迟 600、1200 ms。前缀换成 around 可提前 900 ms 出现。空场用 avoid_clear|
|新路压力|仅 both 提供 avoid_plus 和 avoid_minus，在新路前方从两个方向横穿|

另有 check 重算 210 条并逐表核对，repeat 复跑 8 例，simulate 重新运行 161 次，restore 从本机增量隔离恢复。view、contact、timing 和 vision 分别复验页面、接触、横穿时序和视觉期限。批量物理仿真需要本机已有的运动模型、原机 URDF 衍生模型、场景和时序。复验包未打包模型、私有录像或完整历史依赖。

## 如何判断结果

同时调整观察站和方向后，相同区域横穿 38/42 通过，旧方案 10/42。新方案 36 次绕开了占道区。将横穿移到新路前方，首现即入区，14 次全部仍有放行重叠。三站完成和通过联合检查分开记录。没有获得自动通行许可的图。交互页可对比 21 组原区域突现，查看占道与几何间距，不含新路反例。新路的逐拍证据见 入区事件（../../../unit_tests/task_p30w_s2r_vantage/main/核验/入区.csv） 和 速度与许可（../../../unit_tests/task_p30w_s2r_vantage/main/核验/时序.csv）。

~~~sql
SELECT layout, scenario, count(*) AS planned, sum(started) AS launched,
       sum(returned) AS completed, sum(passed) AS accepted
FROM vantage_comparison GROUP BY 1,2 ORDER BY 1,2;

SELECT site, kind, reason, overlap_ms, gap_mm, path
FROM vantage_comparison WHERE layout='both' AND scenario='flank' AND started=1;
~~~

- 首个信号出现前的对照（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/绕行观察01/timing/时序复核.md） 区分等待采样、传输和实际停稳。
- 视觉期限（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/绕行观察01/vision/视觉时限.md） 在同一仿真轨迹上用实测工时检验是否能开场。前 146 对对应的传输条件不能维持开场。另有 整场双路接替（../../../unit_tests/task_p30w_s2r_vantage/main/../budget/出队与接替.md），按 D 场 5,300 对相邻关系计算，可用 `bash unit_tests/task_p30w_s2r_vantage/budget/replay.sh` 复核。
- 轮端诊断（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/绕行观察01/contact/摩擦与轮地接触.md） 给定 MIT 的对照和自主分支分开。保留原参数。真实延迟、地面接触和独立场次仍缺证据。
- 本机恢复记录（../../../unit_tests/task_p30w_s2r_vantage/main/回读.json） 对应九版仿真链。备份目录（../../../unit_tests/task_p30w_s2r_vantage/main/备份目录.json） 另计全部本地批次。未验证跨机器或 NAS 恢复。
