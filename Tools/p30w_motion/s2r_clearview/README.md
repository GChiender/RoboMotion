# P30W 的 Agent 巡检与路口复核

项目目标（项目目标.json） · 打开新旧复盘（../../../unit_tests/task_p30w_s2r_clearview/view/正式/巡检对照.html） · 核验报告（../../../unit_tests/task_p30w_s2r_clearview/main/接近视野.md） · 352 张地图（../../../unit_tests/task_p30w_s2r_clearview/atlas/正式/地图.csv） · 同条件 92 图（../../../unit_tests/task_p30w_s2r_clearview/atlas/正式/同条件.csv） · 本轮三项全过的地图（../../../unit_tests/task_p30w_s2r_clearview/main/核验/地图.csv）

Agent 使用 LangGraph 派发仿真任务，逐步接收动作回执，检查三个站点的模拟面板、独立定位与返航。当前模型 SR9，混合架构和 GPTAgent 均为离线提案。没有在线模型、机器人连接、运动下发或自动蹲下接口。只有仿真授权。复盘页面是本地交互图，无需视频。

## 快速检查

在当前工作树根目录运行以下命令。inspect 仅读取记录并核对签收。run 在临时目录重新积分一次，核对传感器时序、动作决策、轨迹和站点照片后退出。机器 ID 为 P30W-C0-HW0D3。

```bash
r=Tools/p30w_motion/s2r_clearview/rerun.sh
"$r" summary
"$r" inspect U812
"$r" failures
"$r" run U826 left
"$r" run U801 right
"$r" run U812 clear
```

可选 U801 至 U832，按仿真场景标签选 left、right 或 clear。U812 空场能返航，左右横穿都触发航向复核。U826 左侧在固定时钟达标，重新起步仍有风险。末行 reproduced 为 true 只表示复现，screen 为 1 表示通过该次筛查。deployment 固定为 REVIEW。参数不符合已封存试验组合时拒绝运行。

```bash
"$r" run U801 clear loss
"$r" run U801 right medium 11981
"$r" verify
"$r" check 8
"$r" view
```

verify 核对已有数据。check 重评先导、主组、相位和全部实时成像仿真，逐帧重绘并比对消息、动作许可和结果。view 使用本版与历史原始轨迹重新生成复盘，检查页面摘要。用 simulate 8 可重新积分全部 260 次并检查回执，适用 1 至 16 个进程。依赖本机 p30-sim2sim、EGL、共享实录、原机模型及旧实验层。早先的平面调度等命令继续委托上一版执行。

## 复验与恢复

```bash
"$r" history verify
"$r" rate verify
"$r" load verify
"$r" depth verify
"$r" low verify
"$r" restore
```

history 复核真实存在的仿真文件和地图几何。rate 与 load 使用历史真机输入检验限幅和制动期对角支撑估算。depth 和 low 用历史 20 s 窗口复算合成深度。camera 保留最初平面投影作对照。控制链地面为 DW −2.25°，该修正覆盖旧版文档的平地描述。

SQLite 巡检索引（../../../unit_tests/task_p30w_s2r_clearview/main/巡检.sqlite3）收录轨迹、回执、图片、历史地图及参数研究。按下列查询对比标准组、重新起步和动态深度支路。不同工况不合并估算通过概率。

```sql
SELECT site, label, kind, provider, previous_pass, passed, signed, steps, reason,
       entered, body_fixed_ms, source
FROM clearview_pair
WHERE batch='standard' AND name='medium' AND (passed=0 OR previous_pass=0);

SELECT batch, count(*), sum(entered), sum(body_overlap_ms>0), sum(passed)
FROM clearview_restart GROUP BY batch;

SELECT detector, count(*), sum(passed), sum(exposures)
FROM clearview_render GROUP BY detector;
```

本机备份目录（../../../unit_tests/task_p30w_s2r_clearview/main/备份目录.sqlite3）和恢复记录（../../../unit_tests/task_p30w_s2r_clearview/main/回读.json）分开保存。restore 在临时目录逐层恢复证据并重建索引，双版复盘仍需保留上一版已校验的三维记录及程序依赖。复验包（../../../unit_tests/task_p30w_s2r_clearview/复验源码和测试.tar.gz）仅含本层源码、测试、复盘和摘要，原始仿真在本机只追加备份内。尚无异机恢复或 NAS 回读结果。

## 四条标准任务复核

从监控原始记录复算（../../../unit_tests/task_p30w_s2r_clearview/main/四项复核.json）可分别检查到点误差和静止期相对转角。U812 右、U812 左、U814 空场的静止期仿真转角变化分别为 −4.326°、−4.302°、−4.338°。独立监控计入两端观测裕量后的变化上界分别为 5.017°、5.004°、5.040°。U822 左侧到点时角差 4.666°，加裕量后为 5.014°。均用原始精度判断，5° 限制保持不变。该复算随源码包保存。

U801 右、U826 左、U812 空场三个通过样例已独立重新积分。U814 空场的复核退出和 U801 clear loss 的传感器丢失退出也逐条重新运行。U801 clear loss 在 4140 ms 检出丢失，在 4800 ms 结束，未签收站点。模拟侧向感知故障与在线 GPT 服务中断是两种独立试验。上述记录没有验证在线服务可用性。
