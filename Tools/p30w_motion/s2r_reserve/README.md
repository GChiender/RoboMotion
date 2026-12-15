# P30W · 巡检制动与实测复验

项目目标（项目目标.json） · 224 张布局（../../../unit_tests/task_p30w_s2r_reserve/main/环境目录.csv） · 三组巡检轨迹（../../../unit_tests/task_p30w_s2r_reserve/main/巡检对照.html） · 轮地参数与 16 轴（../../../unit_tests/task_p30w_s2r_reserve/rr/轮地对照.html） · 双摄与 IMU（../../../unit_tests/task_p30w_s2r_reserve/cam/姿态对照.html）

目标是让 Agent 安排这台 P30W 三站巡检、逐点取证、遇阻停下、条件恢复后再行动，并在返航后归档。当前用 LangGraph、离线脚本提案和 MuJoCo 物理仿真，保留混合架构和 GPTAgent 两条路径。失联时撤销许可，转入复核。自动蹲下、在线模型、实机通行与无人值守均未验证。所有入口仅离线，未改变真机或默认控制器。

## 查看最有用的两张图

~~~bash
cd $HOME/Workspace/RoboDog
r=Tools/p30w_motion/s2r_reserve/rerun.sh
"$r" list
"$r" site N405 gray
"$r" site N411 brake m57
~~~

每次生成单独目录，终端首行显示位置。打开其中的验收记录和轨迹表。N405 在出现灰边征兆后提前停下，三站签收并返航，返回 0。N411 无先兆，虽然返航成功，仍有 60 ms 的占道通行许可，返回 3，含义是待复核。以原判定重跑一张图可用 `"$r" patrol N405`。P、F、K、M 组也支持 `patrol`，见[历史入口](../s2r_visibility/README.md)。原 200 张和新增 24 张用于不同试验，横向留白表示没有对应试验。

N401–N424 的 `site` 第二个参数可选 `prior`、`brake` 或 `gray`，依次为上版暗边判定、只改虚拟制动、再增加灰边未知判定。N411–N418 的前两种可加 `m57` 检查轮地模型敏感性。查看交互页可在 20 ms 时间轴上分别定位目标出现、进入检测区、许可撤销、指令回零和机身停稳。图中使用虚拟目标和合成测距，门控没有真值输入。

## 决策依据

总报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/横穿余量01/巡检与制动.md） · 训练集（../../../unit_tests/task_p30w_s2r_reserve/main/训练组/训练.csv） · 冻结后的制动策略（../../../unit_tests/task_p30w_s2r_reserve/main/训练组/模型.json） · 首次新图结果（../../../unit_tests/task_p30w_s2r_reserve/main/核验/任务.csv） · 轮地对照（../../../unit_tests/task_p30w_s2r_reserve/main/压力/任务.csv）

16 个旧图事件、5 档制动参数，合计 80 次物理试验。最优规则无需分裂，训练的是制动时的轮速目标削减量，原厂神经网络未改。新图三组各完成 24/24，连同停车、恢复和许可要求，分别为 8、8、12 张。单独改制动后 18 张有目标的图上撤销后偏移全部减少，9 张确认停稳更晚。8 张突现图仍有 20–80 ms 许可重叠。灰边分支无目标多停从 2 次增至 4 次。新图复验只检验几何和时序变化，重跑不扩大独立样本。

历史实机制动（../../../unit_tests/task_p30w_s2r_reserve/rr/正式/右后轮.md） · 转角估计（../../../unit_tests/task_p30w_s2r_reserve/cam/正式/运动对时.md） · 完整 V10 推理（../../../unit_tests/task_p30w_s2r_reserve/fast/正式/推理.md） · 真实收包时序重排（../../../unit_tests/task_p30w_s2r_reserve/main/排队/时限.csv）

右后轮速 RMSE 降低 44.8%，左后轮却从 1/4 达标退至 0/4。四轮合计 8/16。镜头几何修正降低了跨场 C 的约 100 ms 转角增量误差。D 场 576 对画面重排 320 次，最先发生的异常都是图像过期，未放行。下一步先核实真实接触与外部位姿、左右后轮和 D2L、曝光与实际交付时长。新实测仍按相同载荷与平地两场各至少五组，第二场封存。

## 查询和复现

以只读方式打开联合 SQLite（../../../unit_tests/task_p30w_s2r_reserve/main/巡检.sqlite3），按 16 轴和陀螺逐项核对。时限查询是保证下一次回调仍在 250 ms 内的保守时间预算，固定收齐延迟是假设条件。

~~~sql
SELECT event,axis,unit,prior,m57,delta,old_pass,new_pass
FROM reserve_axes WHERE band='all' ORDER BY event,axis;
SELECT site,arm,brake_mm,m57_mm,overlap_ms,m57_overlap_ms
FROM reserve_review ORDER BY site,arm;
SELECT family,arm,budget_ms,overdue FROM n_clock WHERE mode='shadow';
~~~

~~~bash
"$r" check
"$r" simulate
"$r" jpeg
"$r" restore
u=unit_tests/task_p30w_s2r_reserve
bash "$u/main/regression.sh"
bash "$u/rr/replay.sh"
bash "$u/cam/replay.sh"
bash "$u/fast/replay.sh" check
~~~

`check` 重建地图和制动训练、核验 88 次任务、状态与视觉时钟。`simulate` 从空目录重做 80 次训练分支、72 次巡检和 16 次轮地压力试验，核对原始轨迹、轮控日志与审核表。`jpeg` 复测原图的可见性判定，耗时单独统计。`restore` 从本地归档在临时空目录重建 18 个目录、数据库和七个页面，校验后释放临时目录。完整复现需要既有工程代码、环境、冻结模型、原图和历史数据。

单测摘要（../../../unit_tests/task_p30w_s2r_reserve/main/summary.json） · 回读凭据（../../../unit_tests/task_p30w_s2r_reserve/main/回读.json） · 增量源码、测试和索引（../../../unit_tests/task_p30w_s2r_reserve/复验源码和测试.tar.gz）

本轮归档新增 2,118 个路径。历史制动冻结文件中用于表示训练来源摘要的字段触发凭据扫描，归档副本重新计算并逐项核对训练输入与脚本的 SHA-256，使用 input_sha256 记录，并保留原文件摘要。归档中的对时报告链接指向本机交互页。原实验目录和清单完整保留。PostgreSQL 单场四表另用 `Tools/p30w_archive/p30w-backup validate` 回读。NAS 仍需本机交互认证，仅向指定 CV 目录只追加和回读，当前没有远端收据。
