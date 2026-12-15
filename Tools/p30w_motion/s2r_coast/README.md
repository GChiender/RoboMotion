# 用 Agent 调度 P30W 离线巡检

当前项目目标（项目目标.json）是由 Agent 安排本台 P30W-C0-HW0D3 完成三站取证、异常停车、返航和归档。现在可以在 320 个布局中按编号启动平面仿真，并在其中 64 个布局上单独复验 MuJoCo。已使用本地规则和离线脚本验证 LangGraph 调度与回执。未连接云端模型或真机，未部署，无真机放行权限。

打开交互图册（../../../unit_tests/task_p30w_s2r_coast/atlas/巡检布局.html） · 比较三种控制（../../../unit_tests/task_p30w_s2r_coast/view/余转对照.html） · 平面调度报告（../../../unit_tests/task_p30w_s2r_coast/fleet/平面巡检.md） · 动力学与预警报告（../../../unit_tests/task_p30w_s2r_coast/main/余转与预警.md）

## 先运行一次

在本工作树根目录执行。默认使用本机 p30-sim2sim 环境。每一行独立运行，返回码 3 表示停车、需复核或本项未通过。可以在图册搜索编号替换 T704。

```bash
r=Tools/p30w_motion/s2r_coast/rerun.sh
"$r" patrol T704 nominal
"$r" patrol T704 link
"$r" one T704 straight
"$r" one T704 pulse
"$r" dispatch T704 1.8 5.6 0
```

- **patrol** 在 320 个环境上均可用。先由 Agent 分解三站巡检和返航，再根据平面运动、面板识别和逐步回执推进任务。T704 正常完成 20 步，采集 3 张合成面板并检出 1 个报警。模拟调度断联时撤回运动许可，740 ms 后确认停稳，保留人工复核。统计均使用平面模型与 200 ms 静止窗口。
- **one** 从起点重跑一条完整的 MuJoCo 任务，核对三站取证、返航、轨迹散列与许可。T701–T732 可选 straight、pulse 或 predict，分别为直线保持、限时差动、预判差动。T704 直线保持返航中止，限时差动能回到起点。T702 和 T714 仍失败。新图目前只适用空场。
- S601–S632 可用 `"$r" one S620 pulse plusfast` 或 `"$r" one S601 pulse left` 进行对照。末项可选 clear 空场、plusslow、plusfast、minusslow、minusfast 固定通道两速两向，以及 left、right 两侧未标记突现。动态项还会重跑同图空场，作为控制前缀对照。最终一行 JSON 内 returned 是返航，passed 还包括预警和停稳条件。
- **dispatch** 仅根据归档查询整张图是否具备相应试验依据。最后三个数为家点 x、y 米和相对 +X 的朝向度数。入口复核 64 张图，S 组缺少合格的突现停车，T 组仅有空场，均返回 REVIEW。单图仿真实验不改变调度决定。参考整图判定（../../../unit_tests/task_p30w_s2r_coast/main/汇总/调度.csv）和六次单图复算之一（../../../unit_tests/task_p30w_s2r_coast/main/one-T704_pulse.log）。

## 已验证的范围

|试验|本轮结果|适用范围|
|---|---|---|
|平面巡检|320/320 正常返航，320/320 断联后停车转复核，合成面板 960 张|107 个分类，采用规则提案。64 个共有布局的平面路线与预留通道的动力学路线均不同|
|MuJoCo 旧图|原版 184/256 项通过，限时差动 191/256，严格返航 255 次|重新积分 48 条，另 208 条逐项检查不触发后复用。固定通道绕行通过 128/128，未标记突现 0/64|
|MuJoCo 新图|直线保持 27/32，限时和提前差动各 30/32|同 32 个几何布局做三组，复用八类设备场景。只有空场，未加入动态测试|
|短窗预警|匀速穿越 0/96 同时满足提前停稳与恢复，慢进加速离开 24/24 通过|另 8 条原样前缀复核。未替代整条路线或独立场次|

真实数据仍限于历史开发回放。起步接触对照（../../../unit_tests/task_p30w_s2r_coast/load/正式/起步载荷与力矩.md）显示静立时接触冲击可改善，运动段仍未同时贴合腿位、轮速和姿态。真实双摄时效检查（../../../unit_tests/task_p30w_s2r_coast/fresh/正式/时效与恢复.md）显示最新帧对调度能减少积压，也有跳过报警的风险。动态目标复核（../../../unit_tests/task_p30w_s2r_coast/lead/正式/结论.md）区分了区内突现与可提前看到的目标。上述结果未验证真实闭环、自动蹲下或 16 轴机械时延。

## 复算与恢复

```bash
"$r" list
"$r" routes
"$r" fleet
"$r" fleet simulate
"$r" check 8
"$r" view
"$r" atlas
"$r" load
"$r" lead
"$r" fresh
"$r" restore
```

fleet 在隔离目录中恢复平面库（../../../unit_tests/task_p30w_s2r_coast/fleet/平面备份.sqlite3）的 1,926 个文件并复核。追加 simulate 重跑全部 640 个平面任务。check 从原始轨迹核算 170 条动力学任务，包含 138 组对照，逐拍复核 MIT、签收、预警和撤力。若要重新做 170 次物理积分，另用 `"$r" simulate 8`。load 对 6 个实机片段做 59 条离线对照，lead 复核 128 个短窗，fresh 复算相机队列。当前工作树中的回归命令为 `bash unit_tests/task_p30w_s2r_coast/main/regression.sh`，结果见验收汇总（../../../unit_tests/task_p30w_s2r_coast/main/summary.json）。

主库（../../../unit_tests/task_p30w_s2r_coast/main/巡检.sqlite3）只读查询。coast_worlds 按 site 检索地图，coast_full 查看保留和复用的旧图证据，coast_runs 查看 170 次新积分，coast_pairs_review 联结配对轨迹，coast_windows 与 coast_contact 另列预警和接触试验。平面库 missions 可用相同 site 核对地图。两库任务分开计分。

```sql
SELECT strategy, count(*) AS trials, sum(strict) AS returned, sum(chosen) AS passed
FROM coast_runs WHERE plan='new' GROUP BY strategy
```

restore 从本地只增对象还原历版实验并重建主库。见主库恢复记录（../../../unit_tests/task_p30w_s2r_coast/main/回读.json）、复盘页复原（../../../unit_tests/task_p30w_s2r_coast/main/复盘回读.json）和本地 41 批目录（../../../unit_tests/task_p30w_s2r_coast/main/备份目录.json）。本轮增量程序和测试（../../../unit_tests/task_p30w_s2r_coast/复验源码和测试.tar.gz）仍需已有工作树、历史对象、模型及本机环境。平面库与增量程序另存。本轮没有 NAS 上传和远端回读回执。

## 下一阶段

优先复查 T702、T714 的任务交接余转及 S604 的航向偏差，再用独立布局测试动态横穿、遮挡和断联。实际整机对齐需要相同平地和载荷下两场各至少五组，一场标定、一场封存，配合外部同步位姿、轮地接触、驱动器回读和相机曝光时标。后续现场试验需另行安排。
