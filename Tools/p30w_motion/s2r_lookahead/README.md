# 用离线 Agent 复验 P30W 巡检

项目目标（项目目标.json） · 352 张地图（../../../unit_tests/task_p30w_s2r_coasting/main/巡检布局.html） · 双摄窗口复盘（../../../unit_tests/task_p30w_s2r_lookahead/window/窗口复盘.html） · 三维对照（../../../unit_tests/task_p30w_s2r_lookahead/main/盲区前停.md） · 失联处置（../../../unit_tests/task_p30w_s2r_lookahead/link/正式/复盘.md） · 恢复核对（../../../unit_tests/task_p30w_s2r_lookahead/reconcile/正式/复盘.md）

目标是由 Agent 调度 P30W-C0-HW0D3 完成三站巡检、留证与返航。这里使用固定离线提案、LangGraph 调度、平面运动模型和以本机 URDF 为基础的 SR9 MuJoCo 仿真。脚本不连接机器狗或在线模型。保留原模型，四条三维挑战路线都需要复核。

## 复跑一个任务

在当前工作树根目录执行。每行可单独运行，先设置变量。出现 REVIEW 时退出码为 3。失联和不具备通行条件的任务都按此处理。

```bash
r=Tools/p30w_motion/s2r_lookahead/rerun.sh
"$r" atlas
"$r" patrol U801 nominal
"$r" patrol U801 pivot
"$r" reconcile show U801 pivot
"$r" routes
"$r" dispatch U801 1.8 5.6 0
"$r" one U801 right original
"$r" one U809 right 9961
```

- `atlas` 复算并打印交互图册路径。地图共 107 类、352 个几何布局。当前平面任务使用其中 U801 至 U832，三维对照使用 U801、U809、U817、U825。
- `patrol` 重新执行平面任务，校验记录摘要。可选正常运行 nominal、第一站后前行失联 outbound、第二站后转向失联 pivot、归位途中失联 home。正常任务须有三站签收与返航记录。停止计时不含真实网络断开检测。
- `reconcile show` 只读取失联时保存的待核编号。原适配器重启后可能丢失它。显示编号不代表可以重发动作。
- `routes` 列出四张测试图，`dispatch` 根据站点、起点横纵坐标（米）和朝向（度）核验冻结记录。会检查该站点的 16 条候选测试记录，任何失败都保留复核。
- `one` 重跑单个三维挑战并比对原始轨迹摘要。最后一个参数为原时刻或预设的目标出现毫秒数。上述两例中，第一例符合执行要求，第二例在目标入区前未能停稳足够久。两例都未通过提前 500 毫秒撤销上游通行意图的检查。

## 整批回归与恢复

使用本机 p30-sim2sim 和 isaaclab 环境，保留共享原始数据及上轮代码。命令使用本地临时目录，完整仿真与恢复需要额外磁盘空间。

```bash
"$r" check 12
"$r" simulate 12
"$r" link verify
"$r" reconcile verify
"$r" restore
u=unit_tests/task_p30w_s2r_lookahead
sha256sum --quiet -c "$u/SHA256SUMS"
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B "$u/main/verify.py"
```

`check` 从已有轨迹逐拍复算，`simulate` 从头仿真 156 次，末尾的 12 为并行进程数。表内 148 组配对包含上轮基线，不能当作新增实验。两项均逐文件对照汇总。模型标定只复用已分析的历史场次，未获得独立实机验收。

巡检 SQLite（../../../unit_tests/task_p30w_s2r_lookahead/main/巡检.sqlite3） 的 lookahead_runs 关联轨迹与地图，lookahead_comparison 对照两侧证据，lookahead_ledger 对照失联检查点。示例查询如下。

```sql
SELECT branch_id, count(*) AS jobs, sum(chosen) AS motion_pass,
       sum(strict_both) AS include_intent, sum(all_layers_500) AS early_stop
FROM lookahead_runs WHERE phase='unmarked'
GROUP BY branch_id ORDER BY branch_id;
```

本地回读（../../../unit_tests/task_p30w_s2r_lookahead/main/回读.json）覆盖 30 棵目录树。另有页面回读（../../../unit_tests/task_p30w_s2r_lookahead/main/复盘回读.json）和43 批备份清单（../../../unit_tests/task_p30w_s2r_lookahead/main/备份目录.json）。本轮源码和测试增量在同级测试目录的 `复验源码和测试.tar.gz`。完整复验还依赖此前各轮源码和数据。NAS 尚未取得远端回读证明。
