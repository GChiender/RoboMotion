# P30W 转向仿真的起始状态

交互看板（../../../unit_tests/task_p30w_s2r_prefix/panel/初态对照.html） · 实测与仿真（../../../unit_tests/task_p30w_s2r_prefix/main/初态对照.md） · 时延（../../../unit_tests/task_p30w_s2r_prefix/edge/正式/报告.md） · 双摄（../../../unit_tests/task_p30w_s2r_prefix/vision/正式/报告.md） · 前动作（../../../unit_tests/task_p30w_s2r_prefix/past/正式/报告.md） · 项目目标（项目目标.json）

本轮检验本台 P30W-C0-HW0D3 的原机模型、原厂策略和历史实测。训练与巡检仍用 SR9 基线。预先指定的 full 是“联合恢复”，看板默认 rolling 是“联合恢复与滚动”，用于查看开场残动敏感性。选择 D1、D2 和“开场”可核对上次误差。查看中途不重置的四个转向请读52.2 秒误差分解（../../../unit_tests/task_p30w_s2r_prefix/main/分解/航向.csv）。

## 操作

以下命令从工作树根目录运行，依赖本机已有 Python 环境和完整工程的原始场次。各项仅在本机计算。

```bash
r=Tools/p30w_motion/s2r_prefix/rerun.sh
"$r" summary
"$r" check
"$r" simulate 6
"$r" past verify
"$r" edge verify
"$r" vision verify
"$r" panel verify
```

- check 对照已有结果重新评分，simulate 从头复算 42 条起始状态轨迹、24 条站立刷新轨迹和 11 条连续长转轨迹，参数 6 是并发进程数。这两项在临时目录生成新文件并核对原始结果，结束时分别输出 MATCH check 或 MATCH simulate。
- past 复原站立历史和轮端锚点。edge 独立切入实测 MIT 比较局部越阈时延。vision 读取历史双路原片重算光流和惯导。panel 重建看板。
- 旧的离线巡检入口仍可用。例如 `"$r" patrol U801 nominal` 和 `"$r" patrol U801 pivot` 使用平面模型，后者在失联后退出 3 并等待复核。[巡检使用说明](../s2r_lookahead/README.md)列出可选试次。巡检策略、权限与在线服务配置未改动。

## 查证与恢复

SQLite（../../../unit_tests/task_p30w_s2r_prefix/main/巡检.sqlite3）中 prefix_runs 与 prefix_segments 可查每条轨迹的路径与散列，prefix_delta 对比同一窗口相对 SR9 的变化。prefix_verified_edges 保留 9 项可配对的轮轴事件。时延表文本标记已转换为 0 或 1，并根据上下限独立核对。示例查询如下。

```sql
SELECT series,branch,window,diff_leg,diff_wheel,diff_yaw
FROM prefix_delta
WHERE series IN ('D1','D2') AND branch='full' AND window IN ('opening','total');

SELECT turn,joint,actual_ms,replay_ms,lo_ms,hi_ms,interval_4ms
FROM prefix_verified_edges ORDER BY turn,joint;
```

```bash
u=unit_tests/task_p30w_s2r_prefix
sha256sum --quiet -c "$u/SHA256SUMS"
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B "$u/main/verify.py"
"$r" restore
```

restore 在隔离的临时目录从历次本地快照逐级重建。需预留充足空间。输出校验结果后释放临时副本。可查本轮校验（../../../unit_tests/task_p30w_s2r_prefix/main/summary.json）、本地回读（../../../unit_tests/task_p30w_s2r_prefix/main/回读.json）和看板恢复（../../../unit_tests/task_p30w_s2r_prefix/main/复盘回读.json）。源码增量另存于同级测试目录的 `复验源码和测试.tar.gz`。完整复算还依赖此前源码和环境。NAS 尚无远端上传或回读证明。

首轮前馈校验把新时序误判为原基线，初次评分遇到 CL2 时间偏移，首轮索引的布尔文本无法直接求和。保留失败日志供排查。正式复跑凭据为 recomputed.log、catalog.log、回读.json 与 summary.json。
