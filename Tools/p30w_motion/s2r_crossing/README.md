# P30W 三维巡检与横穿预警

交互复盘（../../../unit_tests/task_p30w_s2r_crossing/view/正式/巡检预警.html） · 项目目标（项目目标.json） · 完整结果（../../../unit_tests/task_p30w_s2r_crossing/main/路口预警.md） · 32 张布局（../../../unit_tests/task_p30w_s2r_crossing/main/核验/地图.csv） · 任务清单（../../../unit_tests/task_p30w_s2r_crossing/main/核验/任务.csv）

目标是由 Agent 调度本台 P30W-C0-HW0D3 完成三站取证、异常停车、返航与归档。当前仅运行 MuJoCo 和离线任务图。混合架构和 GPTAgent 都使用可重放的脚本提案。没有调用在线 GPT，没有下发真机动作。先打开复盘页选择布局、方向和时间点。U801 右侧是筛查通过的例子，U826 左侧提前量不足，U812 空场在返航中复核。

## 在当前工作树根目录运行

```bash
r=Tools/p30w_motion/s2r_crossing/rerun.sh
"$r" summary
"$r" inspect U826
"$r" run U801 right
```

inspect 读取三条已有标准记录并核对证据。run 在临时目录重新运行三维闭环、复查轨迹、动作回执和点检图片。首个参数从 U801 到 U832，第二个取 left、right 或 clear。默认中速和原时刻。中速是模拟横穿者的接近速度。预警条件仍需要人工复核。末行 JSON 中 result 是本次巡检状态，screen 为 1 表示该次通过筛查，deployment 恒为 REVIEW。复验成功只说明结果可复现。

```bash
"$r" run U801 right medium 11981
"$r" run U801 right occluded
"$r" run U801 clear loss
"$r" patrol U801 nominal
"$r" resume inspect U801 pivot 6000
```

完整三维组合见任务清单，后三个参数和 kind 去掉 avoid_ 前缀后对应的左右标签、name、batch 匹配。无效组合直接拒绝。patrol 和 resume 保留上一轮平面调度与断线测试，退出码 3 表示待复核。未覆盖线上服务或真实网络故障。

## 复验和索引

```bash
"$r" verify
"$r" check 8
"$r" view verify
"$r" vision verify
"$r" hazard verify
"$r" tread verify
"$r" settle verify
```

verify 核对本机结果。check 从正式三维原始输出重新评分，核对回执。view 在离线浏览器复验，vision 使用已安装的 EGL 重绘合成相机。tread 从历史实测复跑方向摩擦。settle 核对既有过渡，改为 settle simulate 可重新积分 6 条。整组重新积分使用 `"$r" simulate 12`，参数为 1 至 18 个进程。数据依赖本机已有模型、原始证据和历史工程，复验源码包单独保存。

巡检索引（../../../unit_tests/task_p30w_s2r_crossing/main/巡检.sqlite3）为本地 SQLite 只读副本。恢复记录（../../../unit_tests/task_p30w_s2r_crossing/main/回读.json）记录分层恢复和散列。`"$r" restore` 会从本机备份逐层恢复到临时目录并重建页面与索引。所有恢复均需保留已核对的父层、原始依赖和当前代码。NAS 未上传。

```sql
SELECT site, label, kind, provider, reason, signed, steps, panels, upstream_fixed_ms,
       body_fixed_ms, gap_mm, passed, source
FROM approach3d_patrol
WHERE name='medium' AND batch='standard' AND passed=0
ORDER BY body_fixed_ms;
```

approach3d_photos 关联点位和图片，approach3d_pair 对照四图原始突现，approach3d_observed 绑定独立相机预警和生效时刻，approach3d_stoptest 对照返航停车。source 均相对于本轮实验目录。历史仿真、相机对齐与实测命令见[上一版入口](../s2r_stride/README.md)。
