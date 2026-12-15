# P30W 巡检的横穿、双摄与异常复核

打开对照地图（../../../unit_tests/task_p30w_s2r_crossdepth/main/巡检地图.html） · 测量报告（../../../unit_tests/task_p30w_s2r_crossdepth/main/横穿深度.md） · 总目标（项目目标.json） · 本轮验证（../../../unit_tests/task_p30w_s2r_crossdepth/main/summary.json）

本项目面向 P30W-C0-HW0D3 的 Agent 巡检。当前只支持离线 MuJoCo 和历史数据。混合架构与 GPTAgent 都使用固定提案，未验证在线模型。32 张地图来自已有 532 张布局。每张图对照 1.40 m 和 1.20 m 两个横穿位置，每处各跑三种轮轴时延。96 次补测都完成三站和返航，两个位置合并核对后有 28 张通过。

## 读图

在地图中选择 V721，切换 0、4、5.5 ms 后点“查看补测入区时刻”。地图画的是 1.20 m 补测的机身轨迹，顶部列出两次横穿的停稳时长与目标入区深度。原位置没有充分入区，补测通过也不能解除复核。V701、V707、V719 同样保留复核。

## 工作树根目录下的复核入口

```bash
p=Tools/p30w_motion/s2r_crossdepth/replay.sh
"$p" verify
"$p" replay-queue V702 V703
"$p" replay-queue V721 V703
```

第二条应连续完成两单，第三条预期退出 3 并将 V703 留在待办。该入口从原件重评，检查原始轨迹、签收和六种条件，完全离线。前版的分段续跑只验证旧工单，不能作为本次放行依据。冻结保护为单独的候选实验，尚未并入全图运行器。

| 用法 | 内容 |
|---|---|
| `"$p" inspect V721` | 从记录复算三组图像、任务回执与入区几何 |
| `"$p" check` | 在临时目录复算 32 图和四组 D 场时钟，逐文件比较统计表 |
| `"$p" atlas` | 重建地图内容并比对 |
| `"$p" simulate "$PWD/离线复算" 8` | 在全新目录算 96 次补测，保留原件，耗时较长 |
| `"$p" phase verify` | 分相滚阻和轮心几何（../../../unit_tests/task_p30w_s2r_crossdepth/phase/正式/报告.md） |
| `"$p" twins verify` | 双摄时序与原始 IMU（../../../unit_tests/task_p30w_s2r_crossdepth/twins/正式/报告.md） |
| `"$p" common verify` | 共同失效与锁止（../../../unit_tests/task_p30w_s2r_crossdepth/common/正式/报告.md） |
| `"$p" restore` | 递归从历史本地增量恢复并校验，需保留旧目录、模型、脚本与临时空间 |

## 查表和恢复

巡检数据库（../../../unit_tests/task_p30w_s2r_crossdepth/main/巡检.sqlite3）通过 depth_history 关联两次试验，depth_visits 关联站点照片，depth_real_clocks 保存双摄同窗时间。depth_axes、depth_delays 与 depth_failures 分列轴误差、首动及故障实录。可在只读 SQLite 中执行下列查询。

```sql
SELECT site, arm, earlier_dwell, inside50_ms, body_before_ms
FROM depth_history WHERE combined = 0 ORDER BY site, arm;
```

本地恢复凭据（../../../unit_tests/task_p30w_s2r_crossdepth/main/回读.json）记录从第 49 层检查点复建到第 51 层，新增 4,398 个路径，累计 170,641 个。共 34 个可重建页面。备份状态见本机清点（../../../unit_tests/task_p30w_s2r_crossdepth/main/备份目录.json）。源码和测试（../../../unit_tests/task_p30w_s2r_crossdepth/复验源码和测试.tar.gz）为本轮增量，复算需前版工作树、P30W 原始数据与本机 p30-sim2sim 和 isaaclab 环境。

NAS 待本机交互认证。只允许在授权 CV 部目录追加和回读。两场独立实测仍需各至少五组起身、静立五秒和坐下，前后各留两秒，第二场封存。需独立侧视、转向俯视、接地及驱动时标。
