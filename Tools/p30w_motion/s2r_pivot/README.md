# Agent 调度 P30W 巡检与转向复核

项目目标（项目目标.json） · 试验报告（../../../unit_tests/task_p30w_s2r_pivot/main/转向切换.md） · 交互转向对照（../../../unit_tests/task_p30w_s2r_pivot/view/正式/余转对照.html） · 巡检地图（../../../unit_tests/task_p30w_s2r_coasting/main/巡检布局.html） · 恢复后待核动作（../../../unit_tests/task_p30w_s2r_pivot/main/对账/待核.csv）

目标是由 Agent 在至少 30 种不同环境下调度本台 P30W-C0-HW0D3，完成三站识别、签收、异常停车、返航和归档。当前只接本机仿真。历史平面任务已覆盖 352 个布局、107 类，32 个 U 布局有三维空场记录。本次 192 次新任务是其中 32 张图的平面断线复验。最近一次三维动态突现只测了四图，全部保留复核状态。调度使用固定离线提案和 LangGraph。没有连接真实 GPT、机器狗或真实网络故障注入。

## 从当前工作树根目录运行

```bash
r=Tools/p30w_motion/s2r_pivot/rerun.sh
"$r" atlas
"$r" patrol U801 nominal
"$r" patrol U801 pivot
"$r" review U801 pivot 6000
"$r" outage 6
```

每条命令均可单独运行。正常任务应完成三站并返航。断线时 patrol 返回 REVIEW 和退出码 3，沿用 2 秒断线对照。review 只读核对本次新增的 200 或 6000 ms 断线，依次接受 U801 至 U832、outbound 或 pivot 或 home、持续毫秒数。输出保留适配器缺失和 SQLite 待核动作。outage 重跑全部 192 次，并逐文件核对。未确认的动作不得重发。

```bash
"$r" routes
"$r" dispatch U801 1.8 5.6 0
"$r" one U801 right original
"$r" one U809 right 9961
```

[三维测试入口](../s2r_lookahead/README.md)中 dispatch 校验既有判定，one 才会重跑一个三维挑战。任务签收和动态通行分开验收。遇到未通过的条件会返回复核。

## 核对本机转向

```bash
"$r" summary
"$r" check
"$r" simulate 6
"$r" grip verify
"$r" rate verify
"$r" rate run "$(mktemp -d)/高速复算"
"$r" sight verify
"$r" view verify
```

check 从已有轨迹复算评分，simulate 从头跑 160 条切换分支、512 种分组干预和 135 条接触轨迹。6 是并行进程数。grip 复算轮地几何，rate 复算高速比例试验，sight 从本机历史双摄重算光流，view 用禁网浏览器检查交互看板。依赖本机 p30-sim2sim、isaaclab 和历史数据路径。仿真积分使用 0.5 ms 步长，采样间隔与真实机械时延单独评估。

## 查询和恢复

本地数据库（../../../unit_tests/task_p30w_s2r_pivot/main/巡检.sqlite3）中 pivot_review 可查重启编号，pivot_runs 可查整段筛查，pivot_events 可查 16 轴替换结果。三者均保留文件路径和摘要。

```sql
SELECT site,phase,duration_ms,stop_ms,pending,adapter,permit FROM pivot_review
WHERE site='U801' ORDER BY phase,duration_ms;
SELECT series,trial,leg,wheel,yaw,stop,regressions FROM pivot_runs
WHERE series='D12' AND (selected OR trial=0);
```

```bash
u=unit_tests/task_p30w_s2r_pivot
sha256sum --quiet -c "$u/SHA256SUMS"
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B "$u/main/verify.py"
"$r" restore
```

restore 从本地只增备份逐层物化、重建索引和核验 SHA-256，需要已有的本机备份树和临时空间。回读记录（../../../unit_tests/task_p30w_s2r_pivot/main/回读.json）含每层版本和索引摘要。源码与测试增量（../../../unit_tests/task_p30w_s2r_pivot/复验源码和测试.tar.gz）随工作树单列，替换试验运行元数据只存本机。该包依赖已有代码、原机模型、历史录像和 Python 环境。首次恢复进程在生成数据库后退出，已校验原临时目录中的两代数据库，并从同一上版恢复结果重跑新增层。没有 NAS 远程上传或回读回执。
