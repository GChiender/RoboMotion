# 复盘巡检和本台 P30W 运动

项目目标（项目目标.json） · 六次重启交互复盘（../../../unit_tests/task_p30w_s2r_stride/view/正式/巡检恢复.html） · 地图总览（../../../unit_tests/task_p30w_s2r_coasting/main/巡检布局.html） · 实测与仿真（../../../unit_tests/task_p30w_s2r_stride/main/支撑相位.md） · 双摄复核（../../../unit_tests/task_p30w_s2r_stride/optics/正式/报告.md）

目标是让 Agent 调度本台 P30W-C0-HW0D3 完成三站取证、异常停车、返航与归档。当前只运行仿真。混合架构和 GPTAgent 使用离线提案。累计 107 类、352 张平面布局，32 个 U 布局有三维空场记录。最新四图三维突现仍在复核。此轮复用已有布局，不把参数和重启次数算作新环境。

## 试跑单条离线巡检

从本工作树根目录逐行执行。正常路线完成三站并返航。模拟丢失连接后保持 REVIEW，退出码 3 代表需要复核。两条故障命令各自构造独立对照，不要用成功条件串联。

```bash
r=Tools/p30w_motion/s2r_stride/rerun.sh
"$r" patrol U801 nominal
"$r" patrol U801 pivot
"$r" resume inspect U801 pivot 6000
```

inspect 支持 U801 到 U832，outbound、pivot、home 分别为第一站后前行、第二站后转向和第三站后返航。失联时长可取 200 或 6000 ms。巡检页选择同一布局和阶段，点击六次重启中的任一行查看连接和停稳记录。地图绘制规划路线，待核编号不能作为签收凭据。

```bash
"$r" resume check
"$r" resume verify 5
"$r" resume isolated
"$r" view verify
"$r" dispatch U801 1.8 5.6 0
"$r" one U801 right original
```

check 对账，verify 5 用五个进程重新跑模拟，isolated 用 U801 和独立子进程检查交接。恢复报告（../../../unit_tests/task_p30w_s2r_stride/resume/正式/报告.md）记录了可信摘要前提。dispatch 核对已存三维结果，one 重跑一次三维挑战。没有连接机器狗或在线 GPT。

## 重算历史运动与双摄对照

```bash
"$r" summary
"$r" scan full
"$r" entry verify
"$r" slip verify
"$r" optics verify
"$r" check
"$r" simulate 10
```

scan 复查原始重复包。平移与取样（../../../unit_tests/task_p30w_s2r_stride/entry/正式/报告.md）用实测输入诊断策略值，轮地分析（../../../unit_tests/task_p30w_s2r_stride/slip/正式/报告.md）检查两轮纯滚动约束。optics 重新读取本机匿名帧号对应的原片。check 复核已有自由运行结果，simulate 从静稳参照和前置平移重新积分，数字为进程数。按原始时标重新评分，含原起点、另外三个起点、接触阻抗与请求采样边界。先在 C 排序与冻结，再复核 D。两场均为开发历史。实际机械延迟仍需独立同一边沿试验。

只读巡检库（../../../unit_tests/task_p30w_s2r_stride/main/巡检.sqlite3）的 stride_evidence 视图按文件摘要关联 111 条 D 仿真与光流评分，stride_ledger 关联前后两版任务及 1152 个检查点。数据库只用于实验复盘。下例查转向中断的六次重启。

```sql
SELECT generation, offset_ms, connected, stopped, pending, status, permit
FROM stride_ledger
WHERE site='U801' AND phase='pivot' AND duration_ms=6000
ORDER BY generation;
```

## 回归与恢复

```bash
t=unit_tests/task_p30w_s2r_stride
sha256sum --quiet -c "$t/SHA256SUMS"
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B "$t/main/verify.py"
"$r" restore
```

回归汇总（../../../unit_tests/task_p30w_s2r_stride/main/summary.json）含 208 组 2950 项测试，实机条件和离线试验分开判定。恢复凭据（../../../unit_tests/task_p30w_s2r_stride/main/回读.json）与交互页回读（../../../unit_tests/task_p30w_s2r_stride/main/复盘回读.json）分别核验。restore 依赖本机已有历史数据、环境与存量代码，使用临时目录逐层校验。本轮增量源码和测试（../../../unit_tests/task_p30w_s2r_stride/复验源码和测试.tar.gz）单列，不包含原片、模型或整套历史依赖。已核对本地清单（../../../unit_tests/task_p30w_s2r_stride/main/备份目录.json）。没有 NAS 远端回读凭据。
