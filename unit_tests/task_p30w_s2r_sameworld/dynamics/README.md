# P30W 踩地与初速回放

本目录只做离线检查。先读报告（正式/报告.md）、判定（正式/判定.json）和[试验预设](plan.md)。索引（索引.csv）列出正式文件的相对路径、主键、用途、记录数和 SHA-256。开发过程保存的快照与 C 组冻结记录不能重复计算。

## 重算

在工程根执行。脚本固定离线 CPU 24–27，使用本地 p30-sim2sim 环境，需本台原始 C、D 场文件、URDF、上层冻结证据与之前的 Python 模块。软件版本见环境（环境.json）。

```bash
t=unit_tests/task_p30w_s2r_sameworld/dynamics
sha256sum --quiet -c "$t/SHA256SUMS"
bash "$t/replay.sh" verify
```

verify 在本目录新建临时目录，执行单元、物理回放、汇总与逐文件比对，退出时清理本次临时目录。保留新结果可改用下列命令。

```bash
out=$(mktemp -d -p "$t")
bash "$t/replay.sh" run "$out/data"
bash "$t/replay.sh" summarize "$out/data"
diff -qr "$t/正式" "$out/data"
```

## 读表

- 主键中 key 是历史片段，lead 是提前起算的名义毫秒数，arm 是物理假设。时间戳均为板端 ns，时窗内另标 ms。姿态按度计，腿位和轮速误差分别为 rad 和 rad/s。轴按原项目 16 个关节名连接。绝对误差取逐段仿真减实测的绝对值。
- base 为原机衍生模型。round 和 flat 后缀 25、50、75 表示原半宽对应百分比的圆角半径或每侧缩窄量。vz 为五帧高度斜率，reverse 反号，vzround 与 round50 叠加。comp40、comp80 分别按 9、17 帧积分垂向加速度再拟合高度，raw80 省去加计，combo80 为 comp80 与 round50 叠加。高度拟合均采用原圆柱的几何高度，后加圆角时高度另按圆角贴地。
- 窗口表 window 是相对保持时刻的名义终点。0 表示起算至计角首帧，其余各行为从上一终点起的局部量。elapsed 是相对保持时刻的实际毫秒，duration_ms 为物理步累积时长。分解表 span 是从计角首帧起的实际积分毫秒。FL、FR、RL、RR 为方向归一的逐轮角冲量，单位 N·m·s。force 为时间窗内平均竖直力 N，loaded 为大于 10 N 的累计 ms。首帧冲量差按相同片段、相同起算时刻比较，单位同上。
- 结论仅涵盖这两场的真实 MIT 记录和对应仿真。独立验证、界面和设备联调均未包含。[测试与回归证据](验收.md)
