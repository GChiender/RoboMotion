# 回零接触初态与余转

结果与限制（正式/报告.md） · 判定（正式/判定.json） · 索引（索引.csv） · 测试（summary.json）。只读本台 P30W-C0-HW0D3 的既有资料，未写设备或模型。M1 到 M6 预登记见 [plan.md](plan.md)，后续追加 M7（追加.md）、M8（沉降计划.md）、M9（可辨识性.md）。后三者均利用了此前结果作开发。

## 重算

工程根运行。需要本机 p30-sim2sim、C 和 D 原始存档、原机 URDF 及上层已冻结文件。用 CPU 24 至 27，最多四个进程，每个数学库单线程，禁用 GPU。

```bash
t=unit_tests/task_p30w_s2r_endtour/motion
bash "$t/replay.sh" verify
```

先验工作树相对的 SHA256SUMS，再跑本组单元，在新临时目录执行全部物理回放和汇总，逐字节对照正式目录全部 26 个文件。需要保留重算结果时另行执行以下命令。

```bash
t=unit_tests/task_p30w_s2r_endtour/motion
out=$(mktemp -d -p "$t")
bash "$t/replay.sh" run "$out/data"
bash "$t/replay.sh" score "$out/data"
diff -qr "$t/正式" "$out/data"
```

## 口径

- 三路时间使用同一板时纳秒，起点取保持前 lead 毫秒的最近已到 IMU。汇总中的 lead 为 0 表示四个起点合计，All 只含 13 段一次。C组 与 沉降C组 均为冻结副本。
- M5 和 M8 七臂分别见 回放 与 沉降回放。以 key、lead、arm 连到 逐轴 或 沉降逐轴。角度单位度，腿轴 rad、轮轴 rad/s，升降和间隙 m/s 与 m，力 N，角动量 kg·m²/s。保持后评分使用原方向为正的陀螺积分。保留各起点的采样间隔、输入与轨迹摘要，源材料仍由上游只读引用。
- M7 的支撑代理中，after_force 为插值评分值，after_prev 为只用最近已到反馈的敏感性值。M8 只按前窗 before_prev 选择深度。M9 完全复用 M8，未新增回放。各项不重复累计为独立场次。
- 最新本组 29/29、同图动力学回归 26/26、刹停回归 17/17，均为 100%，失败、错误、跳过均为 0。保留先前的过程批次。第 5、6、7 组最初导入模块缺失而失败，不能按断言失败计。第 1 组含子测失败和一次索引错误。单元、同场开发、仿真自检及独立实机证据分别记录，未进行新实机验证。
