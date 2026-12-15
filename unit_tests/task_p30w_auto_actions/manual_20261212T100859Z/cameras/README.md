# 手动双向旋转 · 双摄与原始 IMU 复查

场次 `53db074df5474674804aa45eaf3fbfb1`。从此目录执行下面的命令。等待采集正常结束、原始分片关闭、逐帧索引完成最后一次更新且写前日志清空。核验器在这些条件不齐时将退出，不修改原片。若已有报告，先核对原报告，不覆盖。

```bash
set -euo pipefail
s=$HOME/Workspace/RoboDog/实验/P30W_运动采集/手动双向三圈_20261212T100859Z
export OPENBLAS_NUM_THREADS=1
report=$( /usr/bin/python3 -B ../../preflight_095912/cameras/verify_cameras.py "$s" )
set -C
printf '%s\n' "$report" > camera_imu_verification.json
```

核对每路原片、完整解码数、序号、启动间隔、时钟和错误标志。逐帧读取板端时间与 IMU 原始包的相邻时间和分量。主机接收抖动与板端缺口分开计数，源时配对不代表相机同时曝光。报告的共同尾窗是录像覆盖末段，动作区间另按实际时刻划分。

## 定向副本

`directed.py` 需要母场和定向分片都已正常封卷，母场录像与 IMU 逐帧验证已完成。输入中的 `--window` 可重复，参数分别为唯一动作名、板时起点和终点（整数纳秒，左闭右开）。可用母场仲裁的首个非零偏航与释放时间给定。每路每帧保留原始视频文件、偏移、字节数、相机帧号、左右 IMU 原包分片和从 1 起计的行号。最近 IMU 减帧时刻的纳秒差为正表示 IMU 时间较晚。直接订阅开始前或结束后的帧单独记 outside_direct。
 
```bash
set -euo pipefail
set -C
/usr/bin/python3 -B directed.py "$s" camera_imu_verification.json directed_frames.csv.gz \
  --window "$action" "$start_board_ns" "$end_board_ns" > directed_report.json
```

在板时不连续、序号跳变或 IMU 冻结时不填最近包和时差。发生接收抖动时，前后包板时差须在 2.5 到 7.5 毫秒、主机间隔大于 20 且小于 100 毫秒、序号连续，并满足时钟质量及采集来源校验才单独标为 matched_host_jitter。其他主机异常记 host_gap。注意图像约每 100 毫秒采样，帧均有对应 IMU 不能证明两帧之间的全部遥测连续。

## 2026-12-12 实录

母场录像核验（camera_imu_verification.json） 10,602 帧，双路各 5,301，全部能解码，未见内部跳帧。起始 0 至 1 帧在两路均有约 1.396 秒间隔。双摄相邻帧板时差的中位值约为 5.26 ms。母场严格匹配 10,547 帧，主机接收抖动经源时复核 53 帧，末尾两帧在母场覆盖时间外。

定向报告（directed_report.json）保留原始 incomplete 状态。末尾出现停流，定向接收器只订阅三路，未采集 SE2，未由它单独界定动作。77 个分片都已封闭，停流原因记录为 owner_or_operator_stop。通过原包和边沿核对 76,284 条 IMU，76,262 条与母场同板时的十个分量全部相同。前期定向流未开始，无法为这部分给出定向匹配结果。定向逐帧明细（directed_frames.csv.gz）保留这些标记。本次复跑命令（directed_run.json）所用窗口来自 双源实测（../yaw/dual_real.json） 中的 command_board_ns。

03 至 06 四个长偏航命令窗口内各有 201、206、200、198 帧，合计 805 帧。每帧至少一条通道严格配对，按定向 IMU 复核的最近绝对时差最大为 2.499990 ms。03 开始至 06 释放的完整连续窗口含暂停，共 916 帧。以上为按指令截取的帧数，真实运动起止还需结合关节反馈与姿态判断。

双路逐帧 IMU 索引（双路逐帧IMU索引.csv.gz） 按 MJPG 文件名和文件内字节偏移联结母场板时视图和定向明细，核对板时与来源状态后一帧只保留一条引用。先取母场严格匹配的 10,547 帧，再取定向严格匹配的 41 帧，剩余 14 帧采用母场板时复核。raw_file 相对本次采集根目录，line_1based 从 1 开始。窗口 03_06_joint 与单段窗口重叠，不应重复计数。所有记录未经插值。最终校验清单（checked.json）含结果摘要和校验值。D5 为定向三路封卷标记兼容测试，最终 5/5 项单元和 3/3 项既有回归通过。
