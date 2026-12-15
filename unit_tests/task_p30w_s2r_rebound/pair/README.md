# 69 层双摄与独立参考的时序复核

结果和适用范围（正式/报告.md） · [预设对照](plan.md) · 主机接收补测（arrival_plan.md） · 陀螺前推补测（forward_plan.md）

工程根目录执行以下命令。依赖当前工作树的上轮 sync 封存表、完整检出的原始 C 与 D 遥测和既有 p30-sim2sim 环境。只使用 Python 标准库及 NumPy，不连接设备或网络。

```bash
a=unit_tests/task_p30w_s2r_rebound/pair
sha256sum --quiet -c "$a/SHA256SUMS"
bash "$a/replay.sh"
PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m unittest discover -v -s "$a"
```

- 脚本在临时目录重新计算，10 个数值文件以 SHA-256 校验，包括 9 份 CSV 和 1 份 JSON。源代码为 Tools/p30w_motion/s2r_rebound 下的 pair*.py。首次生产顺序是 pair_run、pair_arrival、pair_forward，各自执行 freeze 后 run。冻结记录和补测记录保留在本目录。运行命令不会覆盖正式结果。
- 16 次单元留证见 unit_tests/pair69/evidence。五次预期失败分别覆盖旧 jitter 串入位置误差、只看双摄漏检共同偏差、插值忽略上界到齐、同一时间戳顺序不明、陀螺末段没有按起点截取。最终 38/38 项通过，100%，失败、错误、跳过均 0。上一层 anchor 与 residual 另跑 5 和 4 项，均通过。开发回放、虚拟时钟按各自分母报告。未做实机、接口、独立定位或现场验收。
- 真实格子的绝对时刻以纳秒为单位。end、packet_board 是主板时标，host、imu、packet_host、ready_host 属于主机单调时标。其余时长以毫秒为单位。模拟节拍中 omega、模拟时序中 rate 为 rad/s，其余航向与峰值为度。模拟节拍只留相位 0、角速度 −0.4 和 +0.18 rad/s、峰值 0 和 +2° 的全部组合，共 60 组。模拟时序每行覆盖完整的 6 秒测试。known_over_ms 对三种策略统一按参考消息实际可获得的时点判定，即便某一策略忽略该参考。over_ms 是 20 ms 左端采样超限及允许同时成立的累计时长。
- 实际接收时刻按历史记录处理，图像沿用上轮主机接收单调时标，IMU 解码取原始四元数与角速度，逐包验证主板顺序与主机接收顺序。参照 Tools/p30w_motion/capture.py 及 auto_capture_templates/同步影像/程序/record_uvc.py 中的时间戳约定。未重新运行逐像素光流，复用上轮的有向光流旋转增量。只保留数值与摘要。
