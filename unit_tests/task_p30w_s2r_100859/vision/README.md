# 双向旋转中的实景识别复查

读取 [计划](plan.md)、测试证据汇总（summary.json）。源代码位于工作树 `Tools/p30w_motion/s2r_vision`，结果见 视觉说明（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/视觉说明.md）。仅本地离线操作。场次原片不入库。

在本工作树根目录执行下列复核。输出生成命令的目标路径须为新的本地结果目录。主目录的第一组内容已经冻结，打开现有结果无需重新写入。

```sh
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/Tools/p30w_motion"
t=unit_tests/task_p30w_s2r_100859/vision
s=$HOME/Workspace/RoboDog/实验/P30W_运动采集/手动双向三圈_20261212T100859Z
a=$HOME/Workspace/RoboDog/实验/P30W_动作整理/手动双向三圈_20261212T100859Z
/usr/bin/python3 -B "$t/development.py" "$s" "$a"
# 仅重新生成时执行，使用新目录
# /usr/bin/python3 -B -m s2r_vision.build "$s" "$a" 新结果目录
cd "$t"
/usr/bin/python3 -B -m unittest -v test_vision verify_replay verify_pixels
~/miniconda3/envs/p30-sim2sim/bin/python -B -m unittest -v verify_worker
```

系统 Python 最终 11/11，仿真 Python 最终 3/3，共 14/14 实际执行，通过率 100%，失败、错误与跳过均为 0。历史留证中有一次异常退出实验揭示 BrokenPipeError，将这个复现固定为失败行为后修复并再次实测。检查覆盖真实编号引用、805 张原片摘要与复推理、无交集、空输入、跨 ±180°、相位与选帧、损坏模型、失去图像、子进程退出。未覆盖未知室内环境、实机停止性能、视觉语义、外部绝对真值。

冻结参考与留出前记录的代码摘要在 locked.sha256。PixelReplayCamera 是冻结后的只读回放包装，未重新标定，摘要另存 summary.json。原版双 RGB 的 V10 依赖已有目标与位置候选，无法直接提供偏航标签，本模块独立用实景特征计算相对方向。
