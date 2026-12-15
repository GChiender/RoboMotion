# 冻结 V10 双路推理

工作树根运行以下只读实录程序。使用本机已有冻结代码和本地权重，不启动控制、模型服务或外部请求。实测版本 Python 3.11.16、Torch 2.7.0+cu128、OpenCV 4.11.0、RTX 4090。测试输出保存在本目录。三套 V10 既有测试使用完整检出的原始测试入口。该目录内的 replay 仅含第二次的匿名数值结果、时间与摘要，无原图。

~~~bash
export PYTHONPATH="$PWD/Tools/p30w_motion"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=$HOME/miniconda3/envs/isaaclab/bin/python
t=unit_tests/task_p30w_s2r_rgb/fresh
w=$HOME/Workspace/RoboDog
o="$w/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/实录巡检01/本场检测"
"$p" -B -m unittest discover -v -s "$t"
for x in "$w/unit_tests"/task_20261212_rgb10{,_lane,_motion}; do "$p" -B -m unittest discover -v -s "$x"; done
d="$(mktemp -d)"
"$p" -Bu -m s2r_rgb.fresh "$d/run"
"$p" -Bu -m s2r_rgb.fresh "$d/replay"
"$p" -B "$t/audit.py" "$d/run" "$d/replay"
"$p" -B "$t/windows.py" "$d/run"
"$p" -B "$t/audit.py" "$o" "$d/run"
~~~

首轮运行实际直接使用报告中的本场检测目录及本目录 replay。拒绝已存在的结果目录，复算请使用新路径。audit 通过已归档 CSV 另读 JPEG 和时钟，逐帧对比第二次匿名推理输出。时延由本次进程实测，不能要求两次运行等时。本机无原始人工标注，未评估误报或漏检、跨场泛化、遮挡真值、物理距离、实机联锁及停稳。
