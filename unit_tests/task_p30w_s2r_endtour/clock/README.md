# P30W 双摄离线时钟复核

在 RoboDog 工作树根运行。脚本限定本机 CPU 0 到 3，隐藏 GPU，仅读已有原始记录和测量结果。需要本机存档 B、D 场及其冻结模型文件、此前三层证据和当前工作树中完整的长测目录。复核不会启动仿真、远程连接或模型推理。

```bash
clock=unit_tests/task_p30w_s2r_endtour/clock
sha256sum --quiet -c "$clock/SHA256SUMS"
bash "$clock/replay.sh" verify
bash "$clock/replay.sh" pilot
```

- verify 在任务目录内的临时子目录重算，验证正式目录所有文件的 SHA256 与文件集合，清理本次临时结果。
- pilot 使用既有 15 分钟原始测量，逐字核对旧版逐对表的 13456 行、38 列。仍需完整的本次输入和计划。此模式不使用延长段输出。
- review 仅用于首次生成正式目录。若已有正式目录，命令会拒绝覆盖。
- source 从原始 B、D 元数据、JPEG 和遥测重建时间源及图像顺序。
- freeze 只运行过一次。原始 20 分钟测量出表后禁止重新执行，预测摘要和日期见预测目录及正式目录的锁定.json。

正式目录的说明.md、汇总.csv 及配对差.csv 给出结论和测量边界。逐对.csv 的前 38 列保留旧表列名及顺序。预热从正常样本分离。旧表以当时更短记录作对照，本次以 13456 对同序历史作对照。时间以整数纳秒存档，分位数依 NumPy 默认线性插值。同序比较使用相同的排定输入、裁剪标志及图像序列，没有把相邻循环作为独立场次。没有物理实验或新的识别准确率标注。

本轮独立程序的计划见 plan.md 和计时补充.md。red1 至 red7、green1 至 green7 与回归日志指向原生命令、UTC 运行记录、断言或结果。要重新运行单元测试且不改变证据目录，可使用下面的命令。

```bash
clock=unit_tests/task_p30w_s2r_endtour/clock
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
python_sim="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
taskset -c 0-3 "$python_sim" -B -m unittest discover -v -s "$clock"
taskset -c 0-3 "$python_sim" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_continuum/main
```
