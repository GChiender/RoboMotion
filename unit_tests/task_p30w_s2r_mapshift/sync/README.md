# 68 轮　实拍旋转与 IMU 时标复验

业务结果见 报告（正式/报告.md）。步骤约定与时序见 [原始时标计划](plan.md)、三维姿态计划（pose_plan.md）、追加交集分析计划（peak_plan.md）。仅离线主采集回放。保留来源标记和 M-JPEG 帧摘要，没有保存像素或更改采集、控制参数与真机设置。全套代码在 Tools/p30w_motion/s2r_mapshift/sync*.py。依赖既有双摄标定、原始恢复清单、原始遥测、交付余量的帧摘要、C 和 D 本地历史原件。

在工作树根目录复跑，原始数据保留在完整检出。每次重建都在此目录下创建临时目录，先运行 C 六段拟合，再读出冻结摘要复验另外两组，最后完成姿态与交集复核。不会覆盖正式表格。

```bash
t=unit_tests/task_p30w_s2r_mapshift/sync
sha256sum --quiet -c "$t/SHA256SUMS"
bash "$t/replay.sh"
bash "$t/inspect.sh"
PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 28-31 "$HOME/miniconda3/envs/isaaclab/bin/python" -B -m unittest discover -s "$t" -v
```

- 原始生产和复跑分别见 fit、replay、attitude、peak 与 replication 日志。23 份 CSV 与 JSON 逐字节相同，1 份手工报告另随摘要校验。isaaclab 环境的 Python 3.11.16、OpenCV 4.11.0、SciPy 1.15.3、NumPy 1.26.0。用 p30-sim2sim 运行归档检查和内存数据库导入，24 文件通过。该环境缺少 SciPy，不能运行姿态单元，环境试验失败记录保留在 alternate.log。
- 单元证据在 unit_tests/sync68/evidence，保留红灯、绿灯和回归，最终 24/24 项通过。范围为片段质量、时差与积分、分块、三维旋转、异常交集及双摄一致性。相邻历史用例 passage/ground、prefix/vision、visibility/stamp 分别通过 9、15、20 项。
- 按脚本顺序固定拟合与回放，未预留未接触过的真机场次。报告的姿态及交替候选诊断只在已知观测后分析，不能用于盲测宣称。先前归档层保留原料和旧模块。当前子目录不负责远端传输或真机控制。
