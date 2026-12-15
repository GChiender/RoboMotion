# 双视点错相和曝光计数复核

保护目标是比较同一模拟工单下单阵列、同步双阵列和错开双阵列的迟报与盲区。第一路为垂直等距射线，第二路错开半个栅格并斜视，中部覆盖区单独声明。实体几何只进入场景和事后评分。门控只消费当前时刻已到传感记录，按拍核验原始曝光时标、序号及各路预算。异常即撤回且不自动恢复。保留上一轮末段工单提供制动仿真入口，不连接真机。按工程规则先做成像和时间边界红绿对照，再用实跑前缀、时相与负对照验证。

## 复验范围

报告（正式/报告.md）与六张明细表、验证摘要同层保存。工作树根执行下面指令可单独回放。需要前两层封存、原始工单、仿真地图和预案。本轮直接读取既有实跑结果，重新生成测距投影，不重放物理。外站与硬件时标均为合成假设，计时不能代替刹停距离。34 项新用例和旧 vision 27 项、guard 26 项的命令及修正轨迹在 测试记录（unit_tests/tests/evidence）。

- 时相与空间表中的模式列记录出现到首次停车建议的毫秒数，−1 表示未发现。空间表另有 shift、tilt 两列，分别让副路仅平移和仅斜视。不同投影单独生成同尺寸参考，禁止把尺寸错误导致的拒绝当成检测。空间坐标 ix 和 iy 为 0 至 9，实际探测点在对应子格中心。
- 工况表中的 hazard 代表脚本安排了需撤回的挑战，miss 仅表示挑战未被拦截，额外等待 extra_hold 含无障碍时因丢包等主动保守撤回。只用完整健康的几类静态输入评价像素误拒。reason 为 frozen 时表示原始曝光时间或计数不符合标定模型，不能据此认定传感器确实冻结。时标容差对照只调整曝光时间的检查限值，收包时限与计数检查不变。
- 本地索引的 sites、trials、markers、phases、offsets、summary 分别对应工单来源、工况、触发时刻、时相压力、空间压力、分组。CSV 中的 case 对应数据库的 scenario。视图 replay 将首站轨迹摘要和错开双路的建议与触发表相连，包括 34 项无停车建议的共同失效记录。触发时刻预览和正式表摘要相同。完整性检查和独立重建均使用本地文件。

```bash
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t=unit_tests/task_p30w_s2r_contactbias/vision
"$py" -B -m unittest discover -s "$t" -p 'test_vision*.py'
"$py" -B -m s2r_contactbias.vision_run --verify
sha256sum --quiet -c "$t/SHA256SUMS"
```
