# 首站提交后连续观测

先以合成有向矩形检验触发时间、前方和边界，再以每 20 ms 单调收包测试丢帧、断流、伪恢复和变版。重读上轮 34 条 normal 记录，保持首站复核不变。已批准到下一站前的轨迹仅使用到首次建议停车，后续只测独立传感输入，不能当作执行停车或真实停车距离。实机无该外站测距数据。使用本地 SQLite 回查，不写前轮或任何在线数据。

## 结果检查和本地回读

正式报告（正式/报告.md）包含判据、分支证据边界和未识别条件。27 项单元、上轮 guard 26 项与 frame 24 项回归见 测试记录（unit_tests/tests/evidence）。本轮试验只检查已放行的 34 条模拟任务，由首站向第二站行进的固定路线。真实相机常见的动态遮挡、配准漂移、时钟偏置和通信排队还没有实测。不能用上述采样节奏或阈值承诺真机响应。

根目录触发时刻为先行交给独立制动仿真的 136 行计划，后由逐拍复核核对全部时间和原因，正式同名文件字节一致。每种干预都从未失效的原历史前缀独立开始。窗口号 i=0 对应首次受影响检查，i=1 至 50 已切至完全合成输入。逐拍表的 image_prefix 是本次模拟测距像素 SHA-256 前 16 位，仅便于排查相同内容，不用于认证。prior_sensor_sha 为分叉前的共同测距摘要，完整原迹由 trace_sha 指向上轮封存记录。

本地 索引.sqlite3 的 sites、markers、trials、ticks、groupset、phases 对应场地、触发、停车、逐拍、分组和相位六张 CSV，条件字段 case 在库中为 scenario。视图 replay 要求原场摘要、时刻和逐拍触发原因都匹配。重建需上轮场地、预案、实跑输入、guard 封存和软件栈。以下命令从工作树根执行。

```bash
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t=unit_tests/task_p30w_s2r_wheelphase/vision
"$py" -B -m unittest discover -s "$t" -p 'test_vision*.py'
"$py" -B -m s2r_wheelphase.vision_run --verify
sha256sum --quiet -c "$t/SHA256SUMS"
```
