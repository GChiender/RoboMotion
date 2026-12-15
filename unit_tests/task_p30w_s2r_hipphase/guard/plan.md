# 首站提交前的独立测距复核

一、从规划线路生成采样掩码，模拟垂直测距，测试遮挡、越界、空洞、低矮目标和离线噪声。场景几何和故障真值只供测距成像及事后评分。
二、只允许在提交时核对本轮三次独立接收。测试迟到、缺帧、来源和顺序错误、原流程否决后不可恢复。
三、复用本轮 34 个 normal 首站原始牌面及日志，核验指令为零、停稳、按实际接收时间重放版本判读。比较已上报、迟报、漏报和共同失效。保留末帧后的盲区和稳定地图对照。只回放首站，不改权重、硬件、运动或原场记录。

## 复验说明

正式报告（正式/报告.md）含原首站对照、17 类条件和 400 个插入时刻的结果。26 项新增用例分为测距、接收和联合复核三组，另回归 frame 24 项与上轮 clock 43 项。失败和修正过程见 证据（unit_tests/tests/evidence）。

以工作树根为基准运行以下命令。依赖本轮 main/巡检/normal 各场 log.json、receipts.json、trace.npz 与 sign.npz，地图、预案、已封存的时差表及其读取模块。本轮保留模拟测距底图摘要和生成种子，可复算，无需保存重复像素。条件复核中的 sources 为底图与帧序号。遮挡在底图生成后将检查区置零，其余时标注入只影响包头或交付。空白 change_ms 表示没有封路，空白 report_ms 表示没有新报告。主流程 primary 的依据只有读牌和可见地图，独立复核使用它的建议和送达测距。matched 对照原交接，评分不能参与决策。

```bash
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t=unit_tests/task_p30w_s2r_hipphase/guard
"$py" -B -m unittest discover -s "$t" -p 'test_guard*.py'
"$py" -B -m s2r_hipphase.guard_run --verify
sha256sum --quiet -c "$t/SHA256SUMS"
```
