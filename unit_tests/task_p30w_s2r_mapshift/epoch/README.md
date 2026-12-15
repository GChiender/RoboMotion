# 首站地图版次检查

结论（正式/报告.md） · [范围](plan.md) · 时序矩阵（sweep.md） · 测试回执（evidence.json）

运行依赖本工作树上版封存、当前主任务冻结文件和下属主矩阵。仅离线。复算输出写入自动清理的临时目录，逐文件与正式 CSV 和 JSON 比较。通过 --scope clock 或 --scope panel 可单独复算逻辑枚举和主矩阵日志。

```bash
cd $HOME/Workspace/RoboDog
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
d=unit_tests/task_p30w_s2r_mapshift/epoch
"$p" -B -m unittest discover -v -s "$d" -p 'test_epoch*.py'
"$p" -B "$d/verify_epoch.py"
taskset -c 20-23 "$p" -Bu -m s2r_mapshift.epoch_report --verify
sha256sum --check --quiet "$d/SHA256SUMS"
```

## 嵌入仿真

```python
from s2r_mapshift.epoch import EpochGate
from s2r_mapshift.epoch_current import decide_current

review = EpochGate()
for t in (0, 100, 200):
    review.frame(t + 100, t, 0, 'open', still=True)
r = decide_current(review, 600, 600, 2, False, still=True)
assert r['decision'] == 'hold'
```

这个例子初始可通行，400 ms 封路，500 ms 已恢复。地图的版本号每次变化都必须递增。同一时钟、相同时间单位和单一可信版次来源是输入假设。每次决定均消耗所有帧，即使不确定也不可重用。发行许可由调度器负责。重启使用 reset(重启时刻) 清除临时证据、保留单调水位；全新实例必须先 reset 到本轮起点并清除外部旧消息。示例以启动后 0 ms 为第一个合法曝光时刻。

## 数据口径

- 时差枚举.csv 每行是一种初始状态、变化类型、地图延迟与方法。时差统计.csv 按变化类型汇总。反例.csv 给出 154 个特定时间边界，对应协议不确定时的停车或误放。initial=0 初始通行，1 封路。flip 为一次翻转，brief 为两次翻转，unchanged 为始终不变。rise、fall 是第一次和第二次变化时刻，未发生记为 −1。
- frozen 只看原版，fresh 只比较可达状态，review 使用版次与 100 ms 时限，atomic 再要求地图与决策同一毫秒。atomic 是本次短标签，未证明分布式系统读写具有原子性。blocked_go 表示物理已阻断却判 go。stale 表示版本已变化或观测超过 100 ms 仍输出 go 或 replan。unnecessary 表示没有变化且地图年龄在 100 ms 内却要求等待。
- 封存帧对照.csv 复用上版 30 图的 90 幅图像，不改变原生证据。重试时序.csv 为单独的 11 种合成序列，共 31 轮。主矩阵复核使用另一批场地。五类物理工单.csv 按 site 与 mode 关联主层。first 是首次决策时刻，restart 是改派前最后一次读牌决策时刻，next_grant 是后续第一个 ACCEPTED 时刻，缺省 −1。held_ticks 含读牌至下一次授权或试次终点的全部 20 ms 控制时刻。
- 读牌复核.csv 为主矩阵每次读牌复算值。每行以三个原始帧摘要对应第一站原图。prior_unsafe 仅是原规则在陈旧或变化地图下仍提出 go 的次数，未向设备发令。误放与实际碰撞、成功属于不同判据。
