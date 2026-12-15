# 旧场人工真值复核验证

以 Tools/p30w_motion 和 Tools 为 Python 搜索路径，在 p30-sim2sim 中执行：
```
python -B -m unittest discover -s unit_tests/task_p30w_s2r_rgb/labels -v
python -B -m unittest discover -s unit_tests/task_p30w_s2r_rgb/clocks -v
python -B -m s2r_rgb.labels "$OLD_RGB" "$REPLAY/时序_old/timeline.jsonl" "$EMPTY_TARGET"
```
- red.log 到 green.log 为最小实现，首次实际复核 run.log 发现双侧净空不符合人工标签。旧版结果移入 rejected，禁止采用。
- red2.log 到 green2.log 追加真实 gt_clear 字段回归，修正为两侧均净空，三项通过。regression.log 时钟两项通过。
- run2.log 和 replay.log 为两次重新运行，逐条 CSV 与 scores.json 分别 cmp 字节一致。主标 96 帧，重启复核 30 帧，双标 61 对，单侧 4 张，输出 187 行。
