# 同光轴冗余测距离线试验

在原 34 场、同一首站工单、原策略与启动状态下，从预热起重新积分。保留前移 0.40 m 的高位 0.45 m 和低位 0.12 m，低位模拟两个同向同位读出通道 A、B。约束是共用同一光路几何，只有读出掩码可独立变化。

| 工况 | 路径 | 首次关键扫描 |
|---|---|---|
| clear | 净空 | 正常 |
| low | 突入 20 cm 低障 | 正常 |
| single_clear / single_low | 净空 / 低障 | A 前方 ±60° 缺束 |
| common_clear / common_low | 净空 / 低障 | A、B 同时前方缺束 |
| stale | 低障 | A 复用前一帧和旧时标 |
| split_low | 低障 | A、B 分别缺前方偶数与奇数束 |

逐束合并低位观测，至少一路有效才算覆盖。高位独立。每 100 ms 一拍，送达需 40 ms。任一旧帧或缺帧都锁停，失明、占用都锁停，恢复后不自动续行。首拍注入结束后继续原始测距。不得给控制输入故障时刻和障碍标签。

复核现场几何、工单、触发前连续轨迹前缀、停稳、相邻束、旧时标与撤单后未重授。净空误停按工单计，低障分别统计占用检出、失效锁停、接触和保守余量。单路失束净空参考上轮 empty，低障参考 glare。不能据此证明真实独立性和实际安装，不能把保守拒绝当成检测成功。

## 执行记录

在已有 p30-sim2sim 环境、工程根目录运行。第 73 层仅作只读对照。完整入口在正式报告（正式/报告.md），两个子集的独立物理复跑入口如下。

```bash
export PYTHONPATH=Tools/p30w_motion:Tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=unit_tests/task_p30w_s2r_firstdiv/redundant
python -B -m s2r_firstdiv.red_repeat "$d" 8 P75 all
python -B -m s2r_firstdiv.red_repeat "$d" 1 P41 clear
python -B -m s2r_firstdiv.red_report "$d" 8 --verify
python -B -m unittest discover -v -s "$d" -p 'test_red*.py'
sha256sum --quiet -c "$d/SHA256SUMS"
```

- 测试证据位于 `unit_tests/tests/evidence/`。单通道判定对照出错后再实现冗余，新增测试和归档回归共 16 项通过。实跑前保留的失败证据用于追溯。
- 完整实跑（实跑.log） 272 单，全部独立积分。对照结果（复核.log）与复算（回读.log），328,212 组三路扫描及 204 次制动全部复核，SQLite 与正式产物逐字节一致。
- P75 八工况（重跑.log） 和单工单 P41（单跑.log）重新物理积分，共 60 份单据、图像、轨迹和扫描文件逐字节相同。其余工单本轮各物理积分一次，另有前层原轨迹与逐束回读对照。
- 实跑和正式共 1,778 份文件经 s2r_impact.archive_local.b.inspect_sim 本地检查。其中 NPZ 816、JSON 546、PNG 408、CSV 7、Markdown 1。SQLite 为本机附加查询索引，数值字段按文本保留，如需按量值排序请使用 CAST。
