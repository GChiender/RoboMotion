# 转向起始支撑离线复核

先读 报告（正式/报告.md） 和 判定（正式/判定.json）。协议见 [主试验](plan.md)、合成自检（闭环自检.md） 与 追加核对（采样偏差.md）。仅限已有本地历史数据。依赖完整检出的历史实录、当前工作树上层 s2r_obstruction 的 motion 及其冻结链、p30-sim2sim 环境。复核不需要设备、训练或联网。

在工作树根执行下列命令。verify 读取清单并复算判定。compare 在临时目录重跑并对比 29 份 CSV 和 JSON。需要保留重新计算的输出时，将 run 参数设为从未使用过的新目录。

```bash
t=unit_tests/task_p30w_s2r_mapshift/contact
"$t/replay.sh" verify
"$t/replay.sh" compare
"$t/replay.sh" run "$PWD/$t/new"
```

测试摘要（summary.json） 的 id 对应本目录 unit_tests/tests/evidence 下的原始命令和输出。首轮六批共 35 项，有 33 个预期失败，另 2 项既有保护已通过。实现后 35 项和上层 19 项回归通过。复算记录（重复.log） 末行核对 29 份结果。SHA256SUMS 相对于工作树根，覆盖本任务脚本、文档和既有测试证据，未包含后续新增结果。

```bash
"$t/replay.sh" regression
"$t/replay.sh" regression 'test*.py' "$PWD/unit_tests/task_p30w_s2r_obstruction/motion"
```
