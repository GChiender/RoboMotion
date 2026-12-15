# 跨类型几何巡检

报告（正式/报告.md） · 按类型（正式/逐类.csv） · 按地图（正式/逐图.csv） · 结果索引（索引.csv） · [规则](plan.md) · 补查（补查.md）

本机单进程 CPU 24。使用本地 p30-sim2sim、原始地图、上一轮巡检索引、原始本地 patrol_agent 引擎和规则。仅在内存中模拟调度，地图单位米。本轮没有进行真机、动力学、图像识别或模型训练。

## 从工程根复核

```bash
t=unit_tests/task_p30w_s2r_endtour/atlas
bash "$t/replay.sh" verify
```

verify 校验清单、单元、原始证据、调度与汇总，并在临时目录重算，逐文件比对正式目录。若需保留新结果，使用下面的命令。

```bash
t=unit_tests/task_p30w_s2r_endtour/atlas
out=$(mktemp -d -p "$t")
bash "$t/replay.sh" run "$out/data"
bash "$t/replay.sh" score "$out/data"
diff -qr "$t/正式" "$out/data"
```

## 结果核对

- 由几何摘要与站号串联场景、候选、连通与预案。site 为地图号，mode 为测试类型，phase 为初次派发 0 或替代派发 1。原站点为 1、2、3，家为 0。逻辑标签 checkpoint、blue_corner、front_desk 对应原始站号 1、2、3，不代表视觉识别。
- 任务.csv 分为 complete 全巡返航、returned 部分巡检返航、stopped 中途停留、refused 未出发。以 site 与 mode 联查事件。action_id 串联授权、路径与回执。路径按 phase、leg、part 排序，margin 是中心线到最近边界或障碍距离，body_clear 为扣除外接圆半径的余额。未完成站号见 pending。
- 正常与堵路各有候选表。正常枚举全部六种顺序，堵路时从已签收第一站出发，仅比较剩余两站的两种顺序。聚合的闭环路长只比较正常组。细网格文件仅作补查，记录从第一站至目标的可行折线或空值，不计为引擎新任务。
- 本组 27/27 单元通过，100%，失败、错误、跳过均为 0。初始失败批次保留在 测试摘要（summary.json）。U811 的 7.800000000000001 与 0.2 m 网格回写的 7.8 曾触发严格相等错误，已限制到 1 nm 容差内并在验段前恢复原始坐标。完整复跑与 19 份正式文件一致。首次导出补查表的扩展名重复，已统一为 复查.csv 并重新验算所有汇总与文件链接。
