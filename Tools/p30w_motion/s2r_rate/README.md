# P30W 离线 Agent 巡检

项目目标（项目目标.json） · 交互路线（../../../unit_tests/task_p30w_s2r_rate/main/巡检节奏.html） · 实测耗时与巡检对照（../../../unit_tests/task_p30w_s2r_rate/main/巡检对照.md） · [验收与恢复](../../../unit_tests/task_p30w_s2r_rate/main/验收.md)

目标为 Agent 给本台 P30W-C0-HW0D3 派单，逐站取证，异常时停下转复核，巡检结束后返航。当前用本机 MuJoCo，原机 URDF 衍生 SR9、冻结运动策略 C05_v100、模拟图像识别。混合架构和 GPTAgent 都使用脚本提案。只用实拍 V10 推理耗时做时间模拟。没有在线模型、实机指令或模型训练。32 图为 532 种已建布局中的同一组，地图间独立初始化。

## 查看与复跑

先打开交互路线，选择地图，在顶部切换三种条件。拖动进度条核对返航和中止位置，下方拖动推理耗时的起点核对错过时限的次数。左侧起点对应本轮 15 Hz 候选仿真，其他起点仅做时序推算。

在此工作树根目录定义入口，下列各条可以分别执行。schedule 和 sequence 查已验证回执，dispatch 在新目录重启 MuJoCo，按单执行并逐项对账。返回 0 表示全队列完成，3 表示复核，2 或其他非零值可能是输入或执行错误，请核对 state、results、pending、error。切勿用退出码 3 自动重试。

```bash
p=Tools/p30w_motion/s2r_rate/replay.sh
"$p" schedule native
"$p" schedule v10
"$p" sequence V702=v10 V720=high V703=v10
"$p" dispatch "$HOME/巡检三单-$(date +%s%N)" V702=v10 V720=high V703=v10
```

|参数|画面和处理时序|固定队列|
|---|---|---|
|native|原 10 Hz、D 场历史时延|首单第 140 ms 复核|
|high|约 30 Hz，三单元，保留 D 的传输和处理用时|第二单 V703 复核|
|half|约 15 Hz，两单元，假设传输 10 ms，D 的处理用时|第 17 单 V720 复核|
|v10|约 15 Hz，两单元，D 的传输与优化后实拍耗时|固定起点 28 单、84 站完成，移位对照存在超时|

三种新时序各另加 4 ms 有序交付。保留 20 ms 回调和原图龄门槛。前摄高频时刻来自 B 场，后摄是时间代理。没有证明双路能同时开启、高速推理能并行或跟踪器能在多单元保持顺序正确。供派单的 28 图沿用此前名单。V701、V707、V719、V721 保留为单图物理对照。模拟遥测、演示和开发数据不可作为发布授权。

## 校验与保留

- `"$p" verify` 校验底稿、逐回合散列、调度和恢复证据。使用已有 p30-sim2sim 环境。
- `"$p" check` 从本轮原始仿真输出独立还原时序、像素、姿态、16 轴指令和站点，复验 96 条轨迹、33 组工单与时序表。另用 `"$p" prefix` 对照固定的报警前片段，按原判据复核重复画面。
- `"$p" simulate "$HOME/巡检96-$(date +%s%N)" 8` 重新积分并评分，需新目录和约 5 GB 可用空间。先逐文件核对新评分，队列部分使用已封存的同版回执。三个时序均按独立地图重启。
- `"$p" gpu verify` 只重算计时结果。用 `"$p" gpu gpu "$HOME/V10重复计时-$(date +%s%N)"` 单独重跑 RTX 4090 基准，耗时随负载变化。使用 isaaclab 环境和原本机权重。
- `"$p" spin verify` 从实录重建转向量，`"$p" ray verify` 重算实拍特征与转动投影，`"$p" load verify` 重算质心敏感性和静力。它们都针对原开发场。
- `"$p" view` 复算交互页，`"$p" restore` 从第 57 层检查点还原第 58、59 层并核对汇总库和交互页。依赖本地只追加目录、本机模型、原始采集、前版依赖代码和原环境。未验证空机恢复。
- `"$p" prior verify` 回到[上版双摄预算](../s2r_linkbudget/README.md)。本轮 SQLite 汇总库（../../../unit_tests/task_p30w_s2r_rate/main/巡检.sqlite3） 可用只读方式打开。

```sql
SELECT site,label,reason30,reason15,reason_v10,visits,home_mm FROM rate_map ORDER BY site;
SELECT arm,lanes,sum(missed=0) AS passed,count(*) AS offsets FROM rate_jitter GROUP BY arm,lanes;
SELECT camera,seq,old_med,full_med,finish_deg FROM rate_camera WHERE supported=1 ORDER BY full_med DESC LIMIT 10;
SELECT clip,axis,unit,rmse FROM rate_axes WHERE mode='measured' AND ms=2000 AND offset_mm=0;
```
